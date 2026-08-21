from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

WEEKS = 52


def clean_prices(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise ValueError("Dataset vuoto.")
    df = raw.copy()
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
    df = df.dropna(subset=[date_col]).set_index(date_col)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            s = df[c].astype(str).str.strip().str.replace(" ", "", regex=False)
            eu = s.str.contains(",", regex=False)
            s.loc[eu] = s.loc[eu].str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
            df[c] = pd.to_numeric(s, errors="coerce")
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.where(df > 0)
    df = df.dropna(axis=1, how="all")
    if df.shape[1] < 2:
        raise ValueError("Servono almeno due serie oltre alla colonna Data.")
    return df


def weekly_prices(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.resample("W-FRI").last().ffill(limit=1).dropna(how="all")


def _price_on_or_before(s: pd.Series, d: pd.Timestamp) -> float:
    x = s.loc[:pd.Timestamp(d)].dropna()
    return float(x.iloc[-1]) if not x.empty else np.nan


def trailing_return(s: pd.Series, end, months: int) -> float:
    end = pd.Timestamp(end)
    p1 = _price_on_or_before(s, end)
    p0 = _price_on_or_before(s, end - pd.DateOffset(months=months))
    if not np.isfinite(p0) or not np.isfinite(p1) or p0 <= 0:
        return np.nan
    return p1 / p0 - 1.0


def annualize_period_return(r: float, months: int) -> float:
    if not np.isfinite(r) or r <= -1:
        return np.nan
    return float((1.0 + r) ** (12.0 / months) - 1.0)


def cagr(s: pd.Series) -> float:
    x = s.dropna()
    if len(x) < 2 or x.iloc[0] <= 0:
        return np.nan
    years = (x.index[-1] - x.index[0]).days / 365.25
    if years <= 0:
        return np.nan
    return float((x.iloc[-1] / x.iloc[0]) ** (1.0 / years) - 1.0)


def max_drawdown_from_levels(s: pd.Series) -> float:
    x = s.dropna()
    if x.empty:
        return np.nan
    return float((x / x.cummax() - 1.0).min())


def leadership_table(
    weekly: pd.DataFrame,
    benchmark: str,
    date,
    fund_names: Optional[List[str]] = None,
    w12: float = 0.10,
    w6: float = 0.45,
    w3: float = 0.35,
    wrs: float = 0.10,
    ret_shrink: float = 0.20,
) -> pd.DataFrame:
    d = pd.Timestamp(date)
    if benchmark not in weekly.columns:
        raise ValueError("Benchmark MSCI World non presente nel dataset.")
    if fund_names is None:
        fund_names = [c for c in weekly.columns if c != benchmark]
    fund_names = [c for c in fund_names if c in weekly.columns and c != benchmark]

    b6 = trailing_return(weekly[benchmark], d, 6)
    b6_ann = annualize_period_return(b6, 6)
    rows = []
    for c in fund_names:
        r12 = trailing_return(weekly[c], d, 12)
        r6 = trailing_return(weekly[c], d, 6)
        r3 = trailing_return(weekly[c], d, 3)
        a6 = annualize_period_return(r6, 6)
        a3 = annualize_period_return(r3, 3)
        rs6 = r6 - b6 if np.isfinite(r6) and np.isfinite(b6) else np.nan
        rs6_ann = a6 - b6_ann if np.isfinite(a6) and np.isfinite(b6_ann) else np.nan
        rows.append([c, r12, r6, r3, rs6, a6, a3, rs6_ann])

    tab = pd.DataFrame(rows, columns=[
        "Fondo", "Momentum 12M", "Momentum 6M", "Momentum 3M", "RS 6M vs World",
        "Ann. 6M", "Ann. 3M", "Ann. RS 6M"
    ]).set_index("Fondo")
    tab = tab.dropna(subset=["Momentum 12M", "Momentum 6M", "Momentum 3M", "RS 6M vs World"])
    if len(tab) < 3:
        raise ValueError("Dati insufficienti per calcolare 12M/6M/3M su almeno 3 fondi.")

    factor_cols = ["Momentum 12M", "Momentum 6M", "Momentum 3M", "RS 6M vs World"]
    for c in factor_cols:
        tab[c + " Rank"] = tab[c].rank(pct=True, method="average")
    ww = np.array([w12, w6, w3, wrs], dtype=float)
    if ww.sum() <= 0:
        raise ValueError("I pesi del segnale devono sommare a un valore positivo.")
    ww /= ww.sum()
    tab["Leadership Score"] = (
        ww[0] * tab["Momentum 12M Rank"] + ww[1] * tab["Momentum 6M Rank"]
        + ww[2] * tab["Momentum 3M Rank"] + ww[3] * tab["RS 6M vs World Rank"]
    )

    comp = pd.DataFrame(index=tab.index)
    comp["r12"] = tab["Momentum 12M"].clip(-0.50, 0.80)
    comp["a6"] = tab["Ann. 6M"].clip(-0.50, 0.80)
    comp["a3"] = tab["Ann. 3M"].clip(-0.50, 0.80)
    comp["rs"] = tab["Ann. RS 6M"].clip(-0.35, 0.35)
    for c in comp.columns:
        lo, hi = comp[c].quantile(0.10), comp[c].quantile(0.90)
        comp[c] = comp[c].clip(lo, hi)
    raw_er = ww[0] * comp["r12"] + ww[1] * comp["a6"] + ww[2] * comp["a3"] + ww[3] * comp["rs"]
    raw_er = raw_er.clip(-0.30, 0.50)
    center = float(raw_er.mean())
    tab["Expected Return recente"] = raw_er
    tab["Expected Return robusto"] = (1.0 - ret_shrink) * raw_er + ret_shrink * center
    return tab.sort_values("Leadership Score", ascending=False)


def risk_model(weekly: pd.DataFrame, date, fund_names: List[str], years: int = 3, coverage: float = 0.90):
    d = pd.Timestamp(date)
    start = d - pd.DateOffset(years=years)
    px = weekly.loc[(weekly.index <= d) & (weekly.index >= start), fund_names].copy()
    if len(px) < 100:
        raise ValueError("Storico insufficiente: servono circa 3 anni di dati settimanali.")
    covg = px.notna().mean()
    good = list(covg[covg >= coverage].index)
    if len(good) < 3:
        raise ValueError("Meno di 3 fondi superano la copertura minima del lookback 3Y.")
    px = px[good].ffill(limit=1)
    ret = px.pct_change(fill_method=None).dropna(how="any")
    if len(ret) < 80:
        raise ValueError("Troppo poche osservazioni complete per la matrice di rischio.")
    lw = LedoitWolf().fit(ret.values)
    cov = pd.DataFrame(lw.covariance_ * WEEKS, index=ret.columns, columns=ret.columns)
    corr = ret.corr()
    return px, cov, corr, float(lw.shrinkage_), ret


def correlation_filter(names: List[str], leadership: pd.Series, corr: pd.DataFrame, threshold=0.90,
                       min_keep=5, max_relax=0.97, candidate_cap=8):
    names = [n for n in names if n in corr.index and n in leadership.index]
    order = sorted(names, key=lambda n: float(leadership.loc[n]), reverse=True)
    if len(order) <= min_keep:
        return order[:candidate_cap], pd.DataFrame(columns=["Escluso", "Preferito", "Correlazione", "Soglia"]), threshold

    def apply(th):
        kept, dropped = [], []
        for n in order:
            if not kept:
                kept.append(n); continue
            bad = [(k, float(corr.loc[n, k])) for k in kept if np.isfinite(corr.loc[n, k]) and corr.loc[n, k] > th]
            if bad:
                k, v = max(bad, key=lambda x: x[1]); dropped.append([n, k, v, th])
            else:
                kept.append(n)
        return kept, dropped

    used = threshold
    kept, dropped = apply(used)
    while len(kept) < min(min_keep, len(order)) and used < max_relax - 1e-12:
        used = round(min(max_relax, used + 0.01), 2)
        kept, dropped = apply(used)
    kept = kept[:candidate_cap]
    return kept, pd.DataFrame(dropped, columns=["Escluso", "Preferito", "Correlazione", "Soglia"]), used


def _capped_proportional(raw: pd.Series, cap: float) -> pd.Series:
    raw = pd.Series(raw, dtype=float).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=1e-12)
    if len(raw) * cap < 1 - 1e-10:
        raise ValueError("Il peso massimo è incompatibile con il numero di fondi.")
    raw = raw / raw.sum()
    out = pd.Series(0.0, index=raw.index)
    free = pd.Series(True, index=raw.index)
    remaining = 1.0
    for _ in range(len(raw) + 2):
        if not free.any():
            break
        vals = raw[free]
        vals = vals / vals.sum() * remaining
        over = vals > cap + 1e-12
        if not over.any():
            out.loc[free] = vals
            remaining = 0.0
            break
        idx = vals[over].index
        out.loc[idx] = cap
        free.loc[idx] = False
        remaining = 1.0 - float(out.sum())
    if remaining > 1e-8 and free.any():
        out.loc[free] += remaining / int(free.sum())
    return out / out.sum()


def _minimum_variance_weights(cov: pd.DataFrame, subset: List[str], cap: float) -> pd.Series:
    scov = cov.loc[subset, subset]
    n = len(subset)
    x0 = np.repeat(1.0 / n, n)
    res = minimize(
        lambda w: float(w @ scov.values @ w), x0, method="SLSQP",
        bounds=[(0.0, cap)] * n,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"maxiter": 400, "ftol": 1e-11},
    )
    if not res.success:
        return pd.Series(x0, index=subset)
    w = pd.Series(res.x, index=subset).clip(lower=0.0)
    return w / w.sum()


def _scale01(x: pd.Series, higher_is_better=True) -> pd.Series:
    x = pd.Series(x, dtype=float)
    rng = float(x.max() - x.min())
    if rng < 1e-12:
        z = pd.Series(0.5, index=x.index)
    else:
        z = (x - x.min()) / rng
    return z if higher_is_better else 1.0 - z


def run_date(weekly: pd.DataFrame, benchmark: str, date, params: dict) -> dict:
    d = pd.Timestamp(date)
    funds = [c for c in weekly.columns if c != benchmark]
    lead = leadership_table(
        weekly, benchmark, d, funds,
        w12=params.get("w12", 0.10), w6=params.get("w6", 0.45),
        w3=params.get("w3", 0.35), wrs=params.get("wrs", 0.10),
        ret_shrink=params.get("ret_shrink", 0.20),
    )
    px, cov, corr, lw, complete_ret = risk_model(
        weekly, d, list(lead.index), years=3, coverage=params.get("coverage", 0.90)
    )
    common = [n for n in lead.index if n in cov.index]
    lead = lead.loc[common]
    candidates, excluded, used_corr = correlation_filter(
        common, lead["Leadership Score"], corr,
        threshold=params.get("corr_threshold", 0.90),
        min_keep=params.get("max_const", 5),
        max_relax=params.get("corr_max_relax", 0.97),
        candidate_cap=params.get("candidate_cap", 8),
    )
    candidates = sorted(candidates, key=lambda n: float(lead.loc[n, "Leadership Score"]), reverse=True)
    if len(candidates) < params.get("min_const", 3):
        raise ValueError("Fondi candidati insufficienti dopo il filtro correlazioni.")

    blend_mom = float(params.get("momentum_mix", 0.70))
    blend_risk = 1.0 - blend_mom
    alpha = float(params.get("conviction_alpha", 3.0))
    max_w = float(params.get("max_w", 0.40))
    min_const = int(params.get("min_const", 3))
    max_const = int(params.get("max_const", 5))

    solutions = []
    # Deliberately robust: evaluate top-3, top-4 and top-5 leaders after duplicate control,
    # rather than mining all possible combinations in-sample.
    for k in range(min_const, min(max_const, len(candidates)) + 1):
        subset = candidates[:k]
        lscore = lead.loc[subset, "Leadership Score"]
        mom_raw = np.exp(alpha * (lscore - float(lscore.max())))
        mom_w = _capped_proportional(pd.Series(mom_raw, index=subset), max_w)
        risk_w = _minimum_variance_weights(cov, subset, max_w)
        final_w = blend_mom * mom_w + blend_risk * risk_w
        final_w = final_w / final_w.sum()
        er = float(final_w @ lead.loc[subset, "Expected Return robusto"])
        vol = float(np.sqrt(max(final_w @ cov.loc[subset, subset].values @ final_w, 0.0)))
        leader_exposure = float(final_w @ lscore)
        solutions.append({
            "k": k, "subset": subset, "weights": final_w, "momentum_weights": mom_w,
            "risk_weights": risk_w, "expected_return": er, "vol": vol,
            "leadership_exposure": leader_exposure,
        })

    sol_df = pd.DataFrame([{k: v for k, v in s.items() if k not in {"subset", "weights", "momentum_weights", "risk_weights"}} for s in solutions])
    mom_quality = 0.5 * _scale01(sol_df["expected_return"], True) + 0.5 * _scale01(sol_df["leadership_exposure"], True)
    risk_quality = _scale01(sol_df["vol"], False)
    sol_df["Momentum quality"] = mom_quality
    sol_df["Risk quality"] = risk_quality
    sol_df["Combined Score"] = blend_mom * mom_quality + blend_risk * risk_quality
    best_i = int(sol_df["Combined Score"].idxmax())
    best = solutions[best_i]

    full_w = pd.Series(0.0, index=funds, name="Peso finale")
    full_mom = pd.Series(0.0, index=funds, name="Componente Momentum")
    full_risk = pd.Series(0.0, index=funds, name="Componente Rischio")
    full_w.loc[best["weights"].index] = best["weights"]
    full_mom.loc[best["momentum_weights"].index] = best["momentum_weights"]
    full_risk.loc[best["risk_weights"].index] = best["risk_weights"]

    hist_rows = []
    for n in common:
        s = px[n].dropna()
        hist_rows.append([
            n, cagr(s), s.pct_change(fill_method=None).std() * np.sqrt(WEEKS), max_drawdown_from_levels(s)
        ])
    hist = pd.DataFrame(hist_rows, columns=["Fondo", "CAGR 3Y", "Volatilita 3Y", "Max Drawdown 3Y"]).set_index("Fondo")
    metrics = lead.join(hist, how="left")

    chosen = best["subset"]
    pair_corr = corr.loc[chosen, chosen]
    return {
        "date": d,
        "weights": best["weights"],
        "full_weights": full_w,
        "momentum_weights": full_mom,
        "risk_weights": full_risk,
        "leadership": lead,
        "metrics": metrics,
        "corr": corr,
        "chosen_corr": pair_corr,
        "excluded": excluded,
        "used_corr_threshold": used_corr,
        "lw_shrinkage": lw,
        "solutions": sol_df,
        "selected_k": best["k"],
        "expected_return": best["expected_return"],
        "vol": best["vol"],
        "combined_score": float(sol_df.loc[best_i, "Combined Score"]),
    }


def bimonthly_dates(start, end):
    d = pd.Timestamp(start)
    end = pd.Timestamp(end)
    out = []
    while d <= end:
        out.append(d)
        d = d + pd.DateOffset(months=2)
    return out


def _signal_date(index: pd.DatetimeIndex, scheduled: pd.Timestamp):
    x = index[index <= scheduled]
    return pd.Timestamp(x[-1]) if len(x) else None


def _align_weights(w: pd.Series, funds: List[str]) -> pd.Series:
    out = pd.Series(0.0, index=funds)
    out.loc[[x for x in w.index if x in out.index]] = w.loc[[x for x in w.index if x in out.index]]
    if out.sum() <= 0:
        raise ValueError("Allocazione senza pesi positivi.")
    return out / out.sum()


def reconstruct_bimonthly(prices: pd.DataFrame, benchmark: str, start, end, params: dict) -> dict:
    prices = prices.sort_index().copy()
    weekly = weekly_prices(prices)
    funds = [c for c in prices.columns if c != benchmark]
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if end <= start:
        raise ValueError("La data fine deve essere successiva al 01/09/2024.")

    sched = bimonthly_dates(start, end)
    allocations = []
    leadership_long, excluded_long, errors = [], [], []
    for sch in sched:
        sd = _signal_date(prices.index, sch)
        if sd is None:
            continue
        try:
            res = run_date(weekly, benchmark, sd, params)
            w = _align_weights(res["full_weights"], funds)
            allocations.append((sch, sd, w, res))
            lt = res["leadership"].reset_index().copy(); lt.insert(0, "Data segnale", sd.date()); leadership_long.append(lt)
            if not res["excluded"].empty:
                ex = res["excluded"].copy(); ex.insert(0, "Data segnale", sd.date()); excluded_long.append(ex)
        except Exception as e:
            errors.append({"Data programmata": sch.date(), "Data segnale": sd.date(), "Errore": str(e)})

    if not allocations:
        msg = errors[0]["Errore"] if errors else "nessuna data utilizzabile"
        raise ValueError(f"Nessuna allocazione ricostruibile: {msg}")
    if allocations[0][0] != sched[0]:
        raise ValueError("La prima allocazione del 01/09/2024 non è ricostruibile con i dati caricati.")

    px = prices[funds].ffill(limit=2)
    rets = px.pct_change(fill_method=None)
    sim_dates = prices.index[(prices.index > start) & (prices.index <= end)]
    if len(sim_dates) < 2:
        raise ValueError("Periodo di ricostruzione troppo corto.")

    cur_w = allocations[0][2].copy()
    alloc_i = 0
    value = 100.0
    path = [(start, value)]
    reb_rows = []
    target_weights = {}

    # Initial rebalance: signal can be the last observation before 01/09/2024.
    sch0, sd0, w0, r0 = allocations[0]
    target_weights[sch0] = w0
    reb_rows.append({
        "Data programmata": sch0.date(), "Data segnale": sd0.date(), "Azione": "RIBILANCIA (iniziale)",
        "Turnover": np.nan, "Fondi": int((w0 > 1e-6).sum()),
        "Soglia correlazione": r0["used_corr_threshold"], "Ledoit-Wolf shrinkage": r0["lw_shrinkage"]
    })

    for d in sim_dates:
        # A target becomes effective from the first observation after its signal date.
        while alloc_i + 1 < len(allocations) and allocations[alloc_i + 1][1] < d:
            old = cur_w.copy()
            alloc_i += 1
            sch, sd, new_w, rr = allocations[alloc_i]
            turnover = 0.5 * float((new_w - old).abs().sum())
            cur_w = new_w.copy()
            target_weights[sch] = cur_w
            reb_rows.append({
                "Data programmata": sch.date(), "Data segnale": sd.date(), "Azione": "RIBILANCIA",
                "Turnover": turnover, "Fondi": int((cur_w > 1e-6).sum()),
                "Soglia correlazione": rr["used_corr_threshold"], "Ledoit-Wolf shrinkage": rr["lw_shrinkage"]
            })

        rr = rets.loc[d, funds].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        value *= (1.0 + float(cur_w @ rr))
        path.append((d, value))
        # Drift between rebalances.
        gross = cur_w * (1.0 + rr)
        if float(gross.sum()) > 0:
            cur_w = gross / float(gross.sum())

    pidx = pd.Series(dict(path), name="BKT SAT Thematic Dynamic 70-30").sort_index()
    tw = pd.DataFrame(target_weights).T.sort_index()
    rebs = pd.DataFrame(reb_rows)
    ll = pd.concat(leadership_long, ignore_index=True) if leadership_long else pd.DataFrame()
    exl = pd.concat(excluded_long, ignore_index=True) if excluded_long else pd.DataFrame()
    err = pd.DataFrame(errors)
    return {
        "portfolio_index": pidx,
        "rebalances": rebs,
        "target_weights": tw,
        "leadership_long": ll,
        "excluded_long": exl,
        "errors": err,
        "first_signal": allocations[0][1],
        "last_date": pidx.index[-1],
    }


def normalize_levels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().sort_index()
    firsts = {c: out[c].first_valid_index() for c in out.columns}
    lasts = {c: out[c].last_valid_index() for c in out.columns}
    if any(v is None for v in firsts.values()):
        raise ValueError("Una o più serie di confronto sono vuote.")
    start = max(firsts.values()); end = min(lasts.values())
    out = out.loc[(out.index >= start) & (out.index <= end)].ffill().dropna(how="any")
    if out.empty:
        raise ValueError("Le serie di confronto non hanno un periodo comune.")
    return out / out.iloc[0] * 100.0


def performance_metrics(levels: pd.DataFrame, rf: float = 0.0) -> pd.DataFrame:
    norm = normalize_levels(levels)
    weekly = norm.resample("W-FRI").last().ffill().dropna(how="all")
    rows = []
    for c in norm.columns:
        s = norm[c].dropna()
        years = (s.index[-1] - s.index[0]).days / 365.25
        cum = float(s.iloc[-1] / s.iloc[0] - 1.0)
        ann = (1.0 + cum) ** (1.0 / years) - 1.0 if years > 0 and cum > -1 else np.nan
        r = weekly[c].pct_change(fill_method=None).dropna()
        vol = float(r.std() * np.sqrt(WEEKS)) if len(r) > 1 else np.nan
        sharpe = (ann - rf) / vol if np.isfinite(vol) and vol > 1e-12 else np.nan
        mdd = max_drawdown_from_levels(s)
        rows.append([c, cum, ann, vol, sharpe, mdd])
    return pd.DataFrame(rows, columns=["Serie", "Performance cumulativa", "Performance ann.", "Volatilita", "Sharpe", "Max Drawdown"]).set_index("Serie")


def rebase_series_from_start(s: pd.Series, start, end=None, name=None) -> pd.Series:
    """Rebase a level/NAV series to 100 on a nominal start date using the last value on/before start."""
    start = pd.Timestamp(start)
    end = pd.Timestamp(end) if end is not None else pd.Timestamp(s.index.max())
    x = s.sort_index().dropna()
    base_x = x.loc[:start]
    if base_x.empty:
        raise ValueError(f"La serie {name or s.name or ''} non ha un valore disponibile entro la data iniziale.")
    base = float(base_x.iloc[-1])
    if base <= 0:
        raise ValueError("Valore base non valido per il confronto.")
    after = x.loc[(x.index > start) & (x.index <= end)] / base * 100.0
    out = pd.concat([pd.Series([100.0], index=[start]), after])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.name = name or s.name
    return out
