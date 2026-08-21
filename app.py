from __future__ import annotations

import io
import time
import pandas as pd
import streamlit as st

from data_io import read_price_upload
from engine import (
    clean_prices, weekly_prices, run_date, reconstruct_bimonthly,
    normalize_levels, performance_metrics, rebase_series_from_start,
)

VERSION = "v7"
FIXED_START = pd.Timestamp("2024-09-01")

st.set_page_config(page_title="BKT SAT Thematic Equity - Dynamic 70/30", layout="wide")
st.title("BKT SAT Thematic Equity – Dynamic 70/30")
st.caption(
    "Satellite tematico: 70% Momentum / 30% Rischio, 3–5 fondi, max 40%, "
    "Risk Model 3Y weekly + Ledoit-Wolf, ribilanciamento bimestrale dal 01/09/2024."
)

with st.expander("Metodologia del modello", expanded=False):
    st.markdown(
        """
- **Leadership:** 45% Momentum 6M + 35% Momentum 3M + 10% Momentum 12M + 10% Relative Strength 6M vs MSCI World.
- **Mix di allocazione:** **70% Momentum / 30% Rischio**.
- **Componente Rischio:** Minimum Variance con matrice di covarianza **Ledoit-Wolf su 3 anni settimanali**.
- **Numero fondi:** dinamico, da **3 a 5**.
- **Peso massimo per fondo:** **40%**.
- **Filtro duplicazioni:** correlazione iniziale 0,90, con rilassamento automatico se necessario.
- **Ribilanciamento storico:** **ogni 2 mesi**, sempre a partire dal **01/09/2024**. Nessun buffer: a ogni data prevista viene applicata la nuova allocazione.
- **Walk-forward:** ogni ribilanciamento usa solo i dati disponibili fino a quella data, senza look-ahead.
        """
    )


def build_excel(sheets: dict[str, pd.DataFrame | pd.Series], info: dict[str, object]) -> bytes:
    """Create a robust XLSX. Info is written first so the workbook always has a visible sheet."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as wr:
        info_df = pd.DataFrame({"Voce": list(info.keys()), "Valore": [str(v) for v in info.values()]})
        info_df.to_excel(wr, sheet_name="Info", index=False)
        for name, obj in sheets.items():
            safe = str(name)[:31]
            if isinstance(obj, pd.Series):
                obj.to_frame().to_excel(wr, sheet_name=safe)
            elif isinstance(obj, pd.DataFrame):
                obj.to_excel(wr, sheet_name=safe, index=True)
    return output.getvalue()


with st.sidebar:
    st.header("Setup")
    portfolio_name = st.text_input("Nome portafoglio", "BKT SAT Thematic Dynamic 70-30")
    rf = st.number_input("Risk-free annuo (%)", value=0.0, step=0.10) / 100.0
    coverage = st.slider("Copertura minima dati 3Y (%)", 75, 100, 90, 5) / 100.0

    st.divider()
    st.markdown("**Mix modello**")
    momentum_mix = st.slider("Peso Momentum (%)", 50, 90, 70, 5) / 100.0
    st.caption(f"Rischio: {(1-momentum_mix)*100:.0f}%")

    st.divider()
    st.markdown("**Leadership recente**")
    w6 = st.number_input("Momentum 6M (%)", 0, 100, 45, 5)
    w3 = st.number_input("Momentum 3M (%)", 0, 100, 35, 5)
    w12 = st.number_input("Momentum 12M (%)", 0, 100, 10, 5)
    wrs = st.number_input("RS 6M vs World (%)", 0, 100, 10, 5)
    total_sig = w6 + w3 + w12 + wrs
    if total_sig != 100:
        st.warning(f"I pesi segnale sommano a {total_sig}%. Verranno normalizzati.")
    ret_shrink = st.slider("Shrinkage expected return (%)", 0, 60, 20, 5) / 100.0

    st.divider()
    st.markdown("**Vincoli Satellite**")
    min_const = st.number_input("Minimo fondi", 3, 5, 3, 1)
    max_const = st.number_input("Massimo fondi", 3, 5, 5, 1)
    if max_const < min_const:
        st.error("Il massimo fondi deve essere >= del minimo.")
    max_w = st.number_input("Peso massimo per fondo (%)", 25.0, 50.0, 40.0, 2.5) / 100.0

    st.divider()
    st.markdown("**Robustezza**")
    corr_threshold = st.slider("Filtro correlazione iniziale", 0.80, 0.97, 0.90, 0.01)
    corr_max_relax = st.slider("Massimo rilassamento correlazione", 0.90, 0.99, 0.97, 0.01)
    candidate_cap = st.number_input("Max candidati dopo filtro", 5, 12, 8, 1)
    conviction_alpha = st.slider("Intensità Momentum", 1.0, 5.0, 3.0, 0.5)

params = {
    "rf": rf,
    "coverage": coverage,
    "momentum_mix": momentum_mix,
    "w12": w12 / 100.0,
    "w6": w6 / 100.0,
    "w3": w3 / 100.0,
    "wrs": wrs / 100.0,
    "ret_shrink": ret_shrink,
    "min_const": int(min_const),
    "max_const": int(max_const),
    "max_w": max_w,
    "corr_threshold": corr_threshold,
    "corr_max_relax": max(corr_max_relax, corr_threshold),
    "candidate_cap": int(candidate_cap),
    "conviction_alpha": conviction_alpha,
}

st.subheader("1. Carica le serie storiche")
st.write(
    "Carica il normale CSV/Excel con **Data + fondi tematici + MSCI World**. "
    "Sono supportati anche CSV italiani con punto e virgola e virgola decimale. "
    "Per ricostruire il portafoglio dal 01/09/2024 con Risk Model 3Y, lo storico dovrebbe partire circa dal 01/09/2021."
)
main_file = st.file_uploader("CSV / Excel", type=["csv", "xlsx", "xls"], key="main_data")

prices = weekly = benchmark = None
if main_file is not None:
    try:
        raw = read_price_upload(main_file)
        prices = clean_prices(raw)
        cols = list(prices.columns)
        exact = [c for c in cols if "msci world" in c.lower()]
        broad = [c for c in cols if "msci" in c.lower() and "world" in c.lower()]
        default_b = exact[0] if exact else (broad[0] if broad else cols[-1])
        benchmark = st.selectbox("Colonna benchmark MSCI World", cols, index=cols.index(default_b))
        weekly = weekly_prices(prices)
        nfunds = len([c for c in prices.columns if c != benchmark])
        if nfunds < 3:
            raise ValueError("Servono almeno 3 fondi oltre a MSCI World.")
        st.success(
            f"Dataset letto: **{nfunds} fondi + benchmark** | "
            f"{prices.index.min().date()} → {prices.index.max().date()} | {len(prices)} osservazioni"
        )
        if prices.index.min() > pd.Timestamp("2021-09-15"):
            st.warning("Lo storico parte troppo tardi per ricostruire in modo pieno il primo Risk Model 3Y del 01/09/2024.")
        with st.expander("Controlla dati e colonne"):
            st.dataframe(prices.tail(10), use_container_width=True)
    except Exception as e:
        prices = weekly = benchmark = None
        st.error(f"Errore lettura dataset: {e}")

if prices is not None and benchmark is not None:
    tabs = st.tabs(["📌 Allocazione attuale", "🗓️ Storico bimestrale", "📊 Confronto", "ℹ️ Metodo"])

    with tabs[0]:
        st.subheader("Allocazione attuale")
        latest = prices.index.max().date()
        calc_date = st.date_input(
            "Data di calcolo", value=latest,
            min_value=prices.index.min().date(), max_value=latest,
            key="current_date",
        )
        if st.button("Calcola allocazione attuale", type="primary", use_container_width=True):
            try:
                t0 = time.time()
                # Use last observed date on or before the selected date.
                eligible = prices.index[prices.index <= pd.Timestamp(calc_date)]
                if len(eligible) == 0:
                    raise ValueError("Nessun dato disponibile entro la data scelta.")
                sig = eligible[-1]
                res = run_date(weekly, benchmark, sig, params)
                st.session_state["current_v7"] = res
                st.success(f"Calcolo completato in {time.time()-t0:.1f}s | data segnale {sig.date()}")
            except Exception as e:
                st.error(str(e))

        res = st.session_state.get("current_v7")
        if res is not None:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Fondi selezionati", res["selected_k"])
            c2.metric("Expected Return modello", f"{res['expected_return']:.2%}")
            c3.metric("Volatilità stimata", f"{res['vol']:.2%}")
            c4.metric("LW shrinkage", f"{res['lw_shrinkage']:.2%}")

            alloc = pd.concat([
                res["full_weights"].rename("Peso finale"),
                res["momentum_weights"].rename("Peso Momentum puro"),
                res["risk_weights"].rename("Peso Risk puro"),
            ], axis=1)
            alloc = alloc[alloc["Peso finale"] > 1e-8].sort_values("Peso finale", ascending=False)
            st.subheader("Pesi proposti")
            st.dataframe((alloc * 100).style.format("{:.2f}%"), use_container_width=True)

            st.subheader("Leadership")
            show_cols = ["Leadership Score", "Momentum 6M", "Momentum 3M", "Momentum 12M", "RS 6M vs World", "Volatilita 3Y", "Max Drawdown 3Y"]
            m = res["metrics"][show_cols].copy()
            st.dataframe(m.style.format({
                "Leadership Score": "{:.3f}", "Momentum 6M": "{:.2%}", "Momentum 3M": "{:.2%}",
                "Momentum 12M": "{:.2%}", "RS 6M vs World": "{:.2%}", "Volatilita 3Y": "{:.2%}",
                "Max Drawdown 3Y": "{:.2%}",
            }), use_container_width=True)

            try:
                xlsx = build_excel({
                    "Allocazione": alloc,
                    "Leadership": res["metrics"],
                    "Correlazioni": res["corr"],
                    "Soluzioni_3_5": res["solutions"],
                    "Duplicazioni": res["excluded"],
                }, {
                    "Versione": VERSION,
                    "Data segnale": res["date"].date(),
                    "Mix Momentum": f"{momentum_mix:.0%}",
                    "Mix Rischio": f"{1-momentum_mix:.0%}",
                    "Ribilanciamento storico": "Bimestrale dal 01/09/2024",
                })
                st.download_button(
                    "Scarica Excel allocazione attuale", xlsx,
                    file_name=f"{portfolio_name}_allocazione_{res['date'].date()}.xlsx".replace(" ", "_"),
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"Errore creazione Excel: {e}")

    with tabs[1]:
        st.subheader("Storico dei ribilanciamenti bimestrali")
        st.info(
            "La data iniziale è **fissa al 01/09/2024**. Le date successive sono 01/11/2024, 01/01/2025, "
            "01/03/2025, 01/05/2025, ecc. Se la data non è presente nello storico, il segnale usa l'ultima osservazione disponibile precedente."
        )
        st.write(f"**Data partenza portafoglio:** {FIXED_START.date()}")
        end_date = st.date_input(
            "Data fine storico", value=prices.index.max().date(),
            min_value=max(FIXED_START.date(), prices.index.min().date()),
            max_value=prices.index.max().date(), key="hist_end",
        )
        if st.button("Ricostruisci storico bimestrale", type="primary", use_container_width=True):
            try:
                t0 = time.time()
                bt = reconstruct_bimonthly(prices, benchmark, FIXED_START, end_date, params)
                st.session_state["bt_v7"] = bt
                st.success(f"Ricostruzione completata in {time.time()-t0:.1f}s")
            except Exception as e:
                st.error(str(e))

        bt = st.session_state.get("bt_v7")
        if bt is not None:
            rebs = bt["rebalances"]
            st.metric("Ribilanciamenti", len(rebs))
            st.subheader("Storico pesi")
            weights_pct = bt["target_weights"] * 100
            st.dataframe(weights_pct.style.format("{:.2f}%"), use_container_width=True)

            st.subheader("Dettaglio ribilanciamenti")
            st.dataframe(rebs.style.format({
                "Turnover": "{:.2%}", "Soglia correlazione": "{:.2f}", "Ledoit-Wolf shrinkage": "{:.2%}"
            }), use_container_width=True)

            new = bt["portfolio_index"]
            world = rebase_series_from_start(prices[benchmark], FIXED_START, new.index.max(), "MSCI World")
            levels = pd.concat([new.rename(portfolio_name), world], axis=1)
            norm = normalize_levels(levels)
            met = performance_metrics(levels, rf=rf)
            st.subheader("Confronto diretto con MSCI World")
            st.line_chart(norm)
            st.dataframe(met.style.format({
                "Performance cumulativa": "{:.2%}", "Performance ann.": "{:.2%}",
                "Volatilita": "{:.2%}", "Sharpe": "{:.2f}", "Max Drawdown": "{:.2%}",
            }), use_container_width=True)

            if not bt["errors"].empty:
                st.warning("Alcune date hanno generato un errore e sono elencate sotto.")
                st.dataframe(bt["errors"], use_container_width=True)

            try:
                xlsx = build_excel({
                    "Indice_Portafoglio": bt["portfolio_index"],
                    "Ribilanciamenti": rebs,
                    "Pesi_Target": bt["target_weights"],
                    "Leadership": bt["leadership_long"],
                    "Duplicazioni": bt["excluded_long"],
                    "Errori": bt["errors"],
                    "Confronto_World": met,
                }, {
                    "Versione": VERSION,
                    "Data partenza": FIXED_START.date(),
                    "Data fine": bt["last_date"].date(),
                    "Frequenza": "Bimestrale",
                    "Mix Momentum": f"{momentum_mix:.0%}",
                    "Mix Rischio": f"{1-momentum_mix:.0%}",
                    "Benchmark": benchmark,
                })
                st.download_button(
                    "Scarica Excel storico bimestrale", xlsx,
                    file_name=f"{portfolio_name}_storico_bimestrale.xlsx".replace(" ", "_"),
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"Errore creazione Excel: {e}")

    with tabs[2]:
        st.subheader("Confronto: World + Megatrend + Thematic precedente")
        bt = st.session_state.get("bt_v7")
        if bt is None:
            st.info("Prima ricostruisci lo storico bimestrale.")
        else:
            st.write("Carica un file con **Data + BKT SAT Megatrend + vecchio Thematic**. Il nuovo portafoglio e MSCI World sono già inclusi.")
            comp_file = st.file_uploader("File confronto", type=["csv", "xlsx", "xls"], key="comp_data")
            if comp_file is not None:
                try:
                    comp = clean_prices(read_price_upload(comp_file))
                    ccols = list(comp.columns)
                    meg_candidates = [c for c in ccols if "megatrend" in c.lower()]
                    old_candidates = [c for c in ccols if "thematic" in c.lower() or "tematic" in c.lower()]
                    meg_idx = ccols.index(meg_candidates[0]) if meg_candidates else 0
                    meg = st.selectbox("BKT SAT Megatrend", ccols, index=meg_idx)
                    old_opts = [c for c in ccols if c != meg]
                    old_default = 0
                    for i, c in enumerate(old_opts):
                        if c in old_candidates:
                            old_default = i; break
                    old = st.selectbox("Thematic precedente", old_opts, index=old_default)

                    new = bt["portfolio_index"].rename(portfolio_name)
                    world = rebase_series_from_start(prices[benchmark], FIXED_START, bt["last_date"], "MSCI World")
                    meg_s = rebase_series_from_start(comp[meg], FIXED_START, bt["last_date"], "BKT SAT Megatrend")
                    old_s = rebase_series_from_start(comp[old], FIXED_START, bt["last_date"], "Thematic precedente")
                    levels = pd.concat([new, world, meg_s, old_s], axis=1)
                    norm = normalize_levels(levels)
                    met = performance_metrics(levels, rf=rf)
                    st.line_chart(norm)
                    st.dataframe(met.style.format({
                        "Performance cumulativa": "{:.2%}", "Performance ann.": "{:.2%}",
                        "Volatilita": "{:.2%}", "Sharpe": "{:.2f}", "Max Drawdown": "{:.2%}",
                    }), use_container_width=True)
                except Exception as e:
                    st.error(f"Errore confronto: {e}")

    with tabs[3]:
        st.subheader("Processo operativo")
        st.markdown(
            """
**1.** Carica uno storico che parta almeno da settembre 2021.  
**2.** L'app calcola la leadership recente dei fondi con enfasi su 6M e 3M.  
**3.** Elimina le duplicazioni più evidenti tramite correlazione.  
**4.** Per 3, 4 e 5 fondi costruisce una componente Momentum e una componente Minimum Variance.  
**5.** I pesi finali sono il blend **70% Momentum / 30% Rischio**.  
**6.** Sceglie dinamicamente fra 3, 4 e 5 fondi.  
**7.** Nello storico ribilancia **ogni due mesi**, a partire sempre dal **01/09/2024**, senza buffer.  
**8.** La funzione **Allocazione attuale** calcola invece il portafoglio alla data più recente disponibile.
            """
        )
