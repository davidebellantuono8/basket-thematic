from __future__ import annotations

import io
import re
from typing import Iterable

import numpy as np
import pandas as pd


_MISSING = {"", "-", "--", "---", "n/a", "na", "n.d.", "nd", "n.d", "null", "none", "nan", "#n/a"}


def _decode_csv_bytes(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")


def _date_score(series: pd.Series) -> float:
    if len(series) == 0:
        return 0.0
    sample = series.dropna().astype(str).str.strip().head(80)
    if sample.empty:
        return 0.0
    parsed = pd.to_datetime(sample, errors="coerce", dayfirst=True)
    return float(parsed.notna().mean())


def _frame_score(df: pd.DataFrame) -> float:
    if df is None or df.empty or df.shape[1] < 2:
        return -1e9
    # Reward usable columns and a clearly parseable date field among the first few columns.
    date_best = max((_date_score(df[c]) for c in df.columns[: min(4, len(df.columns))]), default=0.0)
    nonempty = sum(df[c].astype(str).str.strip().replace("nan", "").ne("").mean() > 0.20 for c in df.columns)
    return 10.0 * date_best + min(df.shape[1], 40) + 0.25 * nonempty


def _read_csv_robust(data: bytes) -> pd.DataFrame:
    text = _decode_csv_bytes(data)
    # Remove NULs sometimes produced by UTF-16-ish exports; latin fallback still leaves them visible.
    text = text.replace("\x00", "")

    candidates: list[tuple[float, pd.DataFrame]] = []
    # Many Italian exports are semicolon-delimited with decimal comma. Try that first.
    seps: Iterable[str] = (";", "\t", ",", "|")
    for skip in range(0, 12):
        for sep in seps:
            try:
                df = pd.read_csv(
                    io.StringIO(text),
                    sep=sep,
                    skiprows=skip,
                    dtype=str,
                    engine="python",
                    on_bad_lines="skip",
                )
                # Drop fully empty/unnamed trailing columns.
                df = df.dropna(axis=1, how="all")
                df = df.loc[:, [c for c in df.columns if str(c).strip() and not str(c).lower().startswith("unnamed")]]
                score = _frame_score(df)
                if score > -1e8:
                    candidates.append((score, df))
            except Exception:
                pass

    if not candidates:
        raise ValueError("CSV non leggibile. Prova a salvarlo nuovamente come CSV o Excel.")

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def read_uploaded_table(uploaded) -> pd.DataFrame:
    """Read Streamlit UploadedFile with Italian/European CSV support."""
    name = uploaded.name.lower()
    data = uploaded.getvalue()
    if name.endswith(".csv") or name.endswith(".txt"):
        return _read_csv_robust(data)
    if name.endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(data), dtype=object, engine="openpyxl")
    if name.endswith(".xls"):
        return pd.read_excel(io.BytesIO(data), dtype=object, engine="xlrd")
    raise ValueError("Formato non supportato. Usa CSV, XLSX o XLS.")


def parse_locale_number(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value) if np.isfinite(value) else np.nan

    s = str(value).strip().replace("\u00a0", " ")
    if s.lower() in _MISSING:
        return np.nan
    s = s.replace("%", "").replace("€", "").replace("$", "").replace("£", "").strip()
    s = re.sub(r"\s+", "", s)
    # Parentheses are occasionally used for negatives.
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1]

    # European: 1.234,56 -> 1234.56. Decimal comma: 123,45 -> 123.45.
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and 1 <= len(parts[1]) <= 6:
            s = parts[0].replace(".", "") + "." + parts[1]
        else:
            s = s.replace(",", "")
    elif "." in s:
        # If dots look like thousands separators only, remove them. Otherwise keep decimal dot.
        parts = s.split(".")
        if len(parts) > 2 and all(len(p) == 3 for p in parts[1:]):
            s = "".join(parts)

    s = re.sub(r"[^0-9eE+\-.]", "", s)
    try:
        x = float(s)
        return -x if neg else x
    except Exception:
        return np.nan


def prepare_price_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Detect date column, convert European numbers, return Data first + numeric series."""
    if raw is None or raw.empty:
        raise ValueError("Dataset vuoto.")

    df = raw.copy()
    # Normalize headings.
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(axis=1, how="all")
    if df.shape[1] < 2:
        raise ValueError("Il file contiene una sola colonna. Verifica il separatore del CSV.")

    # Find the most date-like column, giving preference to the first 4 columns.
    scores = {c: _date_score(df[c]) for c in df.columns[: min(6, len(df.columns))]}
    date_col = max(scores, key=scores.get)
    if scores[date_col] < 0.55:
        raise ValueError("Non riesco a riconoscere la colonna Data nel CSV.")

    dates = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
    out = pd.DataFrame({"Data": dates})

    for c in df.columns:
        if c == date_col:
            continue
        vals = df[c].map(parse_locale_number)
        # Keep only columns with a meaningful amount of numeric data.
        if vals.notna().sum() >= max(5, int(0.10 * len(vals))):
            name = str(c).strip() or f"Serie_{len(out.columns)}"
            # Avoid duplicate names after normalization.
            base = name
            k = 2
            while name in out.columns:
                name = f"{base}_{k}"
                k += 1
            out[name] = vals

    out = out.dropna(subset=["Data"]).sort_values("Data")
    if out.shape[1] < 2:
        raise ValueError(
            "Non trovo serie numeriche nel file. Se il CSV usa virgola decimale/semicolon, questa versione dovrebbe riconoscerlo: "
            "se l'errore resta, carica il CSV esatto per verificare il formato."
        )
    return out


def read_price_upload(uploaded) -> pd.DataFrame:
    return prepare_price_table(read_uploaded_table(uploaded))
