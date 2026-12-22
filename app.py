import os
import random
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

DEFAULT_TICKERS_FILE = Path("tickers.txt")

BB_LENGTH = 55
BB_MULT = 2.0

ICHI_CONV = 9
ICHI_BASE = 26
ICHI_SPAN_B = 52
ICHI_DISPLACEMENT = 26

TIMEFRAMES = {
    "15m": ("15m", "1mo", 120),
    "1h":  ("1h",  "6mo", 120),
    "1d":  ("1d",  "1y",  110),
    "1w":  ("1wk", "5y",  110),
}


def load_tickers(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Tickers file not found: {path}")

    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
        if df.empty:
            return []
        col = "Ticker" if "Ticker" in df.columns else df.columns[0]
        raw = df[col].dropna().astype(str).tolist()
    else:
        raw = []
        for line in path.read_text(encoding="utf-8").splitlines():
            clean = line.split("#", 1)[0].strip()
            if clean:
                raw.extend(part.strip() for part in clean.split(","))

    tickers = [
        t.upper().replace(".", "-")
        for t in raw
        if t and t.strip().upper() not in {"", "NAN", "TICKER"}
    ]
    return list(dict.fromkeys(tickers))


def donchian_mid(high: pd.Series, low: pd.Series, length: int) -> pd.Series:
    return (
        high.rolling(length, min_periods=length).max()
        + low.rolling(length, min_periods=length).min()
    ) / 2.0


def trailing_true_count(mask: pd.Series) -> int:
    count = 0
    for val in reversed(mask.fillna(False).to_numpy(dtype=bool)):
        if val:
            count += 1
        else:
            break
    return count


def check_ichimoku(df: pd.DataFrame) -> dict | None:
    high, low, close = df["High"], df["Low"], df["Close"]

    conv = donchian_mid(high, low, ICHI_CONV)
    base = donchian_mid(high, low, ICHI_BASE)
    span_a = ((conv + base) / 2.0).shift(ICHI_DISPLACEMENT - 1)
    span_b = donchian_mid(high, low, ICHI_SPAN_B).shift(ICHI_DISPLACEMENT - 1)

    cloud_top = pd.concat([span_a, span_b], axis=1).max(axis=1)
    cloud_bot = pd.concat([span_a, span_b], axis=1).min(axis=1)

    valid = cloud_top.notna() & cloud_bot.notna() & close.notna()
    above_streak = trailing_true_count((close > cloud_top) & valid)
    below_streak = trailing_true_count((close < cloud_bot) & valid)

    if 1 <= above_streak <= 2:
        return {
            "Signal": "Above Cloud",
            "Candles": above_streak,
            "Close": round(float(close.iloc[-1]), 2),
            "Cloud_Top": round(float(cloud_top.iloc[-1]), 2),
            "Cloud_Bot": round(float(cloud_bot.iloc[-1]), 2),
        }
    if 1 <= below_streak <= 2:
        return {
            "Signal": "Below Cloud",
            "Candles": below_streak,
            "Close": round(float(close.iloc[-1]), 2),
            "Cloud_Top": round(float(cloud_top.iloc[-1]), 2),
            "Cloud_Bot": round(float(cloud_bot.iloc[-1]), 2),
        }
    return None


def check_bollinger_55(df: pd.DataFrame) -> dict | None:
    close = df["Close"]
    basis = close.rolling(BB_LENGTH, min_periods=BB_LENGTH).mean()
    dev = BB_MULT * close.rolling(BB_LENGTH, min_periods=BB_LENGTH).std(ddof=0)
    upper = basis + dev
    lower = basis - dev

    if len(close) < 4 or pd.isna(upper.iloc[-1]) or pd.isna(lower.iloc[-1]):
        return None

    in_band = (close >= lower) & (close <= upper)
    above_band = close > upper
    below_band = close < lower

    for offset in (0, 1):
        idx = len(close) - 1 - offset
        if idx < 1:
            break
        if not bool(in_band.iloc[idx:].all()):
            continue

        if bool(above_band.iloc[idx - 1]) and bool(in_band.iloc[idx]):
            return {
                "Signal": "Re-Entered From Above",
                "Candles": offset + 1,
                "Close": round(float(close.iloc[-1]), 2),
                "BB_Basis": round(float(basis.iloc[-1]), 2),
                "BB_Upper": round(float(upper.iloc[-1]), 2),
                "BB_Lower": round(float(lower.iloc[-1]), 2),
            }
        if bool(below_band.iloc[idx - 1]) and bool(in_band.iloc[idx]):
            return {
                "Signal": "Re-Entered From Below",
                "Candles": offset + 1,
                "Close": round(float(close.iloc[-1]), 2),
                "BB_Basis": round(float(basis.iloc[-1]), 2),
                "BB_Upper": round(float(upper.iloc[-1]), 2),
                "BB_Lower": round(float(lower.iloc[-1]), 2),
            }
    return None


def _format_scale(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    abs_val = abs(val)
    if abs_val >= 1e12:
        return f"{val / 1e12:.2f}T"
    if abs_val >= 1e9:
        return f"{val / 1e9:.2f}B"
    if abs_val >= 1e6:
        return f"{val / 1e6:.2f}M"
    return f"{val:.2f}"


def _format_metric_with_growth(val: float | None, growth: float | None) -> str:
    val_str = _format_scale(val)
    if val_str == "N/A":
        return "N/A"
    if growth is None or pd.isna(growth):
        return val_str
    pct = growth * 100.0
    sign = "+" if pct > 0 else ""
    return f"{val_str} {sign}{pct:.1f}%"


def _series_yoy_growth(stmt: pd.DataFrame, row_names: list[str]) -> float | None:
    if stmt is None or stmt.empty or stmt.shape[1] < 2:
        return None
    for name in row_names:
        if name in stmt.index:
            s = stmt.loc[name].dropna()
            if len(s) >= 2 and float(s.iloc[1]) != 0:
                return (float(s.iloc[0]) - float(s.iloc[1])) / abs(float(s.iloc[1]))
    return None


def _series_latest(stmt: pd.DataFrame, row_names: list[str]) -> float | None:
    if stmt is None or stmt.empty:
        return None
    for name in row_names:
        if name in stmt.index:
            s = stmt.loc[name].dropna()
            if not s.empty:
                return float(s.iloc[0])
    return None


def _rating_from_counts(strong_buy: int, buy: int, hold: int, sell: int, strong_sell: int) -> str | None:
    total = strong_buy + buy + hold + sell + strong_sell
    if total <= 0:
        return None
    score = (
        strong_buy * 1.0
        + buy * 2.0
        + hold * 3.0
        + sell * 4.0
        + strong_sell * 5.0
    ) / total
    if score <= 1.5:
        return "Strong Buy"
    if score <= 2.5:
        return "Buy"
    if score <= 3.5:
        return "Hold"
    if score <= 4.5:
        return "Sell"
    return "Strong Sell"


def _rating_from_df(df: pd.DataFrame | None) -> str | None:
    if df is None or df.empty:
        return None
    row = df.iloc[0]
    cols = {c.lower(): c for c in df.columns}
    keys = ["strongbuy", "buy", "hold", "sell", "strongsell"]
    if all(k in cols for k in keys):
        return _rating_from_counts(
            int(row[cols["strongbuy"]] or 0),
            int(row[cols["buy"]] or 0),
            int(row[cols["hold"]] or 0),
            int(row[cols["sell"]] or 0),
            int(row[cols["strongsell"]] or 0),
        )
    return None


def _get_finnhub_key() -> str:
    try:
        if "FINNHUB_API_KEY" in st.secrets:
            return str(st.secrets["FINNHUB_API_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("FINNHUB_API_KEY", "").strip()


def _fetch_finnhub_analyst(ticker: str, api_key: str) -> tuple[str | None, str | None]:
    rating = None
    target = None
    try:
        r = requests.get(
            "https://finnhub.io/api/v1/stock/recommendation",
            params={"symbol": ticker, "token": api_key},
            timeout=6,
        )
        if r.ok:
            data = r.json()
            if isinstance(data, list) and data:
                latest = data[0]
                rating = _rating_from_counts(
                    int(latest.get("strongBuy") or 0),
                    int(latest.get("buy") or 0),
                    int(latest.get("hold") or 0),
                    int(latest.get("sell") or 0),
                    int(latest.get("strongSell") or 0),
                )
    except Exception:
        pass

    try:
        r = requests.get(
            "https://finnhub.io/api/v1/stock/price-target",
            params={"symbol": ticker, "token": api_key},
            timeout=6,
        )
        if r.ok:
            data = r.json()
            if isinstance(data, dict):
                val = data.get("targetMean") or data.get("targetMedian")
                if val is not None and float(val) > 0:
                    target = f"{float(val):.2f}"
    except Exception:
        pass

    return rating, target


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_fundamentals(ticker: str) -> dict[str, str]:
    result = {
        "Revenue": "N/A",
        "Net Income": "N/A",
        "Rating": "N/A",
        "Price Target": "N/A",
        "_debug": "",
    }
    debug_notes: list[str] = []
    t = yf.Ticker(ticker)

    info: dict = {}
    try:
        info = t.info or {}
        if not info:
            debug_notes.append("info:empty")
    except Exception as exc:
        debug_notes.append(f"info:err({exc})")

    # Revenue & Net Income (+ YoY growth)
    revenue = info.get("totalRevenue")
    rev_growth = info.get("revenueGrowth")
    net_income = info.get("netIncomeToCommon")
    ni_growth = info.get("earningsGrowth")

    if revenue is None or rev_growth is None or net_income is None or ni_growth is None:
        try:
            inc = t.income_stmt
            if revenue is None:
                revenue = _series_latest(inc, ["Total Revenue", "Operating Revenue"])
            if rev_growth is None:
                rev_growth = _series_yoy_growth(inc, ["Total Revenue", "Operating Revenue"])
            if net_income is None:
                net_income = _series_latest(inc, ["Net Income", "Net Income Common Stockholders"])
            if ni_growth is None:
                ni_growth = _series_yoy_growth(inc, ["Net Income", "Net Income Common Stockholders"])
        except Exception as exc:
            debug_notes.append(f"inc:err({exc})")

    result["Revenue"] = _format_metric_with_growth(revenue, rev_growth)
    result["Net Income"] = _format_metric_with_growth(net_income, ni_growth)

    # Analyst Rating
    rating_raw = info.get("recommendationKey") or info.get("averageAnalystRating")
    if isinstance(rating_raw, str) and rating_raw.strip():
        result["Rating"] = rating_raw.replace("_", " ").title()
    else:
        for attr in ("recommendations_summary", "recommendations"):
            try:
                derived = _rating_from_df(getattr(t, attr, None))
                if derived:
                    result["Rating"] = derived
                    break
            except Exception as exc:
                debug_notes.append(f"{attr}:err({exc})")

        if result["Rating"] == "N/A":
            try:
                ud = t.upgrades_downgrades
                if ud is not None and not ud.empty and "ToGrade" in ud.columns:
                    grades = ud["ToGrade"].dropna()
                    if not grades.empty and str(grades.iloc[0]).strip():
                        result["Rating"] = str(grades.iloc[0]).strip().title()
            except Exception as exc:
                debug_notes.append(f"ud:err({exc})")

    # Price Target
    try:
        pt = t.analyst_price_targets
        if isinstance(pt, dict):
            val = pt.get("mean") or pt.get("median")
            if val is not None and not pd.isna(val):
                result["Price Target"] = f"{float(val):.2f}"
        elif isinstance(pt, pd.DataFrame) and not pt.empty:
            for col in ("mean", "Mean", "median", "Median"):
                if col in pt.columns and not pd.isna(pt[col].iloc[0]):
                    result["Price Target"] = f"{float(pt[col].iloc[0]):.2f}"
                    break
    except Exception as exc:
        debug_notes.append(f"pt:err({exc})")

    if result["Price Target"] == "N/A":
        val = info.get("targetMeanPrice") or info.get("targetMedianPrice")
        if val is not None and not pd.isna(val):
            result["Price Target"] = f"{float(val):.2f}"

    # Optional Finnhub fallback if Yahoo returned N/A
    if result["Rating"] == "N/A" or result["Price Target"] == "N/A":
        fh_key = _get_finnhub_key()
        if fh_key:
            fh_rating, fh_target = _fetch_finnhub_analyst(ticker, fh_key)
            if result["Rating"] == "N/A" and fh_rating:
                result["Rating"] = fh_rating
            if result["Price Target"] == "N/A" and fh_target:
                result["Price Target"] = fh_target
        else:
            debug_notes.append("finnhub:no_key")

    result["_debug"] = " | ".join(debug_notes)
    return result


def fetch_history(ticker: str, interval: str, period: str, retries: int = 2) -> pd.DataFrame:
    for attempt in range(retries + 1):
        try:
            df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)
            if df is not None and not df.empty and {"High", "Low", "Close"}.issubset(df.columns):
                clean = df.dropna(subset=["High", "Low", "Close"])
                if not clean.empty:
                    return clean
        except Exception:
            pass
        if attempt < retries:
            time.sleep(0.7 * (attempt + 1) + random.uniform(0, 0.3))
    return pd.DataFrame()


@st.cache_data(ttl=900, show_spinner=False)
def run_scan_cached(timeframe: str, limit: int, ticker_tuple: tuple[str, ...]):
    interval, period, min_bars = TIMEFRAMES[timeframe]
    targets = list(ticker_tuple[:limit]) if limit > 0 else list(ticker_tuple)

    ichi_rows: list[dict] = []
    bb_rows: list[dict] = []
    fundamentals_cache: dict[str, dict[str, str]] = {}
    debug_rows: list[dict] = []
    loaded = 0
    skipped_short = 0
    failed = 0

    for i, ticker in enumerate(targets):
        df = fetch_history(ticker, interval, period)
        if df.empty:
            failed += 1
            continue

        loaded += 1
        if len(df) < min_bars:
            skipped_short += 1
            continue

        ichi = check_ichimoku(df)
        bb = check_bollinger_55(df)

        if ichi or bb:
            if ticker not in fundamentals_cache:
                fundamentals_cache[ticker] = fetch_fundamentals(ticker)
                time.sleep(0.25)
            fund = fundamentals_cache[ticker]
            clean_fund = {k: v for k, v in fund.items() if not k.startswith("_")}

            if fund.get("Rating") == "N/A" or fund.get("Price Target") == "N/A":
                debug_rows.append({"Ticker": ticker, "Notes": fund.get("_debug", "")})

            if ichi:
                ichi_rows.append({"Ticker": ticker, **ichi, **clean_fund})
            if bb:
                bb_rows.append({"Ticker": ticker, **bb, **clean_fund})

        if i < len(targets) - 1:
            time.sleep(0.15)

    ichi_cols = [
        "Ticker", "Signal", "Candles", "Close", "Cloud_Top", "Cloud_Bot",
        "Revenue", "Net Income", "Rating", "Price Target",
    ]
    bb_cols = [
        "Ticker", "Signal", "Candles", "Close", "BB_Basis", "BB_Upper", "BB_Lower",
        "Revenue", "Net Income", "Rating", "Price Target",
    ]

    ichi_df = pd.DataFrame(ichi_rows, columns=ichi_cols)
    bb_df = pd.DataFrame(bb_rows, columns=bb_cols)
    debug_df = pd.DataFrame(debug_rows, columns=["Ticker", "Notes"])
    stats = {
        "requested": len(targets),
        "loaded": loaded,
        "failed": failed,
        "skipped_short": skipped_short,
        "as_of": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
    }
    return ichi_df, bb_df, stats, debug_df


st.set_page_config(page_title="MAFX Screener", layout="wide")
st.title("MAFX Screener — Ichimoku & BB(55)")

col1, col2, col3 = st.columns([1, 1, 0.5])
with col1:
    timeframe = st.selectbox("Timeframe", options=list(TIMEFRAMES.keys()), index=2)
with col2:
    max_tickers = st.number_input("Max tickers (0 = all)", min_value=0, max_value=500, value=15, step=5)
with col3:
    st.write("")
    st.write("")
    if st.button("Clear Cache"):
        st.cache_data.clear()
        st.rerun()

if st.button("Run Scan", type="primary"):
    try:
        tickers = load_tickers(DEFAULT_TICKERS_FILE)
    except Exception as exc:
        st.error(f"Failed to read {DEFAULT_TICKERS_FILE}: {exc}")
        st.stop()

    if not tickers:
        st.warning("tickers.txt is empty.")
        st.stop()

    count_label = min(len(tickers), int(max_tickers)) if max_tickers else len(tickers)
    with st.spinner(f"Scanning {count_label} tickers on {timeframe}..."):
        ichi_df, bb_df, stats, debug_df = run_scan_cached(timeframe, int(max_tickers), tuple(tickers))

    st.caption(
        f"As of {stats['as_of']} | Requested: {stats['requested']} | "
        f"Loaded: {stats['loaded']} | Failed: {stats['failed']} | "
        f"Short history skipped: {stats['skipped_short']}"
    )

    st.subheader("Ichimoku Cloud Breakouts (Max 2 Candles)")
    st.dataframe(ichi_df, use_container_width=True, hide_index=True)

    st.subheader("Bollinger Bands 55 Re-Entry (Max 2 Candles)")
    st.dataframe(bb_df, use_container_width=True, hide_index=True)

    if not debug_df.empty:
        with st.expander("Analyst Data Diagnostics (N/A rows)"):
            st.dataframe(debug_df, use_container_width=True, hide_index=True)
