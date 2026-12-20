import random
import time
from pathlib import Path

import pandas as pd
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
    "15m": ("15m", "1mo", 140),
    "1h": ("1h", "3mo", 140),
    "1d": ("1d", "1y", 120),
    "1w": ("1wk", "5y", 120),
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
            "Signal": "Breakout Above Cloud",
            "Candles": above_streak,
            "Close": round(float(close.iloc[-1]), 2),
            "Cloud_Top": round(float(cloud_top.iloc[-1]), 2),
            "Cloud_Bot": round(float(cloud_bot.iloc[-1]), 2),
        }
    if 1 <= below_streak <= 2:
        return {
            "Signal": "Breakout Below Cloud",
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

    if pd.isna(upper.iloc[-1]) or pd.isna(lower.iloc[-1]) or len(close) < 3:
        return None

    in_band = (close >= lower) & (close <= upper)
    from_above_cross = in_band & (close.shift(1) > upper.shift(1))
    from_below_cross = in_band & (close.shift(1) < lower.shift(1))

    for offset in (0, 1):
        idx = len(close) - 1 - offset
        if idx < 0:
            break
        if bool(in_band.iloc[idx:].all()):
            if bool(from_above_cross.iloc[idx]):
                return {
                    "Signal": "Crossed In From Above BB",
                    "Candles": offset + 1,
                    "Close": round(float(close.iloc[-1]), 2),
                    "BB_Upper": round(float(upper.iloc[-1]), 2),
                    "BB_Lower": round(float(lower.iloc[-1]), 2),
                }
            if bool(from_below_cross.iloc[idx]):
                return {
                    "Signal": "Crossed In From Below BB",
                    "Candles": offset + 1,
                    "Close": round(float(close.iloc[-1]), 2),
                    "BB_Upper": round(float(upper.iloc[-1]), 2),
                    "BB_Lower": round(float(lower.iloc[-1]), 2),
                }
    return None


def fetch_history(ticker: str, interval: str, period: str, retries: int = 2) -> pd.DataFrame:
    for attempt in range(retries + 1):
        try:
            df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True)
            if df is not None and not df.empty and {"High", "Low", "Close"}.issubset(df.columns):
                clean = df.dropna(subset=["High", "Low", "Close"])
                if not clean.empty:
                    return clean
        except Exception:
            pass
        if attempt < retries:
            time.sleep(0.8 * (attempt + 1) + random.uniform(0, 0.4))
    return pd.DataFrame()


def build_two_table_csv(timeframe: str, ichi_df: pd.DataFrame, bb_df: pd.DataFrame) -> str:
    header_ichi = f"ICHIMOKU BREAKOUTS - {timeframe.upper()} (MAX 2 CANDLES)\n"
    header_bb = f"\nBOLLINGER BANDS 55 RE-ENTRY - {timeframe.upper()} (MAX 2 CANDLES)\n"
    return (
        header_ichi
        + ichi_df.to_csv(index=False)
        + header_bb
        + bb_df.to_csv(index=False)
    )


@st.cache_data(ttl=900, show_spinner=False)
def run_scan_cached(timeframe: str, limit: int, ticker_tuple: tuple[str, ...]):
    interval, period, min_bars = TIMEFRAMES[timeframe]
    targets = list(ticker_tuple[:limit]) if limit > 0 else list(ticker_tuple)

    ichi_rows: list[dict] = []
    bb_rows: list[dict] = []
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
        if ichi:
            ichi_rows.append({"Ticker": ticker, **ichi})

        bb = check_bollinger_55(df)
        if bb:
            bb_rows.append({"Ticker": ticker, **bb})

        if i < len(targets) - 1:
            time.sleep(0.15)

    ichi_df = pd.DataFrame(
        ichi_rows, columns=["Ticker", "Signal", "Candles", "Close", "Cloud_Top", "Cloud_Bot"]
    )
    bb_df = pd.DataFrame(
        bb_rows, columns=["Ticker", "Signal", "Candles", "Close", "BB_Upper", "BB_Lower"]
    )
    stats = {
        "requested": len(targets),
        "loaded": loaded,
        "failed": failed,
        "skipped_short": skipped_short,
        "ichi_count": len(ichi_df),
        "bb_count": len(bb_df),
    }
    return ichi_df, bb_df, stats


st.set_page_config(page_title="MAFX Screener", layout="wide")
st.title("MAFX Screener — Ichimoku & BB(55)")

timeframe = st.selectbox("Timeframe", options=list(TIMEFRAMES.keys()), index=2)
max_tickers = st.number_input("Max tickers (0 = all)", min_value=0, max_value=500, value=15, step=5)
run_clicked = st.button("Run Scan", type="primary")

if run_clicked:
    try:
        tickers = load_tickers(DEFAULT_TICKERS_FILE)
    except Exception as exc:
        st.error(f"Failed to read {DEFAULT_TICKERS_FILE}: {exc}")
        st.stop()

    if not tickers:
        st.warning("tickers.txt is empty.")
        st.stop()

    with st.spinner(f"Scanning {min(len(tickers), int(max_tickers)) if max_tickers else len(tickers)} tickers on {timeframe}..."):
        ichi_df, bb_df, stats = run_scan_cached(timeframe, int(max_tickers), tuple(tickers))

    csv_text = build_two_table_csv(timeframe, ichi_df, bb_df)

    st.caption(
        f"Requested: {stats['requested']} | Loaded: {stats['loaded']} | "
        f"Failed: {stats['failed']} | Short history skipped: {stats['skipped_short']}"
    )

    st.subheader("Ichimoku Breakouts (Max 2 Candles)")
    st.dataframe(ichi_df, use_container_width=True)

    st.subheader("Bollinger Bands 55 Re-Entry (Max 2 Candles)")
    st.dataframe(bb_df, use_container_width=True)

    st.download_button(
        label="Download Two-Table CSV",
        data=csv_text.encode("utf-8"),
        file_name=f"nas100_signals_{timeframe}.csv",
        mime="text/csv",
    )
