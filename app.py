import random
import re
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from bs4 import BeautifulSoup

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

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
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


def _parse_date_str(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = re.sub(r"\s*\([^)]*\)", "", str(raw)).strip()
    if not cleaned or cleaned.lower() in {"n/a", "-", "tbd"}:
        return None
    try:
        ts = pd.to_datetime(cleaned, errors="raise")
        return ts.strftime("%Y-%m-%d")
    except Exception:
        return None


def _extract_target_from_html(html: str) -> str | None:
    soup = BeautifulSoup(html, "html.parser")
    for tr in soup.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
        if len(cells) >= 2 and cells[0].lower().startswith("price target"):
            m = re.search(r"([0-9]+(?:\.[0-9]{1,2})?)", cells[1].replace(",", ""))
            if m:
                return f"{float(m.group(1)):.2f}"

    for pat in (
        r"(?:average|mean)?\s*price\s+target[^$0-9]{0,120}?\$?([0-9]+(?:\.[0-9]{1,2})?)",
        r'"priceTarget"\s*:\s*([0-9]+(?:\.[0-9]{1,2})?)',
    ):
        m = re.search(pat, html, flags=re.IGNORECASE | re.DOTALL)
        if m:
            val = float(m.group(1))
            if val > 0:
                return f"{val:.2f}"
    return None


def _extract_earnings_from_html(html: str) -> str | None:
    soup = BeautifulSoup(html, "html.parser")
    for tr in soup.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
        if len(cells) >= 2 and "earnings date" in cells[0].lower():
            parsed = _parse_date_str(cells[1])
            if parsed:
                return parsed

    for el in soup.find_all(["td", "th", "span", "div", "a"]):
        if el.get_text(" ", strip=True).lower() == "earnings date":
            nxt = el.find_next_sibling()
            if nxt:
                parsed = _parse_date_str(nxt.get_text(" ", strip=True))
                if parsed:
                    return parsed
            if el.parent:
                parts = [p.strip() for p in el.parent.stripped_strings]
                if len(parts) >= 2:
                    parsed = _parse_date_str(parts[1])
                    if parsed:
                        return parsed

    m = re.search(
        r"earnings\s+date[^A-Za-z0-9]{1,40}([A-Za-z]{3,9}\s+\d{1,2},\s+\d{4}|\d{4}-\d{2}-\d{2})",
        html,
        flags=re.IGNORECASE,
    )
    if m:
        return _parse_date_str(m.group(1))
    return None


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_stockanalysis_data(ticker: str) -> tuple[str, str]:
    """Fetch (price_target, earnings_date) from StockAnalysis."""
    slug = ticker.lower().replace("-", ".")
    price_target = "N/A"
    earnings_date = "N/A"

    # 1) Forecast page (primary source for Price Target)
    forecast_url = f"https://stockanalysis.com/stocks/{slug}/forecast/"
    try:
        resp = requests.get(forecast_url, headers=HTTP_HEADERS, timeout=10)
        if resp.ok and resp.text:
            pt = _extract_target_from_html(resp.text)
            if pt:
                price_target = pt
            ed = _extract_earnings_from_html(resp.text)
            if ed:
                earnings_date = ed
    except Exception:
        pass

    # 2) Overview page (primary source for Earnings Date, fallback for Price Target)
    if earnings_date == "N/A" or price_target == "N/A":
        overview_url = f"https://stockanalysis.com/stocks/{slug}/"
        try:
            resp = requests.get(overview_url, headers=HTTP_HEADERS, timeout=10)
            if resp.ok and resp.text:
                if earnings_date == "N/A":
                    ed = _extract_earnings_from_html(resp.text)
                    if ed:
                        earnings_date = ed
                if price_target == "N/A":
                    pt = _extract_target_from_html(resp.text)
                    if pt:
                        price_target = pt
        except Exception:
            pass

    return price_target, earnings_date


def _to_utc_timestamp(val) -> pd.Timestamp | None:
    try:
        ts = pd.Timestamp(val)
        if pd.isna(ts):
            return None
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")
    except Exception:
        return None


def _extract_yf_earnings_date(t: yf.Ticker | None, info: dict) -> str:
    if t is not None:
        now_utc = pd.Timestamp.utcnow()
        try:
            ed_df = t.get_earnings_dates(limit=12)
            if ed_df is not None and not ed_df.empty:
                valid_ts = [ts for ts in (_to_utc_timestamp(x) for x in ed_df.index) if ts is not None]
                if valid_ts:
                    future = sorted(ts for ts in valid_ts if ts >= now_utc)
                    return (future[0] if future else max(valid_ts)).strftime("%Y-%m-%d")
        except Exception:
            pass

        try:
            cal = t.calendar
            if isinstance(cal, dict) and cal.get("Earnings Date"):
                ed = cal["Earnings Date"]
                val = ed[0] if isinstance(ed, (list, tuple)) else ed
                ts = _to_utc_timestamp(val)
                if ts is not None:
                    return ts.strftime("%Y-%m-%d")
        except Exception:
            pass

    for key in ("earningsTimestamp", "earningsTimestampStart"):
        raw = info.get(key)
        if raw is not None and not pd.isna(raw):
            try:
                ts = pd.to_datetime(int(raw), unit="s", utc=True) if isinstance(raw, (int, float)) else _to_utc_timestamp(raw)
                if ts is not None:
                    return ts.strftime("%Y-%m-%d")
            except Exception:
                pass
    return "N/A"


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_fundamentals(ticker: str) -> dict[str, str]:
    revenue = None
    rev_growth = None
    net_income = None
    ni_growth = None
    beta_str = "N/A"
    yf_target = "N/A"

    try:
        t = yf.Ticker(ticker)
        info = t.info or {}
    except Exception:
        t = None
        info = {}

    revenue = info.get("totalRevenue")
    rev_growth = info.get("revenueGrowth")
    net_income = info.get("netIncomeToCommon")
    ni_growth = info.get("earningsGrowth")

    if (revenue is None or rev_growth is None or net_income is None or ni_growth is None) and t is not None:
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
        except Exception:
            pass

    for key in ("beta", "beta3Year", "beta5Year"):
        val = info.get(key)
        if val is not None and not pd.isna(val):
            try:
                beta_str = f"{float(val):.2f}"
                break
            except Exception:
                pass

    target_val = info.get("targetMeanPrice") or info.get("targetMedianPrice")
    if target_val is not None and not pd.isna(target_val):
        try:
            yf_target = f"{float(target_val):.2f}"
        except Exception:
            pass

    sa_target, sa_earnings = fetch_stockanalysis_data(ticker)
    price_target = sa_target if sa_target != "N/A" else yf_target
    earnings_date = sa_earnings if sa_earnings != "N/A" else _extract_yf_earnings_date(t, info)

    return {
        "Revenue": _format_metric_with_growth(revenue, rev_growth),
        "Net Income": _format_metric_with_growth(net_income, ni_growth),
        "Beta": beta_str,
        "Earnings Date": earnings_date,
        "Price Target": price_target,
    }


def fetch_history(ticker: str, interval: str, period: str, retries: int = 2) -> pd.DataFrame:
    for attempt in range(retries + 1):
        try:
            # auto_adjust=False keeps raw OHLC closer to chart prices for BB/Ichimoku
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
                time.sleep(0.35)
            fund = fundamentals_cache[ticker]

            if ichi:
                ichi_rows.append({"Ticker": ticker, **ichi, **fund})
            if bb:
                bb_rows.append({"Ticker": ticker, **bb, **fund})

        if i < len(targets) - 1:
            time.sleep(0.15)

    ichi_cols = [
        "Ticker", "Signal", "Candles", "Close", "Cloud_Top", "Cloud_Bot",
        "Revenue", "Net Income", "Beta", "Earnings Date", "Price Target",
    ]
    bb_cols = [
        "Ticker", "Signal", "Candles", "Close", "BB_Basis", "BB_Upper", "BB_Lower",
        "Revenue", "Net Income", "Beta", "Earnings Date", "Price Target",
    ]

    ichi_df = pd.DataFrame(ichi_rows, columns=ichi_cols)
    bb_df = pd.DataFrame(bb_rows, columns=bb_cols)
    stats = {
        "requested": len(targets),
        "loaded": loaded,
        "failed": failed,
        "skipped_short": skipped_short,
        "as_of": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
    }
    return ichi_df, bb_df, stats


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
        ichi_df, bb_df, stats = run_scan_cached(timeframe, int(max_tickers), tuple(tickers))

    st.caption(
        f"As of {stats['as_of']} | Requested: {stats['requested']} | "
        f"Loaded: {stats['loaded']} | Failed: {stats['failed']} | "
        f"Short history skipped: {stats['skipped_short']}"
    )

    st.subheader("Ichimoku Cloud Breakouts (Max 2 Candles)")
    st.dataframe(ichi_df, use_container_width=True, hide_index=True)

    st.subheader("Bollinger Bands 55 Re-Entry (Max 2 Candles)")
    st.dataframe(bb_df, use_container_width=True, hide_index=True)
