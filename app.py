import os
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# Configure Web Page Layout
st.set_page_config(
    page_title="US Stocks Screener",
    page_icon="📊",
    layout="wide",
)

# --- CONFIGURATION CONSTANTS ---
TICKER_FILE = "tickers.txt"
MA_PERIOD = 55
RSI_PERIOD = 14
MAC_21_PERIOD = 21
EMA_200_PERIOD = 200
MAX_CANDLES_AGO = 10  # Look back up to 10 candles for breakout signals

# Mapping display timeframes to yfinance interval & period parameters
TIMEFRAME_CONFIG = {
    "1 Day": {"interval": "1d", "period": "1y", "unit": "Days"},
    "4 Hours": {"interval": "1h", "period": "60d", "unit": "4H Bars (Est.)"},
    "1 Hour": {"interval": "1h", "period": "60d", "unit": "Hours"},
    "15 Mins": {"interval": "15m", "period": "30d", "unit": "15m Bars"},
}


def load_tickers(filepath=TICKER_FILE):
    if not os.path.exists(filepath):
        st.warning(f"⚠️ '{filepath}' not found. Using default tickers.")
        return ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

    with open(filepath, "r") as f:
        tickers = [
            line.strip().upper()
            for line in f
            if line.strip() and not line.startswith("#")
        ]

    return list(dict.fromkeys(tickers))


def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0)
    loss = (-delta).where(delta < 0, 0)

    avg_gain = gain.ewm(
        alpha=1 / period, min_periods=period, adjust=False
    ).mean()
    avg_loss = loss.ewm(
        alpha=1 / period, min_periods=period, adjust=False
    ).mean()

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def calculate_macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def find_latest_cross(fast_series, slow_series):
    """Finds the type of cross (Bull/Bear) and how many candles ago it occurred."""
    diff = fast_series - slow_series
    crosses = (np.sign(diff) != np.sign(diff.shift(1))) & (diff.shift(1).notna())

    cross_indices = np.where(crosses)[0]
    if len(cross_indices) == 0:
        return "None", None

    latest_cross_idx = cross_indices[-1]
    candles_ago = len(fast_series) - 1 - latest_cross_idx

    if diff.iloc[latest_cross_idx] > 0 and diff.iloc[latest_cross_idx - 1] <= 0:
        cross_type = "Bull Cross"
    elif diff.iloc[latest_cross_idx] < 0 and diff.iloc[latest_cross_idx - 1] >= 0:
        cross_type = "Bear Cross"
    else:
        cross_type = "None"

    return cross_type, candles_ago


def calculate_mac21_status_and_count(df):
    """
    Evaluates the latest candle's close against MAC21_High and MAC21_Low:
    - Inside MAC (MAC21_Low <= Close <= MAC21_High) -> count = 0
    - Above MAC21_High -> candles since most recent bullish breakout above MAC21_High
    - Below MAC21_Low -> candles since most recent bearish breakout below MAC21_Low
    """
    close = df["Close"]
    mac_h = df["MAC21_High"]
    mac_l = df["MAC21_Low"]

    last_idx = len(df) - 1
    last_close = close.iloc[last_idx]
    last_h = mac_h.iloc[last_idx]
    last_l = mac_l.iloc[last_idx]

    if pd.isna(last_close) or pd.isna(last_h) or pd.isna(last_l):
        return "None", None

    # Inside the MAC channel
    if last_l <= last_close <= last_h:
        return "Inside MAC", 0

    # Above MAC High (Bull)
    if last_close > last_h:
        bull_breakouts = (
            (close.shift(1) <= mac_h.shift(1))
            & (close > mac_h)
            & mac_h.shift(1).notna()
        )
        breakout_indices = np.where(bull_breakouts)[0]
        if len(breakout_indices) == 0:
            return "Bull Cross", None
        return "Bull Cross", int(last_idx - breakout_indices[-1])

    # Below MAC Low (Bear)
    bear_breakouts = (
        (close.shift(1) >= mac_l.shift(1))
        & (close < mac_l)
        & mac_l.shift(1).notna()
    )
    breakout_indices = np.where(bear_breakouts)[0]
    if len(breakout_indices) == 0:
        return "Bear Cross", None
    return "Bear Cross", int(last_idx - breakout_indices[-1])


def resample_4h(df):
    """Resample 1-hour data into 4-hour candles for accurate 4H MA calculation."""
    resampled = (
        df.resample("4h")
        .agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        })
        .dropna()
    )
    return resampled


@st.cache_data(ttl=900, show_spinner=False)
def run_screener(ticker_list, timeframe_label):
    if not ticker_list:
        return pd.DataFrame()

    tf_info = TIMEFRAME_CONFIG[timeframe_label]
    interval = tf_info["interval"]
    period = tf_info["period"]

    # 1. Download primary intraday / chosen timeframe data
    data = yf.download(
        ticker_list, period=period, interval=interval, group_by="ticker"
    )

    # 2. Download FIXED 1D daily data for Monday High/Low calculation
    data_daily = yf.download(
        ticker_list, period="3mo", interval="1d", group_by="ticker"
    )

    results = []

    for ticker in ticker_list:
        try:
            # Extract intraday dataframe
            if len(ticker_list) == 1:
                df = data.copy()
                df_d = data_daily.copy()
            else:
                if ticker not in data.columns.levels[0]:
                    continue
                df = data[ticker].dropna()
                df_d = (
                    data_daily[ticker].dropna()
                    if ticker in data_daily.columns.levels[0]
                    else pd.DataFrame()
                )

            # Resample main DF to 4H if selected
            if timeframe_label == "4 Hours":
                df = resample_4h(df)

            min_required = (
                max(MA_PERIOD, MAC_21_PERIOD, EMA_200_PERIOD, 26 + 9)
                + MAX_CANDLES_AGO
                + 2
            )
            if len(df) < min_required or df_d.empty:
                continue

            # Check screening day and calculate Monday High/Low
            last_date = df_d.index[-1]
            screening_day_of_week = last_date.dayofweek  # 0 = Monday

            if screening_day_of_week == 0:
                # Screening day is Monday -> Leave blank
                monday_high = np.nan
                monday_low = np.nan
            else:
                # Find the most recent Monday in daily data
                mondays = df_d[df_d.index.dayofweek == 0]
                if not mondays.empty:
                    latest_monday = mondays.iloc[-1]
                    monday_high = latest_monday["High"]
                    monday_low = latest_monday["Low"]
                else:
                    monday_high = np.nan
                    monday_low = np.nan

            # Indicator Calculations
            df["MA_High"] = df["High"].rolling(window=MA_PERIOD).mean()
            df["MA_Low"] = df["Low"].rolling(window=MA_PERIOD).mean()
            df["RSI"] = calculate_rsi(df["Close"], RSI_PERIOD)

            # MAC 21 (Moving Average Channel) & EMA 200 Calculations
            df["MAC21_High"] = df["High"].rolling(window=MAC_21_PERIOD).mean()
            df["MAC21_Low"] = df["Low"].rolling(window=MAC_21_PERIOD).mean()
            df["EMA200"] = (
                df["Close"].ewm(span=EMA_200_PERIOD, adjust=False).mean()
            )

            # MACD (12, 26, 9)
            df["MACD"], df["MACD_Signal"], df["MACD_Hist"] = calculate_macd(
                df["Close"]
            )

            # Detect MACD Crosses and MAC 21 Position / Breakout Candle Count
            macd_cross_status, macd_cross_ago = find_latest_cross(
                df["MACD"], df["MACD_Signal"]
            )
            mac21_status, mac21_cross_ago = calculate_mac21_status_and_count(df)

            last_rsi = (
                round(df["RSI"].iloc[-1], 2)
                if not pd.isna(df["RSI"].iloc[-1])
                else np.nan
            )

            # Signal evaluation for MA55 Channel Breakouts / Touches with EMA 200 filter
            for i in range(1, MAX_CANDLES_AGO + 2):
                curr = df.iloc[-i]
                prev = df.iloc[-i - 1]

                c_close, c_high, c_low = (
                    curr["Close"],
                    curr["High"],
                    curr["Low"],
                )
                c_ma_h, c_ma_l = curr["MA_High"], curr["MA_Low"]
                c_ema200 = curr["EMA200"]
                p_close, p_ma_h, p_ma_l = (
                    prev["Close"],
                    prev["MA_High"],
                    prev["MA_Low"],
                )

                if (
                    pd.isna(c_ma_h)
                    or pd.isna(c_ma_l)
                    or pd.isna(c_ema200)
                ):
                    continue

                bull_ema_ok = (c_close > c_ema200) and (c_ma_h > c_ema200)
                bear_ema_ok = (c_close < c_ema200) and (c_ma_l < c_ema200)

                status = None
                if p_close <= p_ma_h and c_close > c_ma_h and bull_ema_ok:
                    status = "Bull"
                elif p_close >= p_ma_l and c_close < c_ma_l and bear_ema_ok:
                    status = "Bear"
                elif (
                    bull_ema_ok
                    and (p_close > p_ma_h)
                    and (c_low <= c_ma_h <= c_high)
                    and (c_close > c_ma_h)
                ):
                    status = "Touch Bull"
                elif (
                    bear_ema_ok
                    and (p_close < p_ma_l)
                    and (c_low <= c_ma_l <= c_high)
                    and (c_close < c_ma_l)
                ):
                    status = "Touch Bear"

                if status:
                    # Dynamic rounding precision based on price magnitude
                    decimals = 4 if c_close < 1.0 else 2

                    c_mac21_h = curr["MAC21_High"]
                    c_mac21_l = curr["MAC21_Low"]

                    results.append({
                        "Ticker": ticker,
                        "Status": status,
                        "Candles Ago": i - 1,
                        "Last Price": round(c_close, decimals),
                        "MA High": round(c_ma_h, decimals),
                        "MA Low": round(c_ma_l, decimals),
                        "EMA 200": round(c_ema200, decimals),
                        "RSI (14)": last_rsi,
                        "MACD Signal": macd_cross_status,
                        "MACD Cross Ago": macd_cross_ago,
                        "MAC 21 High": round(c_mac21_h, decimals) if not pd.isna(c_mac21_h) else np.nan,
                        "MAC 21 Low": round(c_mac21_l, decimals) if not pd.isna(c_mac21_l) else np.nan,
                        "MAC 21 Cross": mac21_status,
                        "MAC 21 Cross Ago": mac21_cross_ago,
                        "Monday High": round(monday_high, decimals) if not pd.isna(monday_high) else np.nan,
                        "Monday Low": round(monday_low, decimals) if not pd.isna(monday_low) else np.nan,
                    })
                    break

        except Exception:
            continue

    return pd.DataFrame(results)


# --- STYLING FUNCTIONS ---
def style_status(val):
    if "Bull" in str(val):
        return "background-color: #1b382b; color: #4eff9e; font-weight: bold;"
    elif "Bear" in str(val):
        return "background-color: #3d1c1d; color: #ff6b6b; font-weight: bold;"
    return ""


def style_rsi(val, oversold, overbought):
    if pd.isna(val):
        return ""
    if val <= oversold:
        return "background-color: #1b382b; color: #4eff9e; font-weight: bold;"
    elif val >= overbought:
        return "background-color: #3d1c1d; color: #ff6b6b; font-weight: bold;"
    return ""


def style_monday_hl(df):
    """Highlights Monday High green on a bullish breakout, and Monday Low red on a bearish breakout."""
    styles = pd.DataFrame("", index=df.index, columns=df.columns)

    if "Last Price" in df.columns and "Monday High" in df.columns:
        m_high = pd.to_numeric(df["Monday High"], errors="coerce")
        last_price = pd.to_numeric(df["Last Price"], errors="coerce")
        bull_breakout = m_high.notna() & (last_price > m_high)
        styles.loc[bull_breakout, "Monday High"] = "background-color: #1b382b; color: #4eff9e; font-weight: bold;"

    if "Last Price" in df.columns and "Monday Low" in df.columns:
        m_low = pd.to_numeric(df["Monday Low"], errors="coerce")
        last_price = pd.to_numeric(df["Last Price"], errors="coerce")
        bear_breakout = m_low.notna() & (last_price < m_low)
        styles.loc[bear_breakout, "Monday Low"] = "background-color: #3d1c1d; color: #ff6b6b; font-weight: bold;"

    return styles


def apply_table_styles(df, oversold_val, overbought_val):
    return (
        df.style.map(style_status, subset=["Status", "MACD Signal", "MAC 21 Cross"])
        .map(
            style_rsi,
            subset=["RSI (14)"],
            oversold=oversold_val,
            overbought=overbought_val,
        )
        .apply(style_monday_hl, axis=None)
    )


# ==================== STREAMLIT UI ====================

st.title("📊 US shares Screener")
st.caption(
    "Dynamic automated market screening for EMA 200-filtered trading signals, MACD crossovers, MAC 21 breakouts, and Monday H/L Breakouts."
)

tickers = load_tickers(TICKER_FILE)

# Sidebar Parameter Controls
with st.sidebar:
    st.header("Screener Controls")

    selected_tf = st.selectbox(
        "⏱ Select Timeframe",
        options=list(TIMEFRAME_CONFIG.keys()),
        index=0,  # Default to 1 Day
    )

    st.write(f"📁 Loaded Tickers: **{len(tickers)}**")
    st.write(f"📈 MA Channel: **{MA_PERIOD} Period ({selected_tf})**")
    st.write(f"🧭 Trend Filter: **EMA {EMA_200_PERIOD} ({selected_tf})**")
    st.write(f"📊 MAC Trend: **{MAC_21_PERIOD} Period ({selected_tf})**")

    st.markdown("---")
    st.subheader("RSI Thresholds")

    rsi_oversold = st.slider(
        "Oversold Threshold (Green)",
        min_value=10,
        max_value=45,
        value=30,
        step=1,
    )

    rsi_overbought = st.slider(
        "Overbought Threshold (Red)",
        min_value=55,
        max_value=90,
        value=70,
        step=1,
    )

    st.markdown("---")
    if st.button("🔄 Force Manual Refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

with st.spinner(f"Screening {len(tickers)} symbols on {selected_tf} timeframe..."):
    df_results = run_screener(tickers, selected_tf)

time_unit = TIMEFRAME_CONFIG[selected_tf]["unit"]

if not df_results.empty:
    priority_map = {"Bull": 0, "Bear": 1, "Touch Bull": 2, "Touch Bear": 3}
    df_results["Priority"] = df_results["Status"].map(priority_map)
    df_results = df_results.sort_values(
        ["Priority", "Candles Ago"]
    ).drop(columns="Priority")

    oversold_count = len(df_results[df_results["RSI (14)"] <= rsi_oversold])
    overbought_count = len(df_results[df_results["RSI (14)"] >= rsi_overbought])

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Signals", len(df_results))
    col2.metric("Bull Breakouts", len(df_results[df_results["Status"] == "Bull"]))
    col3.metric("Bear Breakouts", len(df_results[df_results["Status"] == "Bear"]))
    col4.metric(f"Oversold (≤ {rsi_oversold})", oversold_count)
    col5.metric(f"Overbought (≥ {rsi_overbought})", overbought_count)

    st.markdown("---")

    # Split output into Active (<= 3 candles ago) vs Earlier (> 3 candles ago)
    df_recent = df_results[df_results["Candles Ago"] <= 3]
    df_older = df_results[df_results["Candles Ago"] > 3]

    # Dynamically determine formatting string per column based on price thresholds across the whole result set
    is_penny = (df_results["Last Price"] < 1.0).any() if "Last Price" in df_results.columns else False
    price_format = "$%.4f" if is_penny else "$%.2f"

    column_formatting = {
        "Ticker": st.column_config.TextColumn("Ticker"),
        "Status": st.column_config.TextColumn("Signal Type"),
        "Candles Ago": st.column_config.NumberColumn(f"Candles Ago ({time_unit})"),
        "Last Price": st.column_config.NumberColumn("Last Price", format=price_format),
        "MA High": st.column_config.NumberColumn("MA High", format=price_format),
        "MA Low": st.column_config.NumberColumn("MA Low", format=price_format),
        "EMA 200": st.column_config.NumberColumn("EMA 200", format=price_format),
        "RSI (14)": st.column_config.NumberColumn("RSI (14)", format="%.2f"),
        "MACD Signal": st.column_config.TextColumn("MACD Cross"),
        "MACD Cross Ago": st.column_config.NumberColumn(f"MACD Ago ({time_unit})"),
        "MAC 21 High": st.column_config.NumberColumn("MAC 21 High", format=price_format),
        "MAC 21 Low": st.column_config.NumberColumn("MAC 21 Low", format=price_format),
        "MAC 21 Cross": st.column_config.TextColumn("MAC 21 Cross"),
        "MAC 21 Cross Ago": st.column_config.NumberColumn(f"MAC 21 Ago ({time_unit})"),
        "Monday High": st.column_config.NumberColumn("Monday High", format=price_format),
        "Monday Low": st.column_config.NumberColumn("Monday Low", format=price_format),
    }

    st.subheader(f"🔥 Active Signals (Last 3 {time_unit})")
    if not df_recent.empty:
        styled_recent = apply_table_styles(df_recent, rsi_oversold, rsi_overbought)
        st.dataframe(styled_recent, use_container_width=True, hide_index=True, column_config=column_formatting)
    else:
        st.info(f"No active signals detected in the last 3 {time_unit.lower()}.")

    st.markdown("---")

    st.subheader(f"📋 Earlier Signals (> 3 {time_unit})")
    if not df_older.empty:
        styled_older = apply_table_styles(df_older, rsi_oversold, rsi_overbought)
        st.dataframe(styled_older, use_container_width=True, hide_index=True, column_config=column_formatting)
    else:
        st.caption("No older signals present in current dataset.")
else:
    st.info(f"No signals detected across {len(tickers)} symbols on the {selected_tf} timeframe.")
