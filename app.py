from pathlib import Path
import streamlit as st

from screener import TIMEFRAMES, load_tickers, run_scan, write_two_table_csv

st.set_page_config(page_title="MAFX Screener", layout="wide")
st.title("MAFX Screener — Ichimoku & BB(55)")

tickers_path = Path("tickers.txt")
timeframe = st.selectbox("Timeframe", options=list(TIMEFRAMES.keys()), index=2)
max_tickers = st.number_input("Max tickers (0 = all)", min_value=0, max_value=500, value=15, step=5)
run_clicked = st.button("Run Scan", type="primary")


@st.cache_data(ttl=900, show_spinner="Fetching market data...")
def cached_scan(tf: str, limit: int, ticker_tuple: tuple[str, ...]):
    return run_scan(list(ticker_tuple), timeframe=tf, max_tickers=limit, pause_sec=0.15)


if run_clicked:
    try:
        tickers = load_tickers(tickers_path)
    except Exception as exc:
        st.error(f"Failed to read tickers.txt: {exc}")
        st.stop()

    if not tickers:
        st.warning("tickers.txt is empty.")
        st.stop()

    ichi_df, bb_df, stats = cached_scan(timeframe, int(max_tickers), tuple(tickers))
    out_path = Path(f"outputs/nas100_signals_{timeframe}.csv")
    write_two_table_csv(out_path, timeframe, ichi_df, bb_df)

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
        data=out_path.read_bytes(),
        file_name=out_path.name,
        mime="text/csv",
    )
