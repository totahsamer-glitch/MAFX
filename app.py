import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
import yfinance as yf

DEFAULT_INPUT_TICKERS = Path("tickers.txt")
TICKER_COLUMN = "Ticker"  # Only used if an .xlsx/.xls file is passed via --input

BB_LENGTH = 55
BB_MULT = 2.0

ICHI_CONV = 9
ICHI_BASE = 26
ICHI_SPAN_B = 52
ICHI_DISPLACEMENT = 26

BATCH_SIZE = 20
BATCH_PAUSE_SEC = 1.5
DOWNLOAD_TIMEOUT_SEC = 30

# Maps user choice -> (yfinance interval, safe lookback period)
TIMEFRAME_CONFIG = {
    "15m": ("15m", "1mo"),   # Intraday <= 60 days max in yfinance
    "1h":  ("1h",  "3mo"),   # 1h supports up to 730 days
    "1d":  ("1d",  "1y"),    # ~252 bars
    "1w":  ("1wk", "5y"),    # ~260 weekly bars
}


def choose_timeframe_interactive() -> str:
    menu = list(TIMEFRAME_CONFIG.keys())
    print("\nSelect timeframe to scan:", flush=True)
    for i, tf in enumerate(menu, start=1):
        print(f"  {i}. {tf}", flush=True)

    while True:
        choice = input("Enter choice (15m / 1h / 1d / 1w or 1-4): ").strip().lower()
        if choice in TIMEFRAME_CONFIG:
            return choice
        if choice.isdigit() and 1 <= int(choice) <= len(menu):
            return menu[int(choice) - 1]
        print("Invalid selection. Please enter 15m, 1h, 1d, 1w, or a number 1-4.", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nasdaq-100 Ichimoku & BB(55) Screener")
    parser.add_argument(
        "-t", "--timeframe",
        choices=list(TIMEFRAME_CONFIG.keys()),
        help="Timeframe to scan (15m, 1h, 1d, 1w). Prompts interactively if omitted.",
    )
    parser.add_argument(
        "-i", "--input",
        type=Path,
        default=DEFAULT_INPUT_TICKERS,
        help="Path to tickers file (.txt, .csv, .xlsx) (default: tickers.txt)",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        help="Optional output CSV path (default: nas100_signals_<timeframe>.csv)",
    )
    return parser.parse_args()


def load_tickers(tickers_path: Path, col_name: str = TICKER_COLUMN) -> list[str]:
    print(f"Reading tickers file: {tickers_path}", flush=True)
    if not tickers_path.exists():
        return []

    if tickers_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(tickers_path, engine="openpyxl")
        if df.empty:
            return []
        col = col_name if col_name in df.columns else df.columns[0]
        raw_items = df[col].dropna().astype(str).tolist()
    else:
        lines = tickers_path.read_text(encoding="utf-8").splitlines()
        raw_items = []
        for line in lines:
            cleaned = line.split("#", 1)[0].strip()
            if cleaned:
                raw_items.extend(part.strip() for part in cleaned.split(","))

    tickers = [
        item.upper().replace(".", "-")
        for item in raw_items
        if item and item.strip().upper() not in {"NAN", "TICKER"}
    ]
    return list(dict.fromkeys(tickers))


def donchian_mid(high: pd.Series, low: pd.Series, length: int) -> pd.Series:
    return (
        high.rolling(length, min_periods=length).max()
        + low.rolling(length, min_periods=length).min()
    ) / 2.0


def trailing_true_count(mask: pd.Series) -> int:
    vals = mask.fillna(False).to_numpy(dtype=bool)
    count = 0
    for flag in reversed(vals):
        if flag:
            count += 1
        else:
            break
    return count


def screen_ichimoku(df: pd.DataFrame) -> dict | None:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    conv = donchian_mid(high, low, ICHI_CONV)
    base = donchian_mid(high, low, ICHI_BASE)
    span_a_raw = (conv + base) / 2.0
    span_b_raw = donchian_mid(high, low, ICHI_SPAN_B)

    shift = ICHI_DISPLACEMENT - 1
    span_a = span_a_raw.shift(shift)
    span_b = span_b_raw.shift(shift)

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


def candles_since_cross_into_band(
    close: pd.Series,
    upper: pd.Series,
    lower: pd.Series,
    direction: str,
    max_candles: int = 2,
) -> int | None:
    n = len(close)
    if n < 3:
        return None

    in_band = (close >= lower) & (close <= upper)
    cross_event = (
        in_band & (close.shift(1) > upper.shift(1))
        if direction == "from_above"
        else in_band & (close.shift(1) < lower.shift(1))
    )

    for offset in range(max_candles):
        idx = n - 1 - offset
        if idx < 0:
            break
        if bool(cross_event.iloc[idx]) and bool(in_band.iloc[idx:].all()):
            return offset + 1
    return None


def screen_bollinger(df: pd.DataFrame) -> dict | None:
    close = df["Close"]
    basis = close.rolling(BB_LENGTH, min_periods=BB_LENGTH).mean()
    dev = BB_MULT * close.rolling(BB_LENGTH, min_periods=BB_LENGTH).std(ddof=0)
    upper = basis + dev
    lower = basis - dev

    if pd.isna(upper.iloc[-1]) or pd.isna(lower.iloc[-1]):
        return None

    from_above = candles_since_cross_into_band(close, upper, lower, "from_above", max_candles=2)
    if from_above is not None:
        return {
            "Signal": "Crossed In From Above BB",
            "Candles": from_above,
            "Close": round(float(close.iloc[-1]), 2),
            "BB_Upper": round(float(upper.iloc[-1]), 2),
            "BB_Lower": round(float(lower.iloc[-1]), 2),
        }

    from_below = candles_since_cross_into_band(close, upper, lower, "from_below", max_candles=2)
    if from_below is not None:
        return {
            "Signal": "Crossed In From Below BB",
            "Candles": from_below,
            "Close": round(float(close.iloc[-1]), 2),
            "BB_Upper": round(float(upper.iloc[-1]), 2),
            "BB_Lower": round(float(lower.iloc[-1]), 2),
        }

    return None


def extract_ticker_df(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        if ticker in raw.columns.get_level_values(0):
            sub = raw[ticker].copy()
        elif ticker in raw.columns.get_level_values(-1):
            sub = raw.xs(ticker, axis=1, level=-1).copy()
        else:
            return pd.DataFrame()
    else:
        sub = raw.copy()
    required = {"Close", "High", "Low"}
    if not required.issubset(sub.columns):
        return pd.DataFrame()
    return sub.dropna(subset=["Close", "High", "Low"])


def download_in_batches(tickers: list[str], interval: str, period: str) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    total = len(tickers)
    total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE

    for start in range(0, total, BATCH_SIZE):
        batch = tickers[start : start + BATCH_SIZE]
        batch_num = start // BATCH_SIZE + 1
        print(f"[batch {batch_num}/{total_batches}] Fetching {len(batch)} tickers...", flush=True)

        try:
            raw = yf.download(
                tickers=batch,
                period=period,
                interval=interval,
                auto_adjust=True,
                group_by="ticker",
                threads=False,
                progress=False,
                timeout=DOWNLOAD_TIMEOUT_SEC,
            )
        except Exception as exc:
            print(f"[batch {batch_num}] Download error: {exc}", flush=True)
            continue

        loaded = 0
        for ticker in batch:
            df = extract_ticker_df(raw, ticker)
            if not df.empty:
                frames[ticker] = df
                loaded += 1

        print(f"[batch {batch_num}/{total_batches}] Got data for {loaded}/{len(batch)} tickers.", flush=True)
        if start + BATCH_SIZE < total:
            time.sleep(BATCH_PAUSE_SEC)

    return frames


def write_two_table_csv(path: Path, tf_label: str, ichi_rows: list[dict], bb_rows: list[dict]) -> None:
    print(f"Writing CSV: {path}", flush=True)
    ichi_cols = ["Ticker", "Signal", "Candles", "Close", "Cloud_Top", "Cloud_Bot"]
    bb_cols = ["Ticker", "Signal", "Candles", "Close", "BB_Upper", "BB_Lower"]

    ichi_df = pd.DataFrame(ichi_rows, columns=ichi_cols)
    bb_df = pd.DataFrame(bb_rows, columns=bb_cols)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        f.write(f"ICHIMOKU BREAKOUTS - {tf_label.upper()} (MAX 2 CANDLES)\n")
        ichi_df.to_csv(f, index=False)
        f.write(f"\nBOLLINGER BANDS 55 RE-ENTRY - {tf_label.upper()} (MAX 2 CANDLES)\n")
        bb_df.to_csv(f, index=False)


def main() -> None:
    args = parse_args()
    tf_label = args.timeframe or choose_timeframe_interactive()
    interval, period = TIMEFRAME_CONFIG[tf_label]
    output_csv = args.output or Path(f"nas100_signals_{tf_label}.csv")

    tickers = load_tickers(args.input, TICKER_COLUMN)
    if not tickers:
        raise ValueError(f"No tickers found in {args.input}")

    print(f"Downloading {len(tickers)} tickers ({tf_label} -> interval={interval}, period={period})...", flush=True)
    frames = download_in_batches(tickers, interval, period)
    if not frames:
        raise RuntimeError("No market data returned from yfinance (likely rate-limited or blocked on runner IP).")

    ichi_signals: list[dict] = []
    bb_signals: list[dict] = []
    min_bars = max(BB_LENGTH + 5, ICHI_SPAN_B + ICHI_DISPLACEMENT + 5)

    print(f"Screening {len(frames)} loaded tickers...", flush=True)
    for ticker, df in frames.items():
        if len(df) < min_bars:
            continue

        ichi_res = screen_ichimoku(df)
        if ichi_res:
            ichi_signals.append({"Ticker": ticker, **ichi_res})

        bb_res = screen_bollinger(df)
        if bb_res:
            bb_signals.append({"Ticker": ticker, **bb_res})

    write_two_table_csv(output_csv, tf_label, ichi_signals, bb_signals)
    print(f"Done! Saved {len(ichi_signals)} Ichimoku and {len(bb_signals)} BB signals to {output_csv}", flush=True)


if __name__ == "__main__":
    main()
