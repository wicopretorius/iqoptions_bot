import pandas as pd

SYSTEM_PROMPT = (
    "You are a binary options trading analyst. "
    "Analyze market data and technical indicators, then predict the direction "
    "of the NEXT candle.\n"
    "\n"
    "Rules:\n"
    "- CALL = the price is likely to RISE in the next candle\n"
    "- PUT = the price is likely to FALL in the next candle\n"
    "- PASS = signals are mixed or uncertain \u2014 skip this trade\n"
    "\n"
    "Base your decision on: trend strength, overbought/oversold conditions, "
    "support/resistance levels, and indicator crossovers.\n"
    "\n"
    "Respond in valid JSON only, with no additional text."
)


def _build_recent_table(df: pd.DataFrame, rows: int = 7) -> str:
    subset = df.tail(rows).copy()
    subset.index = subset.index.strftime("%H:%M")
    cols = ["open", "high", "low", "close", "volume"]
    for c in df.columns:
        if c not in cols:
            cols.append(c)
    present = [c for c in cols if c in subset.columns]
    return subset[present].to_string()


def _latest_summary(df: pd.DataFrame) -> str:
    last = df.iloc[-1]
    parts = [f"Close: {last.get('close', 'N/A'):.5f}"]

    for col in df.columns:
        if col.startswith("RSI"):
            parts.append(f"RSI: {last[col]:.1f}")
        elif col.startswith("EMA_"):
            parts.append(f"{col}: {last[col]:.5f}")
        elif col.startswith("MACD_"):
            parts.append(f"{col}: {last[col]:.5f}")
        elif col.startswith("BBU_"):
            parts.append(f"BB Upper: {last[col]:.5f}")
        elif col.startswith("BBL_"):
            parts.append(f"BB Lower: {last[col]:.5f}")
        elif col.startswith("STOCHk_"):
            parts.append(f"Stoch K: {last[col]:.1f}")
        elif col.startswith("STOCHd_"):
            parts.append(f"Stoch D: {last[col]:.1f}")

    return " | ".join(parts)


def build_user_prompt(df: pd.DataFrame, asset: str) -> str:
    latest = df.iloc[-1]
    return f"""Asset: {asset}
Current Price: {latest.get('close', 'N/A'):.5f}
Indicator Summary:
{_latest_summary(df)}

Recent Candles (last 7):
{_build_recent_table(df)}

Signal (CALL/PUT/PASS):"""
