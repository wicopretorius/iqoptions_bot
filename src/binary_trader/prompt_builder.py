"""Build structured prompts for binary options LLM signal generation.

Uses Reasoner-optimized indicators: RSI(7), MACD(5,13,5), Stoch(5,3,3),
BB(20,2), ATR(14), CCI(20), MFI(14), ADX(14) with DI+/DI-.
"""

import pandas as pd
import pandas_ta as ta  # noqa: F401

# Optimized parameters from DeepSeek Reasoner analysis
RSI_LEN = 7
MACD_FAST = 5
MACD_SLOW = 13
MACD_SIG = 5
BB_LEN = 20
BB_STD = 2.0
ATR_LEN = 14
STOCH_K = 5
STOCH_D = 3
CCI_LEN = 20
MFI_LEN = 14
ADX_LEN = 14


def _infer_price_format(df: pd.DataFrame) -> int:
    close = df["close"].iloc[-1]
    s = f"{close:.10f}".rstrip("0")
    if "." in s:
        decimals = len(s.split(".")[1])
    else:
        decimals = 0
    if decimals > 6:
        return 8
    if decimals > 4:
        return 5
    if decimals > 2:
        return 3
    return 2


def _bb_position_note(price: float, upper: float, lower: float) -> str:
    if price >= upper:
        return "above upper band (overbought)"
    if price <= lower:
        return "below lower band (oversold)"
    mid_range = (upper + lower) / 2
    if price > mid_range:
        return "between middle and upper band"
    return "between lower and middle band"


def build_trading_prompt(
    df: pd.DataFrame,
    asset: str,
    interval_min: int = 1,
    last_n_closes: int = 10,
) -> str:
    # pylint: disable=too-many-locals
    """Build a structured prompt for a binary options LLM signal.

    Uses Reasoner-optimized indicators for 1-minute expiry trading.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV data with columns: open, high, low, close, volume.
    asset : str
        Asset name or symbol (e.g. "EURUSD-OTC", "AAPL").
    interval_min : int, optional
        Candle interval in minutes, by default 1.
    last_n_closes : int, optional
        How many recent closing prices to include, by default 10.

    Returns
    -------
    str
        Formatted prompt string ready to send to the LLM.

    Raises
    ------
    ValueError
        If the DataFrame is empty or missing required columns.
    """
    required = {"open", "high", "low", "close", "volume"}
    if df.empty:
        raise ValueError("DataFrame is empty — cannot build prompt")
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")

    work = df.copy()

    work.ta.rsi(length=RSI_LEN, append=True)
    work.ta.macd(fast=MACD_FAST, slow=MACD_SLOW, signal=MACD_SIG, append=True)
    work.ta.bbands(length=BB_LEN, std=BB_STD, append=True)
    work.ta.atr(length=ATR_LEN, append=True)
    work.ta.stoch(k=STOCH_K, d=STOCH_D, smooth_k=3, append=True)
    work.ta.cci(length=CCI_LEN, append=True)
    work.ta.mfi(length=MFI_LEN, append=True)
    work.ta.adx(length=ADX_LEN, append=True)

    rsi_col = [c for c in work.columns if c.startswith("RSI")]
    macd_line_col = [c for c in work.columns if f"MACD_{MACD_FAST}_{MACD_SLOW}_{MACD_SIG}" in c]
    macd_sig_col = [c for c in work.columns if f"MACDs_{MACD_FAST}_{MACD_SLOW}_{MACD_SIG}" in c]
    macd_hist_col = [c for c in work.columns if f"MACDh_{MACD_FAST}_{MACD_SLOW}_{MACD_SIG}" in c]
    bb_upper_col = [c for c in work.columns if c.startswith("BBU_")]
    bb_mid_col = [c for c in work.columns if c.startswith("BBM_")]
    bb_lower_col = [c for c in work.columns if c.startswith("BBL_")]
    atr_col = [c for c in work.columns if c.startswith("ATR")]
    stoch_k_col = [c for c in work.columns if c.startswith("STOCHk_")]
    stoch_d_col = [c for c in work.columns if c.startswith("STOCHd_")]
    cci_col = [c for c in work.columns if c.startswith("CCI_")]
    mfi_col = [c for c in work.columns if c.startswith("MFI_")]
    adx_col = [c for c in work.columns if c.startswith("ADX_")]
    dip_col = [c for c in work.columns if c.startswith("DMP_")]
    dim_col = [c for c in work.columns if c.startswith("DMN_")]

    last = work.iloc[-1]
    decimals = _infer_price_format(work)

    price_now = f"{last['close']:.{decimals}f}"
    closes = [f"{v:.{decimals}f}" for v in work["close"].tail(last_n_closes)]
    closes_str = ", ".join(closes)

    rsi_val = f"{last[rsi_col[0]]:.1f}" if rsi_col else "N/A"
    macd_line = f"{last[macd_line_col[0]]:.{decimals}f}" if macd_line_col else "N/A"
    macd_sig = f"{last[macd_sig_col[0]]:.{decimals}f}" if macd_sig_col else "N/A"
    macd_hist = f"{last[macd_hist_col[0]]:.{decimals}f}" if macd_hist_col else "N/A"

    bb_upper = f"{last[bb_upper_col[0]]:.{decimals}f}" if bb_upper_col else "N/A"
    bb_mid = f"{last[bb_mid_col[0]]:.{decimals}f}" if bb_mid_col else "N/A"
    bb_lower = f"{last[bb_lower_col[0]]:.{decimals}f}" if bb_lower_col else "N/A"

    bb_pos = ""
    if bb_upper_col and bb_lower_col:
        bb_pos = _bb_position_note(
            last["close"],
            last[bb_upper_col[0]],
            last[bb_lower_col[0]],
        )

    atr_val = f"{last[atr_col[0]]:.{decimals}f}" if atr_col else "N/A"
    stoch_k = f"{last[stoch_k_col[0]]:.1f}" if stoch_k_col else "N/A"
    stoch_d = f"{last[stoch_d_col[0]]:.1f}" if stoch_d_col else "N/A"
    cci_val = f"{last[cci_col[0]]:.1f}" if cci_col else "N/A"
    mfi_val = f"{last[mfi_col[0]]:.1f}" if mfi_col else "N/A"
    adx_val = f"{last[adx_col[0]]:.1f}" if adx_col else "N/A"
    dip_val = f"{last[dip_col[0]]:.1f}" if dip_col else "N/A"
    dim_val = f"{last[dim_col[0]]:.1f}" if dim_col else "N/A"

    vol_avg = work["volume"].tail(14).mean()
    vol_ratio = last["volume"] / vol_avg if vol_avg > 0 else 0
    vol_str = f"{vol_ratio:.2f}x"

    interval_min = max(interval_min, 1)

    prompt = (
        f"You are a disciplined binary options strategist for a {interval_min}-minute expiry.\n"
        f"Output exactly one word: CALL, PUT, or PASS.\n"
        f"\n"
        f"Asset: {asset}\n"
        f"Current price: {price_now}\n"
        f"\n"
        f"Last {last_n_closes} closing prices ({interval_min}m candles):\n"
        f"{closes_str}\n"
        f"\n"
        f"Optimized Indicators ({interval_min}m — tuned by Reasoner):\n"
        f"- RSI({RSI_LEN}): {rsi_val}\n"
        f"- Stoch K({STOCH_K})/D({STOCH_D}): {stoch_k}/{stoch_d}\n"
        f"- MACD({MACD_FAST},{MACD_SLOW},{MACD_SIG}): Line {macd_line}, Signal {macd_sig}, "
        f"Histogram {macd_hist}\n"
        f"- Bollinger Bands({BB_LEN},{BB_STD}): Upper {bb_upper}, Middle {bb_mid}, "
        f"Lower {bb_lower} (price is {bb_pos})\n"
        f"- ATR({ATR_LEN}): {atr_val}\n"
        f"- CCI({CCI_LEN}): {cci_val}\n"
        f"- MFI({MFI_LEN}): {mfi_val}\n"
        f"- ADX({ADX_LEN}): {adx_val}  DI+={dip_val}  DI-={dim_val}\n"
        f"- Volume vs 14-period avg: {vol_str}\n"
        f"\n"
        f"TRADING GUIDELINES (not strict, use your judgment):\n"
        f"- Prefer CALL when indicators show oversold: RSI < 42, Stoch < 35,\n"
        f"  DMN > DMP (bearish trend reversing), ADX > 18.\n"
        f"- Prefer PUT when indicators show overbought: RSI > 58, Stoch > 65,\n"
        f"  DMP > DMN (bullish trend reversing), ADX > 18.\n"
        f"- PASS if: no clear overbought/oversold, or indicators conflict.\n"
        f"- BB lower band support favors CALL; BB upper resistance favors PUT.\n"
        f"- CCI/MFI confirmation increases confidence but is not required.\n"
        f"\n"
        f"Signal (CALL/PUT/PASS):"
    )

    return prompt
