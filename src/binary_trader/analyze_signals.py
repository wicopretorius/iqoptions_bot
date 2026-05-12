"""Send trade data to DeepSeek Reasoner for indicator tuning suggestions."""

import json
import sys
from pathlib import Path

import pandas as pd
from openai import AsyncOpenAI

from binary_trader.config import config

CSV = Path("eval_trades.csv")

PROMPT = """You are a quantitative trading analyst specializing in binary options and technical indicator optimization.

Below is a summary of 160 binary option assets evaluated with a 1-minute expiry. Each asset had one evaluation cycle using the following indicators:
- RSI(14), MACD(12,26,9), Bollinger Bands(20,2), ATR(14), Stochastic(14,3,3), EMA(9), EMA(21), ADX(14)

The model (DeepSeek Chat) generated a signal (CALL/PUT/PASS) based on these indicators.

DATA SUMMARY:
{summary}

YOUR TASK:
1. Analyze the signal distribution and bias patterns
2. Identify which indicators seem to correlate with the PUT-heavy bias
3. Suggest specific changes to indicators (e.g., "change RSI from 14 to 9, add CCI, remove EMA_21")
4. Suggest changes to the prompt to reduce bias
5. Recommend additional indicators that would help (with reasoning)
6. Suggest any parameter tuning (e.g., "MACD(5,13,7) may catch faster signals for 1-min expiry")

Reply in a clear, actionable format. At the end, provide a JSON block with recommended indicator config:
```json
{{"rsi": <int>, "macd_fast": <int>, "macd_slow": <int>, "macd_signal": <int>, 
  "bb_length": <int>, "bb_std": <float>, "atr": <int>, "stoch_k": <int>,
  "add_indicators": ["<name>", ...], "remove_indicators": ["<name>", ...],
  "prompt_changes": "<suggestion>",
  "reasoning": "<summary>"}}
```
"""


def build_summary(df: pd.DataFrame) -> str:
    lines = []
    trades = df[df["traded"] == True]
    passes = df[df["traded"] == False]

    lines.append(f"Total evaluations: {len(df)}")
    lines.append(f"Trades placed: {len(trades)} ({len(trades)/len(df)*100:.1f}%)")
    lines.append(f"Passes: {len(passes)} ({len(passes)/len(df)*100:.1f}%)")
    lines.append(
        f"Signal distribution: "
        f"CALL={len(df[df['ds_signal']=='CALL'])}, "
        f"PUT={len(df[df['ds_signal']=='PUT'])}, "
        f"PASS={len(df[df['ds_signal']=='PASS'])}"
    )

    lines.append("\n--- Indicator stats for TRADED signals ---")
    for col in ["rsi", "stoch_k", "stoch_d", "adx", "macd_line", "macd_signal",
                "macd_histogram", "bb_upper", "bb_middle", "bb_lower", "atr",
                "ema9", "ema21", "volume_ratio"]:
        if col in trades.columns:
            vals = pd.to_numeric(trades[col], errors="coerce").dropna()
            if len(vals) > 0:
                lines.append(
                    f"  {col:<20s} mean={vals.mean():.4f}  std={vals.std():.4f}  "
                    f"min={vals.min():.4f}  max={vals.max():.4f}"
                )

    lines.append("\n--- Indicator stats for CALL vs PUT signals ---")
    calls = trades[trades["ds_signal"] == "CALL"]
    puts = trades[trades["ds_signal"] == "PUT"]
    lines.append(f"  CALL count: {len(calls)}, PUT count: {len(puts)}")
    for col in ["rsi", "stoch_k", "stoch_d", "adx"]:
        if col in trades.columns:
            c_vals = pd.to_numeric(calls[col], errors="coerce").dropna()
            p_vals = pd.to_numeric(puts[col], errors="coerce").dropna()
            c_mean = c_vals.mean() if len(c_vals) > 0 else 0
            p_mean = p_vals.mean() if len(p_vals) > 0 else 0
            lines.append(f"  {col:<20s} CALL mean={c_mean:.2f}  PUT mean={p_mean:.2f}")

    lines.append("\n--- Current indicator config ---")
    lines.append(json.dumps({
        "rsi": 14, "macd_fast": 12, "macd_slow": 26, "macd_signal": 9,
        "bb_length": 20, "bb_std": 2, "atr": 14, "stoch_k": 14,
        "ema9": 9, "ema21": 21, "adx": 14,
    }, indent=2))

    lines.append("\n--- Sample traded assets ---")
    for _, row in trades.head(10).iterrows():
        rsi = row.get('rsi', '?')
        stoch = row.get('stoch_k', '?')
        adx = row.get('adx', '?')
        macd = row.get('macd_line', '?')
        price = row.get('price', '?')
        lines.append(
            f"  {row['asset']:<25s} {row['ds_signal']:<4s} "
            f"RSI={str(rsi):>6s} STOCH_K={str(stoch):>6s} "
            f"ADX={str(adx):>6s} MACD={str(macd)[:8]:>8s} "
            f"price={str(price):>12s}"
        )

    return "\n".join(lines)


async def main():
    if not CSV.exists():
        print(f"ERROR: {CSV} not found. Run eval_bot first.")
        sys.exit(1)

    df = pd.read_csv(CSV)
    print(f"Loaded {len(df)} rows from {CSV}")
    print(f"Building summary...\n")

    summary = build_summary(df)
    prompt = PROMPT.replace("{summary}", summary)

    print("=" * 60)
    print("Sending to DeepSeek Reasoner...")
    print("=" * 60)

    client = AsyncOpenAI(
        api_key=config.deepseek.api_key,
        base_url="https://api.deepseek.com",
    )

    try:
        response = await client.chat.completions.create(
            model="deepseek-reasoner",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=4096,
        )
        msg = response.choices[0].message
        reasoning = getattr(msg, "reasoning_content", "") or ""
        content = msg.content or ""

        if reasoning:
            print("\n--- REASONING ---\n")
            print(reasoning[:3000])

        text = content or reasoning or ""
        if text:
            print("\n--- RESPONSE ---\n")
            print(text[:3000])

        # Try to extract JSON config
        import re
        match = re.search(r"```json\s*(.*?)\s*```", content, re.DOTALL)
        if not match:
            match = re.search(r"\{.*\"rsi\".*\}", content, re.DOTALL)
        if match:
            try:
                config_json = json.loads(match.group(1))
                print("\n--- EXTRACTED CONFIG ---")
                print(json.dumps(config_json, indent=2))
            except (json.JSONDecodeError, IndexError):
                pass

    except Exception as e:
        print(f"ERROR: {e}")

    await client.close()


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
