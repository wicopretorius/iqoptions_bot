#!/usr/bin/env python3
"""Test dual-model consensus: execute only when DeepSeek AND Gemma 4 agree."""
import asyncio
import csv
import json
import logging
import time
from datetime import datetime, timezone

import google.generativeai as genai_g
import pandas as pd
import pandas_ta as ta
from openai import AsyncOpenAI

from binary_trader.config import config
from binary_trader.iq_trader import IQTrader

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

TRADES_PER_ASSET = 1
TEST_ASSETS = 20

MODEL = "models/gemma-4-31b-it"


async def get_deepseek_signal(ds, prompt: str) -> str:
    try:
        r = await ds.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=64,
        )
        txt = (r.choices[0].message.content or "").strip().upper()
        for w in ("CALL", "PUT", "PASS"):
            if w in txt:
                return w
        return "PASS"
    except Exception as e:
        log.warning("DeepSeek error: %s", e)
        return "PASS"


async def get_gemma_signal(gemini, prompt: str) -> str:
    try:
        r = await gemini.generate_content_async(prompt)
        txt = (r.text or "").strip().upper()
        for w in ("CALL", "PUT", "PASS"):
            if w in txt:
                return w
        return "PASS"
    except Exception as e:
        log.warning("Gemma error: %s", e)
        return "PASS"


async def main():
    iq = IQTrader()
    ds = AsyncOpenAI(api_key=config.deepseek.api_key, base_url="https://api.deepseek.com")
    genai_g.configure(api_key=config.deepseek.google_api_key)
    gemini = genai_g.GenerativeModel(MODEL)

    if not await iq.connect(config.iqoption.email, config.iqoption.password):
        log.error("Connection failed")
        return
    await iq.switch_to_practice()
    iq.allow_trading = True

    bal = await iq.get_balance()
    log.info("Balance: $%.2f", bal)

    live = await iq.get_available_assets()
    ootc = [a for a in live if a.endswith("-OTC")] if live else config.assets.fallback_pairs
    test_assets = ootc[:TEST_ASSETS]
    log.info("Testing %d assets: %s", len(test_assets), test_assets)

    results = []
    consensus_trades = 0
    consensus_wins = 0

    for asset in test_assets:
        log.info("\n━━━ Testing %s ━━━", asset)
        for attempt in range(20):  # Try up to 20 times to get a consensus signal
            df = await iq.fetch_candles(asset, 1, 50)
            if df is None or len(df) < 20:
                await asyncio.sleep(0.5)
                continue

            df.ta.rsi(length=14, append=True)
            df.ta.macd(fast=12, slow=26, signal=9, append=True)
            df.ta.bbands(length=20, std=2, append=True)
            df.ta.atr(length=14, append=True)

            last = df.iloc[-1]
            closes = [f"{v:.5f}" for v in df["close"].tail(10)]
            rsi_c = [c for c in df.columns if c.startswith("RSI")]
            rsi = f"{last[rsi_c[0]]:.1f}" if rsi_c else "N/A"

            prompt = (
                f"You are a disciplined binary options strategist for a 1-minute expiry.\n"
                f"Given the data, output exactly one word: CALL, PUT, or PASS.\n\n"
                f"Asset: {asset}\n"
                f"Current price: {last.get('close', 0):.5f}\n"
                f"Last 10 closes: {', '.join(closes)}\n"
                f"RSI(14): {rsi}\n\n"
                f"Signal (CALL/PUT/PASS):"
            )

            ds_sig = await get_deepseek_signal(ds, prompt)
            gemma_sig = await get_gemma_signal(gemini, prompt)

            log.info("  Attempt %d: DeepSeek=%s, Gemma=%s", attempt + 1, ds_sig, gemma_sig)

            if ds_sig == gemma_sig and ds_sig in ("CALL", "PUT"):
                log.info("  ✓ CONSENSUS on %s — TRADING", ds_sig)
                oid = await iq.place_trade(1.0, asset, ds_sig, 1)
                if oid:
                    consensus_trades += 1
                    try:
                        r = await asyncio.wait_for(iq.client.check_order(oid, expiration=1), timeout=4*60)
                        if r and r[0]:
                            pnl = float(r[2])
                            won = pnl > 0
                        else:
                            pnl, won = 0.0, False
                    except Exception:
                        pnl, won = 0.0, False
                    if won:
                        consensus_wins += 1
                    result = {
                        "asset": asset,
                        "signal": ds_sig,
                        "deepseek": ds_sig,
                        "gemma": gemma_sig,
                        "pnl": pnl,
                        "won": won,
                        "wr": consensus_wins / consensus_trades if consensus_trades > 0 else 0,
                    }
                    results.append(result)
                    log.info("  Result: %s  pnl=$%+.2f  cumulative_wr=%.1f%%", "WIN" if won else "LOSS", pnl, result["wr"] * 100)
                break
            elif ds_sig != gemma_sig:
                log.debug("  Disagreement: waiting for consensus...")
            else:
                log.debug("  Both returned PASS: waiting for signal...")

            await asyncio.sleep(1)

    log.info("\n" + "="*60)
    log.info("DUAL-MODEL CONSENSUS TEST RESULTS")
    log.info("="*60)
    log.info("Consensus trades executed: %d", consensus_trades)
    log.info("Consensus wins: %d", consensus_wins)
    if consensus_trades > 0:
        log.info("Consensus win rate: %.1f%%", (consensus_wins / consensus_trades) * 100)
    log.info("="*60)

    # Write to CSV
    with open("test_consensus_results.csv", "w", newline="", encoding="utf-8") as f:
        if results:
            w = csv.DictWriter(f, fieldnames=results[0].keys())
            w.writeheader()
            w.writerows(results)
            log.info("Results saved to test_consensus_results.csv")

    await iq.client.close()


if __name__ == "__main__":
    asyncio.run(main())
