"""Evaluation tool — logs prompts + model responses for first 10 assets, 30 cycles each.

No trades placed. Outputs everything to eval_signals.json for analysis.
"""

import asyncio
import json
import logging
import warnings
from datetime import datetime, timezone
from pathlib import Path

from openai import AsyncOpenAI

from binary_trader.config import config
from binary_trader.iq_trader import IQTrader
from binary_trader.prompt_builder import build_trading_prompt

warnings.filterwarnings("ignore")

log = logging.getLogger(__name__)

CYCLES = 30


class EvalBot:
    def __init__(self) -> None:
        self.iq = IQTrader()
        self.ds = AsyncOpenAI(api_key=config.deepseek.api_key, base_url="https://api.deepseek.com")
        import google.genai as genai
        self.gemini = genai.Client(api_key=config.deepseek.google_api_key)
        self.results: list[dict] = []

    async def run(self) -> None:
        log.info("Eval — 10 assets × %d cycles, full prompt logging", CYCLES)

        if not await self.iq.connect(config.iqoption.email, config.iqoption.password):
            return log.error("Connect failed")
        await self.iq.switch_to_practice()

        live = await self.iq.get_available_assets()
        ootc = [a for a in live if a.endswith("-OTC")] if live else []
        assets = ootc[:10]
        log.info("Assets: %s", assets)

        for name in assets:
            log.info("=== %s ===", name)
            for i in range(CYCLES):
                df = await self.iq.fetch_candles(name, 1, config.features.lookback_candles)
                if df is None or len(df) < 20:
                    continue

                prompt = build_trading_prompt(df, name, interval_min=1, last_n_closes=10)

                # Call both models concurrently
                ds_raw, gm_raw = await asyncio.gather(
                    self._call_ds(prompt),
                    self._call_gm(prompt),
                )

                ds_sig = self._extract(ds_raw)
                gm_sig = self._extract(gm_raw)

                agreed = ds_sig == gm_sig and ds_sig in ("CALL", "PUT")

                entry = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "asset": name,
                    "cycle": i + 1,
                    "prompt": prompt,
                    "deepseek": {"raw": ds_raw, "signal": ds_sig},
                    "gemini": {"raw": gm_raw, "signal": gm_sig},
                    "agreed": agreed,
                    "price": float(df.iloc[-1]["close"]),
                }
                self.results.append(entry)

                log.info("  #%02d  DS=%s  GM=%s  %s", i+1, ds_sig, gm_sig,
                         "TRADE" if agreed else "PASS")

        # Write results
        path = Path("eval_signals.json")
        path.write_text(json.dumps(self.results, indent=2, default=str), encoding="utf-8")
        log.info("Wrote %d entries to %s", len(self.results), path)

        # Summary
        total = len(self.results)
        agreed = sum(1 for r in self.results if r["agreed"])
        ds_calls = sum(1 for r in self.results if r["deepseek"]["signal"] in ("CALL", "PUT"))
        gm_calls = sum(1 for r in self.results if r["gemini"]["signal"] in ("CALL", "PUT"))
        log.info("Summary: %d cycles, %d agreed (%.1f%%), DS made %d calls, GM made %d calls",
                 total, agreed, agreed/total*100 if total else 0, ds_calls, gm_calls)

        if self.iq.client:
            await self.iq.client.close()

    async def _call_ds(self, prompt: str) -> str:
        try:
            r = await self.ds.chat.completions.create(
                model="deepseek-chat", messages=[{"role": "user", "content": prompt}],
                temperature=0.0, max_tokens=256,
            )
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            return f"ERROR: {e}"

    async def _call_gm(self, prompt: str) -> str:
        try:
            r = await self.gemini.aio.models.generate_content(
                model="gemini-2.5-flash", contents=prompt,
            )
            return (r.text or "").strip()
        except Exception as e:
            return f"ERROR: {e}"

    @staticmethod
    def _extract(text: str) -> str:
        upper = text.strip().upper()
        for w in ("CALL", "PUT", "PASS"):
            if w in upper:
                return w
        return "PASS"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    bot = EvalBot()
    asyncio.run(bot.run())


if __name__ == "__main__":
    main()
