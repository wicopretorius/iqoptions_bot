"""Scan bot — one asset at a time, log everything to CSV.

Flow per asset:
  1. Fetch candles → build prompt (full indicators)
  2. Send to DeepSeek Chat + Gemini 2.5 Flash
  3. If both PASS → next asset
  4. If both agree CALL/PUT → place $1 trade, wait for result
  5. Log prompt, model responses, win/loss, P&L to CSV
  6. Next asset, loop forever
"""

import asyncio
import csv
import logging
import signal
import warnings
from datetime import datetime, timezone
from pathlib import Path

from openai import AsyncOpenAI

from binary_trader.config import config
from binary_trader.iq_trader import IQTrader
from binary_trader.prompt_builder import build_trading_prompt

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)
CSV = "scan_log.csv"
FIELDS = [
    "timestamp", "asset", "ds_signal", "gm_signal", "agreed",
    "order_id", "win", "pnl", "balance",
    "prompt", "ds_raw", "gm_raw",
]


class ScanBot:
    def __init__(self) -> None:
        self.iq = IQTrader()
        self.ds = AsyncOpenAI(api_key=config.deepseek.api_key, base_url="https://api.deepseek.com")
        import google.genai as genai
        self.gemini = genai.Client(api_key=config.deepseek.google_api_key)
        self.running = True
        self._total = 0

    async def run(self) -> None:
        log.info("Scan Bot — sequential, DS+Gemini ensemble, full CSV log")
        if not await self.iq.connect(config.iqoption.email, config.iqoption.password):
            return log.error("Connect failed")
        await self.iq.switch_to_practice()
        self.iq.allow_trading = True

        live = await self.iq.get_available_assets()
        ootc = [a for a in live if a.endswith("-OTC")] if live else []
        log.info("%d OTC assets loaded", len(ootc))

        bal = await self.iq.get_balance()
        log.info("Balance: $%.2f", bal)

        loop = asyncio.get_running_loop()
        for s in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(s, lambda: asyncio.create_task(self._stop()))

        # Init CSV with header
        self._csv_write(None, None, None, None, None, None, None, None, None, None, None, header=True)

        idx = 0
        while self.running and ootc:
            name = ootc[idx % len(ootc)]
            idx += 1
            self._total += 1

            # 1. Fetch + prompt
            df = await self.iq.fetch_candles(name, 1, config.features.lookback_candles)
            if df is None or len(df) < 20:
                continue
            prompt = build_trading_prompt(df, name, interval_min=1, last_n_closes=10)

            # 2. Both models
            ds_raw, gm_raw = await asyncio.gather(self._ds(prompt), self._gm(prompt))
            ds_sig = self._extract(ds_raw)
            gm_sig = self._extract(gm_raw)
            agreed = ds_sig == gm_sig and ds_sig in ("CALL", "PUT")

            log.info("#%04d %s  DS=%s  GM=%s  %s",
                     self._total, name, ds_sig, gm_sig, "TRADE" if agreed else "pass")

            if not agreed:
                continue

            # 3. Place trade
            oid = await self.iq.place_trade(1.0, name, ds_sig, duration_minutes=1)
            if oid is None:
                self._csv_write(name, ds_sig, gm_sig, True, None, None, None, bal, prompt, ds_raw, gm_raw)
                continue

            # 4. Wait for result
            pnl, won = await self._wait(oid, 1)
            bal = await self.iq.get_balance()

            self._csv_write(name, ds_sig, gm_sig, True, str(oid), won, pnl, bal, prompt, ds_raw, gm_raw)
            log.info("  → %s  pnl=$%+.2f  bal=$%.2f", "WIN" if won else "LOSS", pnl, bal)

        await self._stop()

    async def _ds(self, p: str) -> str:
        try:
            r = await self.ds.chat.completions.create(
                model="deepseek-chat", messages=[{"role": "user", "content": p}],
                temperature=0.0, max_tokens=64,
            )
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            return f"ERR:{e}"

    async def _gm(self, p: str) -> str:
        try:
            r = await self.gemini.aio.models.generate_content(model="gemini-3-pro-preview", contents=p)
            return (r.text or "").strip()
        except Exception as e:
            return f"ERR:{e}"

    @staticmethod
    def _extract(txt: str) -> str:
        u = txt.strip().upper()
        for w in ("CALL", "PUT", "PASS"):
            if w in u:
                return w
        return "PASS"

    async def _wait(self, oid: int, exp: int):
        try:
            r = await asyncio.wait_for(self.iq.client.check_order(oid, expiration=exp), timeout=(exp + 3) * 60)
            if r and r[0]:
                return float(r[2]), float(r[2]) > 0
        except Exception:
            pass
        return 0.0, False

    def _csv_write(self, name, ds_sig, gm_sig, agreed, oid, won, pnl, bal, prompt, ds_raw, gm_raw, header=False):
        p = Path(CSV)
        e = p.exists()
        with open(p, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if header and not e:
                w.writerow(FIELDS)
            if not header:
                w.writerow([
                    datetime.now(timezone.utc).isoformat(), name or "", ds_sig or "",
                    gm_sig or "", str(agreed) if agreed is not None else "",
                    str(oid) if oid else "", "1" if won else "0" if won is not None else "",
                    f"{pnl:.2f}" if pnl is not None else "", f"{bal:.2f}" if bal is not None else "",
                    (prompt or "").replace("\n", "\\n"), (ds_raw or "").replace("\n", "\\n"),
                    (gm_raw or "").replace("\n", "\\n"),
                ])

    async def _stop(self) -> None:
        self.running = False
        if self.iq.client:
            await self.iq.client.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    asyncio.run(ScanBot().run())


if __name__ == "__main__":
    main()
