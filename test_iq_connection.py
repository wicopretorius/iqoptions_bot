#!/usr/bin/env python3
"""Test IQ Option API connectivity."""
import asyncio
import logging
import time

from iqoption_async.client import IQOptionClient

logging.basicConfig(level=logging.DEBUG)
log = logging.getLogger(__name__)


async def main():
    email = "wico.pretorius@gmail.com"
    password = "E1n$te1n@1977"

    log.info("Creating client...")
    client = IQOptionClient(email, password)

    log.info("Connecting...")
    success, reason = await client.connect()
    if not success:
        log.error("Connection failed: %s", reason)
        return

    log.info("Connected! Switching to PRACTICE...")
    await client.change_balance("PRACTICE")

    log.info("Fetching balance...")
    balance = await client.get_balance()
    log.info("Balance: %s", balance)

    log.info("Fetching candles for EURUSD-OTC...")
    try:
        raw = await client.get_candles("EURUSD-OTC", 1, 50, time.time())
        if raw:
            log.info("Got %d candles", len(raw))
            log.info("First candle: %s", raw[0] if raw else None)
        else:
            log.warning("get_candles returned None")
    except Exception as e:
        log.exception("get_candles failed: %s", e)

    log.info("Closing...")
    await client.close()
    log.info("Done")


if __name__ == "__main__":
    asyncio.run(main())
