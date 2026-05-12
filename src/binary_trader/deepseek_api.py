"""LLM ensemble — DeepSeek Chat + Gemini Pool for binary signal generation.

Rotates through 4 Gemini models to stay under the 20 RPM free-tier limit
per model. With 4 models, total capacity is ~80 calls/min.
"""

import asyncio
import logging
import warnings
from typing import Literal

import google.genai as genai
from openai import AsyncOpenAI

warnings.filterwarnings("ignore", category=FutureWarning, module="google")

log = logging.getLogger(__name__)
logging.getLogger("google_genai.models").setLevel(logging.WARNING)

SignalWord = Literal["CALL", "PUT", "PASS"]

GEMINI_POOL = [
    "gemini-2.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.5-flash-lite",
]


def _extract_signal(text: str) -> SignalWord:
    upper = text.strip().upper()
    for word in ("CALL", "PUT", "PASS"):
        if word in upper:
            return word
    log.warning("Could not extract signal from: %r", text)
    return "PASS"


class DeepSeekTrader:
    """Ensemble: DeepSeek Chat + Gemini pool with round-robin model rotation.

    Cycles through 6 Gemini models to avoid hitting the 20 RPM free-tier
    limit on any single model.
    """

    def __init__(
        self,
        api_key: str,
        chat_model: str = "deepseek-chat",
        google_api_key: str = "",
        gemini_model: str = "gemini-2.5-flash",
    ) -> None:
        self.ds_client = AsyncOpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        self.chat_model = chat_model

        if google_api_key:
            self.gemini = genai.Client(api_key=google_api_key)
            self._gemini_idx = 0
            self._gemini_lock = asyncio.Lock()
        else:
            self.gemini = None
            self._gemini_lock = None

    async def get_signal(
        self,
        prompt: str,
        use_gemini: bool = False,
        timeout: float = 10.0,
    ) -> str:
        if use_gemini and self._gemini_lock:
            return await self._gemini_signal(prompt, timeout)
        return await self._chat_signal(prompt, timeout)

    async def _chat_signal(self, prompt: str, timeout: float) -> str:
        try:
            response = await asyncio.wait_for(
                self.ds_client.chat.completions.create(
                    model=self.chat_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=64,
                ),
                timeout=timeout,
            )
            content = response.choices[0].message.content or ""
            return content.strip().upper()
        except Exception:
            log.exception("DeepSeek Chat call failed")
            return "PASS"

    async def _gemini_signal(self, prompt: str, timeout: float) -> str:
        if not self.gemini:
            return "PASS"

        model = GEMINI_POOL[self._gemini_idx % len(GEMINI_POOL)]
        self._gemini_idx += 1
        try:
            response = await asyncio.wait_for(
                self.gemini.aio.models.generate_content(model=model, contents=prompt),
                timeout=timeout,
            )
            text = response.text or ""
            return text.strip().upper()
        except Exception as e:
            log.warning("Gemini call failed on model %s: %s", model, str(e))
            return "PASS"

    async def ensemble_signal(
        self,
        prompt: str,
        timeout: float = 20.0,
    ) -> tuple[SignalWord, str, str]:
        """Call DeepSeek Chat and Gemini in parallel. Must agree for trade."""
        chat_raw, gemini_raw = await asyncio.gather(
            self.get_signal(prompt, use_gemini=False, timeout=timeout),
            self.get_signal(prompt, use_gemini=True, timeout=timeout),
        )

        chat_word = _extract_signal(chat_raw)
        gemini_word = _extract_signal(gemini_raw)

        log.info("Ensemble — chat: %s, gemini: %s", chat_word, gemini_word)

        if chat_word == gemini_word:
            decision = chat_word
        else:
            decision: SignalWord = "PASS"

        log.info("Ensemble decision: %s", decision)
        return decision, chat_raw, gemini_raw
