import json
import logging
import re
from typing import Any

from openai import AsyncOpenAI

from binary_trader.llm.prompts import SYSTEM_PROMPT

log = logging.getLogger(__name__)


class DeepSeekClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.deepseek.com/v1",
        temperature: float = 0.0,
    ) -> None:
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.is_reasoner = "reasoner" in model

    async def get_signal(self, user_prompt: str) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 256,
        }
        if not self.is_reasoner:
            kwargs["temperature"] = self.temperature
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = await self.client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content or ""
            return self._parse(content)
        except Exception:
            log.exception("LLM call failed on %s", self.model)
            return {"signal": "PASS", "confidence": 0, "reasoning": "api_error"}

    def _parse(self, content: str) -> dict[str, Any]:
        if not self.is_reasoner:
            return json.loads(content)

        try:
            match = re.search(r"\{.*?\}", content, re.DOTALL)
            if match:
                return json.loads(match.group())
        except (json.JSONDecodeError, AttributeError):
            pass

        upper = content.upper()
        for word in ("CALL", "PUT", "PASS"):
            if word in upper:
                return {"signal": word, "confidence": 50, "reasoning": "keyword_extracted"}

        return {"signal": "PASS", "confidence": 0, "reasoning": "parse_fallback"}
