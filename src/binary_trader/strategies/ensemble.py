import logging
from typing import Any

log = logging.getLogger(__name__)

TRADE_DIRECTIONS = frozenset({"CALL", "PUT"})


class EnsembleStrategy:
    @staticmethod
    def evaluate(
        chat_signal: dict[str, Any],
        reasoner_signal: dict[str, Any],
    ) -> tuple[bool, str | None]:
        chat = chat_signal.get("signal", "PASS")
        reasoner = reasoner_signal.get("signal", "PASS")

        if chat == reasoner and chat in TRADE_DIRECTIONS:
            log.info("Agreement on %s", chat)
            return True, chat.lower()

        log.info("Disagreement — chat=%s reasoner=%s", chat, reasoner)
        return False, None
