"""Telegram alert service with per-key anti-spam cooldown and recovery notices."""

from __future__ import annotations

import logging
import time
from typing import Callable

import aiohttp

logger = logging.getLogger(__name__)


class TelegramAlerter:
    """Send operational alerts to a Telegram chat via the Bot API."""

    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        cooldown_seconds: int = 900,
        session: aiohttp.ClientSession | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._bot_token = bot_token.strip()
        self._chat_id = chat_id.strip()
        self._cooldown_seconds = cooldown_seconds
        self._external_session = session
        self._clock = clock
        self._last_sent: dict[str, float] = {}
        self._active_incidents: set[str] = set()

    @property
    def enabled(self) -> bool:
        return bool(self._bot_token and self._chat_id)

    async def send_alert(self, alert_key: str, message: str) -> bool:
        """Send an alert if not in cooldown. Never raises on network failure."""
        now = self._clock()
        last = self._last_sent.get(alert_key)
        if last is not None and (now - last) < self._cooldown_seconds:
            return False

        self._last_sent[alert_key] = now
        self._active_incidents.add(alert_key)

        if not self.enabled:
            logger.warning("[ALERT - Telegram not configured] %s: %s", alert_key, message)
            return False

        return await self._post_telegram(f"[ORB ALERT] {message}")

    async def send_recovery(self, alert_key: str, message: str) -> bool:
        """Send a recovery message only if an incident was previously active."""
        if alert_key not in self._active_incidents:
            return False

        self._active_incidents.discard(alert_key)
        self._last_sent.pop(alert_key, None)

        if not self.enabled:
            logger.info("[RECOVERED - Telegram not configured] %s: %s", alert_key, message)
            return False

        return await self._post_telegram(f"[ORB RECOVERED] {message}")

    async def _post_telegram(self, text: str) -> bool:
        url = f"https://api.telegram.org/bot{self._bot_token}/sendMessage"
        payload = {"chat_id": self._chat_id, "text": text}
        try:
            if self._external_session is not None:
                async with self._external_session.post(url, json=payload, timeout=10) as resp:
                    if resp.status != 200:
                        logger.error("Telegram API returned HTTP %d", resp.status)
                        return False
                    return True

            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, timeout=10) as resp:
                    if resp.status != 200:
                        logger.error("Telegram API returned HTTP %d", resp.status)
                        return False
                    return True
        except Exception as exc:
            logger.error("Failed to send Telegram alert: %s", exc)
            return False