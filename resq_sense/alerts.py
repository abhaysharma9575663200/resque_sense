"""Webhook alerts for new incidents at or above a priority level."""

from __future__ import annotations

import json
import logging
import threading
import urllib.request

from . import __version__
from .schemas import PRIORITY_RANK

log = logging.getLogger(__name__)


class WebhookAlerter:
    """POSTs a JSON event for each qualifying incident, in a background thread.

    A slow or failing webhook never blocks detection; failures are logged.
    """

    def __init__(self, url: str | None, min_level: str = "CRITICAL", timeout: float = 5.0):
        if min_level not in PRIORITY_RANK:
            raise ValueError(f"Unknown alert level: {min_level}")
        if url and not url.startswith(("http://", "https://")):
            raise ValueError("Alert webhook URL must start with http:// or https://")
        self.url = url
        self.min_rank = PRIORITY_RANK[min_level]
        self.timeout = timeout

    def should_alert(self, incident: dict) -> bool:
        rank = PRIORITY_RANK.get(incident.get("triage_level", ""), 99)
        return bool(self.url) and rank <= self.min_rank

    def notify(self, incident: dict) -> bool:
        """Queue an alert. Returns True if one was sent."""
        if not self.should_alert(incident):
            return False
        payload = {"event": "resq.incident", "version": __version__, "incident": incident}
        threading.Thread(target=self.send, args=(payload,), daemon=True).start()
        return True

    def send(self, payload: dict) -> bool:
        request = urllib.request.Request(  # noqa: S310 (scheme checked in __init__)
            self.url,
            data=json.dumps(payload, default=str).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": f"resq-sense/{__version__}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310
                return 200 <= response.status < 300
        except Exception as exc:
            log.warning("Alert webhook failed: %s", exc)
            return False
