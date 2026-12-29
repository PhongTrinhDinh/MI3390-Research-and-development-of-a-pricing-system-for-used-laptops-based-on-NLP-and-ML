from __future__ import annotations

import contextvars
import json
import logging
import os
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Iterator

_request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)
_entry_point_var: contextvars.ContextVar[str] = contextvars.ContextVar("entry_point", default="cli")

_SENSITIVE_KEYS = frozenset({
    "authorization",
    "cookie",
    "set-cookie",
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "access_token",
    "refresh_token",
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
    "webhook_url",
})

_MAX_BYTES = 10 * 1024 * 1024
_BACKUP_COUNT = 5


def get_request_id() -> str | None:
    return _request_id_var.get()


def get_entry_point() -> str:
    return _entry_point_var.get()


@contextmanager
def bind_log_context(
    request_id: str | None = None,
    entry_point: str | None = None,
) -> Iterator[None]:
    """Attach correlation ID and entry point to ContextVars for the duration of a block."""
    req_token = _request_id_var.set(request_id) if request_id is not None else None
    ep_token = _entry_point_var.set(entry_point) if entry_point is not None else None
    try:
        yield
    finally:
        if req_token is not None:
            _request_id_var.reset(req_token)
        if ep_token is not None:
            _entry_point_var.reset(ep_token)


def redact_sensitive(obj: Any) -> Any:
    """Recursively redact sensitive keys so credentials/tokens are never written to JSONL logs."""
    if isinstance(obj, dict):
        return {
            k: ("[REDACTED]" if str(k).lower() in _SENSITIVE_KEYS else redact_sensitive(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [redact_sensitive(item) for item in obj]
    if isinstance(obj, tuple):
        return [redact_sensitive(item) for item in obj]
    return obj


class _JsonLineFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = getattr(record, "structured_payload", None)
        if not isinstance(payload, dict):
            payload = {"message": record.getMessage()}
        return json.dumps(payload, ensure_ascii=False, default=str)


class JsonlEventLogger:
    """Thread-safe rotating JSON Lines event logger with automatic correlation context."""

    def __init__(
        self,
        name: str,
        log_path: str | Path,
        max_bytes: int = _MAX_BYTES,
        backup_count: int = _BACKUP_COUNT,
    ) -> None:
        self.name = name
        self.log_path = Path(log_path)
        self._max_bytes = max_bytes
        self._backup_count = backup_count
        self._lock = threading.Lock()
        self._logger = logging.getLogger(f"jsonl.{name}.{self.log_path.resolve()}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        self._handler: RotatingFileHandler | None = None
        self._ensure_handler()

    def _ensure_handler(self) -> None:
        if self._handler is not None:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(
                str(self.log_path),
                maxBytes=self._max_bytes,
                backupCount=self._backup_count,
                encoding="utf-8",
            )
            handler.setFormatter(_JsonLineFormatter())
            self._logger.handlers.clear()
            self._logger.addHandler(handler)
            self._handler = handler
        except OSError:
            self._handler = None

    def reconfigure(self, new_path: str | Path) -> None:
        with self._lock:
            target = Path(new_path)
            if target == self.log_path and self._handler is not None:
                return
            self.close_unlocked()
            self.log_path = target
            self._logger = logging.getLogger(f"jsonl.{self.name}.{self.log_path.resolve()}")
            self._logger.setLevel(logging.INFO)
            self._logger.propagate = False
            self._ensure_handler()

    def log_event(
        self,
        event: str,
        level: str = "INFO",
        request_id: str | None = None,
        entry_point: str | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "level": level.upper(),
            "event": event,
            "entry_point": entry_point or get_entry_point(),
        }
        rid = request_id if request_id is not None else get_request_id()
        if rid is not None:
            payload["request_id"] = rid
        payload.update(redact_sensitive(fields))

        with self._lock:
            self._ensure_handler()
            if self._handler is not None:
                record = self._logger.makeRecord(
                    self._logger.name,
                    getattr(logging, level.upper(), logging.INFO),
                    __file__,
                    0,
                    event,
                    (),
                    None,
                )
                record.structured_payload = payload
                try:
                    self._logger.handle(record)
                    self._handler.flush()
                except OSError:
                    pass
        return payload

    def close_unlocked(self) -> None:
        if self._handler is not None:
            try:
                self._handler.close()
            finally:
                self._logger.removeHandler(self._handler)
                self._handler = None

    def close(self) -> None:
        with self._lock:
            self.close_unlocked()


def create_default_loggers(
    access_log_path: str | None = None,
    inference_log_path: str | None = None,
    drift_alert_log_path: str | None = None,
) -> tuple[JsonlEventLogger, JsonlEventLogger, JsonlEventLogger]:
    """Create the three standard monitoring JSONL loggers (access, inference, drift/alerts)."""
    access = JsonlEventLogger(
        "serving_access",
        access_log_path or os.getenv("SERVING_ACCESS_LOG_PATH", "logs/serving/access.jsonl"),
    )
    inference = JsonlEventLogger(
        "ml_inference",
        inference_log_path or os.getenv("INFERENCE_LOG_PATH", "logs/monitoring/inference_events.jsonl"),
    )
    drift = JsonlEventLogger(
        "drift_and_alerts",
        drift_alert_log_path or os.getenv("DRIFT_ALERT_LOG_PATH", "logs/monitoring/drift_and_alerts.jsonl"),
    )
    return access, inference, drift
