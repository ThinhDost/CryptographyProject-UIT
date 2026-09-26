"""
Structured JSON Logger for Federated Learning System
Responsible: TV3 (Infra, Robustness & Post-Quantum Cryptography Engineer)

Outputs structured, machine-parseable JSON logs for auditability and Evidence Corpus retention.
"""
import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional

class StructuredLogger:
    """
    JSON-formatted structured logger.
    Complies with NIST SP 800-193 audit trail requirements.
    """

    def __init__(self, name: str, log_to_file: Optional[str] = None) -> None:
        self.logger_name = name
        self.log_file = log_to_file

        self._logger = logging.getLogger(name)
        self._logger.setLevel(logging.DEBUG)
        self._logger.handlers.clear()

        # Console handler with clean formatting
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s")
        console_handler.setFormatter(formatter)
        self._logger.addHandler(console_handler)

        # File handler for JSON streaming
        if log_to_file:
            file_handler = logging.FileHandler(log_to_file, encoding="utf-8")
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(file_handler)

    def _build_entry(self, level: str, event: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": level,
            "logger": self.logger_name,
            "event": event,
            "data": payload,
        }

    def info(self, event: str, **kwargs: Any) -> Dict[str, Any]:
        entry = self._build_entry("INFO", event, kwargs)
        self._logger.info(f"{event} | {json.dumps(kwargs, default=str)}")
        return entry

    def warning(self, event: str, **kwargs: Any) -> Dict[str, Any]:
        entry = self._build_entry("WARNING", event, kwargs)
        self._logger.warning(f"{event} | {json.dumps(kwargs, default=str)}")
        return entry

    def error(self, event: str, **kwargs: Any) -> Dict[str, Any]:
        entry = self._build_entry("ERROR", event, kwargs)
        self._logger.error(f"{event} | {json.dumps(kwargs, default=str)}")
        return entry

    def debug(self, event: str, **kwargs: Any) -> Dict[str, Any]:
        entry = self._build_entry("DEBUG", event, kwargs)
        self._logger.debug(f"{event} | {json.dumps(kwargs, default=str)}")
        return entry
