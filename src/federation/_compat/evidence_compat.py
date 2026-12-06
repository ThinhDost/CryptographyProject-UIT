"""TV3 evidence and zeroization compatibility boundary for TV1."""

from __future__ import annotations

import warnings
from typing import Any, Callable


try:
    from src.infra.corpus_recorder import CorpusRecorder

    EVIDENCE_SOURCE = "real"
    EVIDENCE_IMPORT_ERROR: str | None = None

    def record_event(event: dict[str, Any]) -> None:
        """Record through the real TV3 file-locking recorder."""

        CorpusRecorder().record_event(event)

except ImportError as exc:
    CorpusRecorder = None  # type: ignore[assignment]
    EVIDENCE_SOURCE = "stub"
    EVIDENCE_IMPORT_ERROR = str(exc)
    import json
    import os
    from pathlib import Path
    from datetime import datetime, timezone

    warnings.warn(
        "[STUB] CorpusRecorder.record_event thay cho src.infra.corpus_recorder – chưa tích hợp; "
        f"import error: {exc}",
        RuntimeWarning,
        stacklevel=2,
    )

    def record_event(event: dict[str, Any]) -> None:
        # TODO(TV3-04): thay bằng bản thật khi có
        warnings.warn(
            "[STUB] writing explicit fallback evidence; replace with TV3 CorpusRecorder",
            RuntimeWarning,
            stacklevel=2,
        )
        payload = dict(event)
        payload.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        payload.setdefault("data_source", "synthetic")
        dependency_source = dict(payload.get("dependency_source", {}))
        dependency_source.setdefault("CorpusRecorder", "stub")
        payload["dependency_source"] = dependency_source
        corpus = str(payload.get("corpus", "D3_secagg")).split("_", 1)[0].upper()
        directories = {
            "D3": "d3_secagg",
            "D7": "d7_robustness_poisoning",
            "D8": "d8_pqc_provenance",
        }
        filenames = {
            "D3": "corpus_d3_secagg_stub.json",
            "D7": "corpus_d7_robustness_poisoning_stub.json",
            "D8": "corpus_d8_pqc_provenance_stub.json",
        }
        directory = directories.get(corpus, "d3_secagg")
        path = Path("evidence") / directory / filenames.get(corpus, "corpus_d3_secagg_stub.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        if path.exists():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            records = loaded if isinstance(loaded, list) else [loaded]
        records.append(payload)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        os.replace(temporary, path)


try:
    from src.pqc.mldsa_signer import MLDSASigner

    ZEROIZE_SOURCE = "real"
    ZEROIZE_IMPORT_ERROR: str | None = None

    def zeroize(buffer: bytearray) -> None:
        """Use TV3's bytearray zeroizer when available."""

        MLDSASigner.zeroize(buffer)

except ImportError as exc:
    ZEROIZE_SOURCE = "stub"
    ZEROIZE_IMPORT_ERROR = str(exc)
    warnings.warn(
        "[STUB] zeroize thay cho TV3 zeroization API – chưa tích hợp; "
        f"import error: {exc}",
        RuntimeWarning,
        stacklevel=2,
    )

    def zeroize(buffer: bytearray) -> None:
        # TODO(TV3-05): thay bằng bản thật khi có
        for index in range(len(buffer)):
            buffer[index] = 0
