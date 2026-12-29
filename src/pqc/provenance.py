"""F2/F3 và F13: chữ ký ML-DSA-65 liên kết loại thông điệp, phiên bản và SHA-256 của trọng số."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from src.common import config
from src.pqc.keystore import BLOB_MAGIC, decrypt_blob_with_key, encrypt_blob_with_key
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.federation.server import RoundManifest
from src.pqc.mldsa_signer import MLDSASigner


def sign_manifest(manifest: RoundManifest, secret_key: bytes) -> bytes:
    """Hàm gọi lại ở F2. Kiểu thông điệp được ký cùng nội dung."""
    payload = {"kind": "RoundManifest", **asdict(manifest)}
    return MLDSASigner().sign_json(payload, secret_key)[0]


def verify_manifest(manifest: RoundManifest, signature: bytes, model: bytes,
                    public_key: bytes, expected_round: int, expected_version: int) -> bool:
    payload = {"kind": "RoundManifest", **asdict(manifest)}
    valid, _ = MLDSASigner().verify_json(payload, signature, public_key)
    return (valid and manifest.round_id == expected_round
            and manifest.version_monotonic == expected_version
            and manifest.clipping_bound == config.L2_NORM_CLIPPING_BOUND
            and len(model) == config.PARAM_VECTOR_BYTES
            and manifest.model_hash == hashlib.sha256(model).hexdigest())


def validate_metadata(round_id: int, version: int, cohort: list[int]) -> None:
    if type(round_id) is not int or round_id <= 0:
        raise ValueError("Mã vòng phải là số nguyên dương.")
    if type(version) is not int or not config.INITIAL_SYSTEM_VERSION <= version < 2**63:
        raise ValueError("Phiên bản nằm ngoài miền lưu trữ.")
    if not isinstance(cohort, list) or not config.THRESHOLD_T <= len(cohort) <= config.NUM_CLIENTS_N:
        raise ValueError("Số bệnh viện tham gia không hợp lệ.")
    if any(type(i) is not int or not 1 <= i <= config.NUM_CLIENTS_N for i in cohort):
        raise ValueError("Mã bệnh viện không hợp lệ.")
    if len(set(cohort)) != len(cohort):
        raise ValueError("Danh sách bệnh viện bị trùng.")


def sign_release(model: bytes, round_id: int, version: int, cohort: list[int],
                 secret_key: bytes) -> dict:
    """TV1 gọi sau khi F12 chấp thuận ứng viên; model là vector float32 theo thứ tự byte nhỏ trước."""
    validate_metadata(round_id, version, cohort)
    if len(model) != config.PARAM_VECTOR_BYTES:
        raise ValueError("Sai kích thước checkpoint.")
    metadata = {"kind": "ModelRelease", "round_id": round_id, "version_monotonic": version,
                "model_hash": hashlib.sha256(model).hexdigest(), "active_cohort": cohort}
    signature, _ = MLDSASigner().sign_json(metadata, secret_key)
    return {"metadata": metadata, "signature": signature.hex()}


def verify_release(envelope: dict, model: bytes, public_key: bytes) -> int:
    metadata = envelope["metadata"]
    signature = bytes.fromhex(envelope["signature"])
    valid, _ = MLDSASigner().verify_json(metadata, signature, public_key)
    if not valid or metadata.get("kind") != "ModelRelease":
        raise ValueError("Chữ ký hoặc loại thông điệp không hợp lệ.")
    if len(model) != config.PARAM_VECTOR_BYTES or metadata.get("model_hash") != hashlib.sha256(model).hexdigest():
        raise ValueError("Nội dung checkpoint không khớp bản đã ký.")
    version = metadata["version_monotonic"]
    validate_metadata(metadata["round_id"], version, metadata["active_cohort"])
    return version


def _release_storage_aad(version: int) -> bytes:
    return f"SFL-SQLITE-RELEASE-V1:{version}".encode("utf-8")


def _accept_release_impl(
    database: Path,
    envelope: dict,
    model: bytes,
    public_key: bytes,
    *,
    expected_base: bytes | None = None,
    storage_key: bytes | bytearray | None = None,
) -> int:
    version = verify_release(envelope, model, public_key)
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database)
    try:
        with connection:
            # Chỉ một tiến trình được kiểm tra và thay phiên bản tại một thời điểm.
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("CREATE TABLE IF NOT EXISTS current_release "
                               "(id INTEGER PRIMARY KEY, version INTEGER, model BLOB, envelope TEXT)")
            current = connection.execute("SELECT version, model FROM current_release WHERE id = 1").fetchone()
            # Khi phía server phát hành, so lại bản gốc trong cùng giao dịch.
            # Một vòng chạy chậm sẽ không ghi đè bản mà vòng khác vừa duyệt.
            if expected_base is not None:
                if current is None and version != config.INITIAL_SYSTEM_VERSION:
                    raise ValueError("Lần khởi tạo phải dùng phiên bản đầu của hệ thống.")
                if current:
                    current_model = current[1]
                    if current_model.startswith(BLOB_MAGIC):
                        if storage_key is None:
                            raise ValueError("Kho phát hành đã mã hóa: cần storage_key để đối chiếu bản tham chiếu.")
                        current_model = decrypt_blob_with_key(
                            current_model, storage_key, aad=_release_storage_aad(current[0])
                        )
                    if current_model != expected_base or version != current[0] + 1:
                        raise ValueError("Bản tham chiếu đã thay đổi, cần kiểm định lại.")
            if current and version <= current[0]:
                raise ValueError("Phiên bản này đã cũ hoặc đã được tiếp nhận.")
            stored_model = (
                encrypt_blob_with_key(model, storage_key, aad=_release_storage_aad(version))
                if storage_key is not None
                else model
            )
            connection.execute("INSERT OR REPLACE INTO current_release VALUES (1, ?, ?, ?)",
                               (version, stored_model, json.dumps(envelope, sort_keys=True)))
    finally:
        connection.close()
    return version


def accept_release(database: Path, envelope: dict, model: bytes, public_key: bytes,
                   *, expected_base: bytes | None = None) -> int:
    """Xác minh bằng khóa tin cậy đã cấp trước. Ghi cả phiên bản và trọng số trong một giao dịch."""
    return _accept_release_impl(database, envelope, model, public_key, expected_base=expected_base)


def accept_release_encrypted(
    database: Path,
    envelope: dict,
    model: bytes,
    public_key: bytes,
    storage_key: bytes | bytearray,
    *,
    expected_base: bytes | None = None,
) -> int:
    """Phiên bản lưu trữ an toàn at-rest: mã hóa cột model BLOB bằng AES-256-GCM trong SQLite."""
    return _accept_release_impl(
        database,
        envelope,
        model,
        public_key,
        expected_base=expected_base,
        storage_key=storage_key,
    )


def load_release(database: Path, *, storage_key: bytes | bytearray | None = None) -> tuple[int, bytes, dict]:
    """Đọc phiên bản hiện tại từ SQLite (tự giải mã AES-256-GCM nếu lưu ở chế độ mã hóa)."""
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        row = connection.execute("SELECT version, model, envelope FROM current_release WHERE id = 1").fetchone()
    finally:
        connection.close()
    if row is None:
        raise ValueError("Kho chưa có bản phát hành.")
    version, raw_model, env_text = row
    if raw_model.startswith(BLOB_MAGIC):
        if storage_key is None:
            raise ValueError("Checkpoint trong SQLite đã được mã hóa AES-256-GCM; cần storage_key để giải mã.")
        model = decrypt_blob_with_key(raw_model, storage_key, aad=_release_storage_aad(version))
    else:
        model = raw_model
    return int(version), model, json.loads(env_text)
