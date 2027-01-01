"""Xuất lại bản đã chấp nhận từ SQLite khi thiếu gói phân phối sau lần chạy bị ngắt."""

import argparse
import json
import sqlite3
import tempfile
from pathlib import Path
from contextlib import closing

from src.pqc.provenance import verify_release


def export_release(registry: Path, destination: Path, public_key: bytes) -> None:
    """Đọc một ảnh chụp nhất quán; chỉ đổi tên thư mục sau khi đã ghi đủ hai tệp."""
    if destination.exists():
        raise FileExistsError(destination)
    with closing(sqlite3.connect(registry.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        row = connection.execute("SELECT model, envelope FROM current_release WHERE id=1").fetchone()
    if row is None:
        raise ValueError("Kho chưa có bản phát hành.")
    model, text = row
    envelope = json.loads(text)
    verify_release(envelope, model, public_key)
    write_bundle(destination, model, envelope)


def write_bundle(destination: Path, model: bytes, envelope: dict, *, replace: bool = False) -> None:
    """Công bố cả hai tệp cùng lúc sau khi việc kiểm tra hoàn tất."""
    if destination.exists() and not replace:
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        bundle = Path(stage) / "release"
        bundle.mkdir()
        (bundle / "model.bin").write_bytes(model)
        (bundle / "release.json").write_text(json.dumps(envelope, indent=2), encoding="utf-8")
        # Ngắt đúng giữa hai lần đổi tên thì dùng export_release để xuất lại từ SQLite.
        if destination.exists():
            destination.rename(Path(stage) / "previous")
        bundle.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("trusted_key", type=Path)
    args = parser.parse_args()
    export_release(args.registry, args.destination, args.trusted_key.read_bytes())
