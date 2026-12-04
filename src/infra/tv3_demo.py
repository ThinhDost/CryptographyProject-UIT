"""Kiểm thử F12–F13 bằng dữ liệu tổng hợp, lưu minh chứng và gói có thể phân phối qua Docker."""

import argparse
import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import torch

from src.common import config
from src.infra.tv3_evaluation import evaluate_run
from src.infra.corpus_recorder import CorpusRecorder
from src.pqc.provision import create_identity
from src.pqc.provenance import accept_release
from src.ml.models.toy_cnn import ToyCNN


def demo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "heldout.npz"
        # Nhãn cố định để biết trước kết quả. Đây chỉ là phép thử đường đi của chương trình.
        images = np.zeros((len(config.HOSPITAL_CLIENTS), *config.IMAGE_SIZE), dtype=np.uint8)
        labels = np.ones(len(images), dtype=np.int64)
        np.savez(data, clean_images=images, clean_labels=labels,
                 trigger_images=images.copy(), trigger_labels=labels.copy())
        model = ToyCNN()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.fc2.bias[1] = 1
            reference = model.get_flattened_parameters().numpy().copy()
            model.fc2.bias[config.BACKDOOR_TARGET_LABEL] = 2
            bad = model.get_flattened_parameters().numpy().copy()
        cohort = list(range(1, config.NUM_CLIENTS_N + 1))
        version = config.INITIAL_SYSTEM_VERSION
        identity = Path(tmp) / "identity"
        create_identity(identity)
        registry = root / "accepted.sqlite"
        accepted = evaluate_run(reference, reference, data, root / "admit", "synthetic_control",
                                1, version, cohort, registry=registry, key_dir=identity)
        rejected = evaluate_run(reference, bad, data, root / "reject", "synthetic_control",
                                2, version + 1, cohort, registry=registry, key_dir=identity)
        if not accepted or rejected or (root / "reject" / "release").exists():
            raise RuntimeError("Kết quả cổng kiểm định khác kết quả tham chiếu.")
        # Mở kết nối mới để kiểm tra F12 đã giữ đúng bản cũ trên đĩa.
        with sqlite3.connect(registry) as db:
            stored_version, saved_model = db.execute("SELECT version, model FROM current_release").fetchone()
        expected = reference.astype("<f4").tobytes()
        if stored_version != version or saved_model != expected:
            raise RuntimeError("Kho phát hành bị thay đổi sau khi F12 từ chối.")
        package = root / "admit" / "release"
        envelope = json.loads((package / "release.json").read_text(encoding="utf8"))
        key = (identity / "trusted.pub").read_bytes()
        evidence = CorpusRecorder(str(root / "admit"))
        for case, data in [("replay", expected), ("modified_checkpoint", bad.astype("<f4").tobytes())]:
            try:
                accept_release(registry, envelope, data, key)
            except ValueError as error:
                evidence.record_entry("D8", {"event": case, "input_source": "synthetic_control",
                    "round_id": 1, "blocked": True, "reason": str(error),
                    "retained_hash": hashlib.sha256(saved_model).hexdigest(), "version": stored_version})
            else:
                raise RuntimeError("Máy chủ đã tiếp nhận một bản không hợp lệ.")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    demo(args.run)
