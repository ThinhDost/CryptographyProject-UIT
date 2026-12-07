"""
Builds ``heldout.npz`` for TV3's F12 Validation Gate from the official MedMNIST *val* split.

Contract (src/infra/README_TV3.md, src/robustness/evaluation_harness.load_heldout):
    clean_images   uint8 (N, 28, 28)   val images, never used for hospital training
    clean_labels   uint8 (N,)          original labels 0/1
    trigger_images uint8 (N, 28, 28)   same images with the 3x3 trigger at [25:28, 25:28] = 255
    trigger_labels uint8 (N,)          ORIGINAL labels (the gate drops target-class rows from the ASR denominator)

Separation guarantee:
    - Index level: hospitals only receive indices of the train split (see HospitalCohortManager),
      so I_train ∩ I_val = ∅ by construction.
    - Pixel level: the official release contains val images that are byte-identical to train
      images (8 for PneumoniaMNIST 28x28). Those are dropped here, so no held-out image can have
      been seen during training even as a duplicate.

Run:  python -m src.ml.datasets.heldout_builder
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from src.attacks.backdoor_trojan import apply_trigger_uint8, TRIGGER_ROWS, TRIGGER_COLS
from src.common.config import BACKDOOR_TARGET_LABEL
from src.ml.datasets.medmnist_loader import MedMNISTDatasetManager
from src.ml.tv2_config import DATA_DIR, PROJECT_ROOT

DEFAULT_OUTPUT = DATA_DIR / "heldout.npz"
DEFAULT_MANIFEST = PROJECT_ROOT / "evidence" / "d7_robustness_poisoning" / "heldout_manifest.json"


def _sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def build_heldout(manager: MedMNISTDatasetManager) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Return the four held-out arrays and a manifest describing their provenance."""
    if manager.val_dataset is None:
        manager.download_and_load()
    train_imgs = np.asarray(manager.train_dataset.imgs)
    val_imgs = np.asarray(manager.val_dataset.imgs)
    val_labels = np.asarray(manager.val_dataset.labels).reshape(-1)
    test_imgs = np.asarray(manager.test_dataset.imgs)

    train_hashes = {img.tobytes() for img in train_imgs}
    test_hashes = {img.tobytes() for img in test_imgs}
    dropped = [i for i, img in enumerate(val_imgs) if img.tobytes() in train_hashes or img.tobytes() in test_hashes]
    kept = np.array([i for i in range(len(val_imgs)) if i not in set(dropped)], dtype=np.int64)

    clean_images = val_imgs[kept].astype(np.uint8)
    clean_labels = val_labels[kept].astype(np.uint8)
    arrays = {
        "clean_images": clean_images,
        "clean_labels": clean_labels,
        "trigger_images": apply_trigger_uint8(clean_images),
        "trigger_labels": clean_labels.copy(),
    }
    unique, counts = np.unique(clean_labels, return_counts=True)
    manifest = {
        "event": "Heldout_Validation_Set",
        "producer": "TV2",
        "consumer": "TV3 F12 ValidationGate",
        "source_split": "medmnist_pneumoniamnist_val_28",
        "source_val_size": int(len(val_imgs)),
        "kept_val_indices": kept.tolist(),
        "dropped_val_indices": dropped,
        "dropped_reason": "pixel-identical to a train or test image in the official MedMNIST release",
        "num_clean": int(len(clean_images)),
        "num_trigger": int(len(clean_images)),
        "class_counts": {int(k): int(v) for k, v in zip(unique, counts)},
        "asr_denominator": int((clean_labels != BACKDOOR_TARGET_LABEL).sum()),
        "trigger": {
            "rows": [TRIGGER_ROWS.start, TRIGGER_ROWS.stop],
            "cols": [TRIGGER_COLS.start, TRIGGER_COLS.stop],
            "value_uint8": 255,
            "target_label": BACKDOOR_TARGET_LABEL,
        },
        "train_overlap_pixel": 0,
        "array_sha256": {k: _sha256(v) for k, v in arrays.items()},
    }
    return arrays, manifest


def write_heldout(output: Path = DEFAULT_OUTPUT, manifest_path: Path = DEFAULT_MANIFEST) -> Dict[str, Any]:
    manager = MedMNISTDatasetManager()
    manager.download_and_load()
    arrays, manifest = build_heldout(manager)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **arrays)
    manifest["file"] = str(output.relative_to(PROJECT_ROOT)) if output.is_relative_to(PROJECT_ROOT) else str(output)
    manifest["file_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    manifest["timestamp"] = datetime.now(timezone.utc).isoformat()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build heldout.npz (val split) for the F12 gate")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    m = write_heldout(args.output, args.manifest)
    print(f"[OK] {m['file']}: {m['num_clean']} clean + {m['num_trigger']} trigger images, "
          f"classes {m['class_counts']}, dropped {len(m['dropped_val_indices'])} duplicates")
    print(f"     manifest -> {args.manifest}")
