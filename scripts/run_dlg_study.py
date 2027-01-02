"""
TV2-04: gradient inversion study for Scenes 1 and 2 (Corpus D6).

What the honest-but-curious server can see, and what an attacker recovers from it (B = 1):
  A. plain gradient, model at round 0 (initial)       -> DLG (Zhu) and Inverting Gradients (Geiping)
  B. plain gradient, model after 10 FL rounds         -> same two attacks
  C. SecAgg+ masked upload y_i of one hospital         -> Inverting Gradients
  D. SecAgg+ unmasked aggregate of 3 hospitals         -> Inverting Gradients, scored against each image

Images: first N/2 normal + N/2 pneumonia images of the TEST split (never trained on).
Reports mean / std / min / max of SSIM and PSNR and label accuracy, plus a comparison figure.

    python scripts/run_dlg_study.py [--images 8] [--seeds 3]
"""

import argparse
import json
import statistics as st
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attacks.gradient_inversion import DLG_ZHU, INVERTING_GRADIENTS, invert_gradient, single_image_gradient
from src.attacks.metrics import compute_psnr, compute_ssim, to_numpy_image
from src.crypto.pairwise_masking import SecAggMasker, dequantize_from_uint64
from src.ml.datasets.medmnist_loader import MedMNISTDatasetManager
from src.ml.models.toy_cnn import ToyCNN
from src.ml.secure_fl_driver import _commit
from src.ml.tv2_config import DatasetConfig

OUT_DIR = PROJECT_ROOT / "evidence" / "d6_privacy_attacks"


def summarise(rows):
    s = [r["ssim"] for r in rows]
    p = [r["psnr"] for r in rows]
    return {
        "n": len(rows),
        "ssim_mean": round(st.mean(s), 4), "ssim_std": round(st.pstdev(s), 4),
        "ssim_min": round(min(s), 4), "ssim_max": round(max(s), 4),
        "psnr_mean": round(st.mean(p), 2), "psnr_std": round(st.pstdev(p), 2),
        "label_accuracy": round(sum(r["label_ok"] for r in rows) / len(rows), 4),
        "duration_s_mean": round(st.mean(r["duration_s"] for r in rows), 2),
    }


def attack(model, target, cfg, image, label, seed):
    res = invert_gradient(model, target, cfg, seed=seed)
    return res["image"], {
        "ssim": compute_ssim(image, res["image"]),
        "psnr": compute_psnr(image, res["image"]),
        "label_ok": res["recovered_label"] == label,
        "duration_s": res["duration_s"],
        "seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    m = MedMNISTDatasetManager()
    m.download_and_load()
    test = m.test_dataset
    labels = np.asarray(test.labels).reshape(-1)
    idx = list(np.where(labels == 0)[0][: args.images // 2]) + list(np.where(labels == 1)[0][: args.images - args.images // 2])
    samples = [(int(i), test[int(i)][0], int(labels[i])) for i in idx]

    torch.manual_seed(DatasetConfig.DEFAULT_SEED)  # same initial model as the golden-scenario driver
    model_init = ToyCNN()
    trained_path = PROJECT_ROOT / "models" / "scenarios" / "scenario1.npy"
    model_trained = None
    if trained_path.exists():
        model_trained = ToyCNN()
        model_trained.set_flattened_parameters(torch.from_numpy(np.load(trained_path)))

    results, figure = {}, {}

    def run(case, model, cfg, target_fn, seeds):
        rows = []
        for (i, x, y) in samples:
            for s in seeds:
                img, r = attack(model, target_fn(model, x, y), cfg, x, y, s)
                r["test_index"] = i
                rows.append(r)
                if s == seeds[0]:
                    figure.setdefault(case, []).append(img)
            print(f"  {case} img {i}: ssim={rows[-1]['ssim']:.3f}", flush=True)
        results[case] = {"summary": summarise(rows), "runs": rows}
        print(case, results[case]["summary"], flush=True)

    plain = lambda model, x, y: single_image_gradient(model, x, y)
    seeds = list(range(args.seeds))
    run("A_plain_init_DLG", model_init, DLG_ZHU, plain, seeds)
    run("A_plain_init_InvertingGradients", model_init, INVERTING_GRADIENTS, plain, seeds)
    if model_trained is not None:
        run("B_plain_trained_DLG", model_trained, DLG_ZHU, plain, [0])
        run("B_plain_trained_InvertingGradients", model_trained, INVERTING_GRADIENTS, plain, [0])

    # C: masked upload of hospital 1 (cohort of 3, fresh keys per image)
    def masked(model, x, y):
        maskers = {i: SecAggMasker(client_idx=i) for i in (1, 2, 3)}
        pks = {i: mk.pk_bytes for i, mk in maskers.items()}
        for mk in maskers.values():
            mk.establish_pairwise_seeds(pks)
        g = single_image_gradient(model, x, y).numpy().astype(np.float32)
        y_i = maskers[1].compute_masked_vector(g, [1, 2, 3])
        for mk in maskers.values():
            mk.zeroize()
        return torch.from_numpy(dequantize_from_uint64(y_i).astype(np.float32))
    run("C_secagg_masked_upload_InvertingGradients", model_init, INVERTING_GRADIENTS, masked, [0])

    # D: what SecAgg+ legitimately reveals: sum of 3 hospitals' single-image gradients
    others = [test[int(j)][0] for j in np.where(labels == 1)[0][-2:]]
    def aggregate(model, x, y):
        return (single_image_gradient(model, x, y)
                + single_image_gradient(model, others[0], 1) + single_image_gradient(model, others[1], 1))
    run("D_secagg_aggregate_of_3_InvertingGradients", model_init, INVERTING_GRADIENTS, aggregate, [0])

    # Figure: rows = original + each case, columns = images
    order = ["original"] + list(figure)
    tiles = [[to_numpy_image(x) for (_, x, _) in samples]] + [[to_numpy_image(t) for t in figure[c]] for c in figure]
    grid = np.vstack([np.hstack([np.pad(t, 1, constant_values=1.0) for t in row]) for row in tiles])
    fig_path = OUT_DIR / "dlg_medmnist" / "tv2_dlg_study_grid.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((grid * 255).astype(np.uint8)).resize((grid.shape[1] * 6, grid.shape[0] * 6), Image.NEAREST).save(fig_path)

    report = {
        "corpus": "D6_privacy_attacks",
        "event": "Gradient_Inversion_Study_B1",
        "data_source": "real",
        "commit_hash": _commit(),
        "images": {"split": "test", "indices": [i for i, _, _ in samples], "labels": [y for *_, y in samples]},
        "models": {"init": "ToyCNN seed 42 (round 0 of the evaluation scenarios)",
                   "trained": str(trained_path.relative_to(PROJECT_ROOT)) if model_trained else None},
        "attacks": {"DLG": DLG_ZHU.__dict__, "InvertingGradients": INVERTING_GRADIENTS.__dict__},
        "metric_note": "SSIM/PSNR on [0,1] pixels after inverting Normalize(0.5,0.5); reconstructions clipped to [0,1]",
        "figure": str(fig_path.relative_to(PROJECT_ROOT)),
        "figure_rows": order,
        "summary": {k: v["summary"] for k, v in results.items()},
        "runs": {k: v["runs"] for k, v in results.items()},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    out = OUT_DIR / "tv2_dlg_study.json"
    out.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"-> {out.relative_to(PROJECT_ROOT)}, {fig_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
