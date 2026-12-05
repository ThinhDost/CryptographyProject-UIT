"""Run a synthetic TV3 clipping demo and save its results to a local D7 file."""

from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from src.common.config import L2_NORM_CLIPPING_BOUND
from src.infra.corpus_recorder import CorpusRecorder
from src.robustness.l2_clipping import clip_l2


def main() -> None:
    delta = np.array([3.0, 4.0], dtype=np.float32)
    clipped = clip_l2(delta)
    before = float(np.linalg.norm(delta.astype(np.float64)))
    after = float(np.linalg.norm(clipped.astype(np.float64)))

    # Isolate each run so repeat demos keep their own evidence.
    demo_dir = Path("checkpoint") / "tv3_demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    recorder = CorpusRecorder(mkdtemp(prefix="run-", dir=demo_dir))
    evidence_path = recorder.record_entry("D7", {
        "event": "F5_Clipping_Demo",
        "input_source": "synthetic_vector",
        "clipping_bound": L2_NORM_CLIPPING_BOUND,
        "delta_before": delta.tolist(),
        "delta_after": clipped.tolist(),
        "update_norm_before": before,
        "update_norm_after": after,
    })

    print(f"Input       [{delta[0]:.2f}, {delta[1]:.2f}] | L2 = {before:.2f}")
    print(f"After F5    [{clipped[0]:.2f}, {clipped[1]:.2f}] | L2 = {after:.2f}")
    print(f"D7 evidence {evidence_path}")


if __name__ == "__main__":
    main()
