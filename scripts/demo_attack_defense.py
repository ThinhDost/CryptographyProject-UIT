"""
TV2-05: Live demo of the 4 golden scenes (<= 5 minutes, CPU, offline).

    python scripts/demo_attack_defense.py --all            # replay measured evidence (seconds)
    python scripts/demo_attack_defense.py --scenario 1 2   # selected scenes
    python scripts/demo_attack_defense.py --all --live     # recompute the fast parts live (~1-2 min)

Default mode reads the evidence produced by
  scripts/run_golden_scenarios.py, scripts/run_dlg_study.py, scripts/run_gamma_sweep.py,
  python -m src.attacks.rollback_tamper_attack
so every number on screen points to a JSON file with a commit hash. --live re-runs a
single-image inversion (plain and masked) and the tamper/rollback attacks in front of the jury.
Each run writes a summary to evidence/ablation/tv2_demo_run_<timestamp>.json.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EV = PROJECT_ROOT / "evidence"
FILES = {
    1: EV / "ablation" / "tv2_scenario1.json",
    2: EV / "ablation" / "tv2_scenario2.json",
    3: EV / "ablation" / "tv2_scenario3.json",
    4: EV / "ablation" / "tv2_scenario4.json",
    "dlg": EV / "d6_privacy_attacks" / "tv2_dlg_study.json",
    "sweep": EV / "ablation" / "tv2_gamma_sweep.json",
    "pqc": EV / "d8_pqc_provenance" / "tv2_tamper_rollback_attacks.json",
}


def load(key):
    path = FILES[key]
    if not path.exists():
        raise SystemExit(f"Missing evidence {path.relative_to(PROJECT_ROOT)} - run the experiment scripts first")
    return json.loads(path.read_text(encoding="utf-8"))


def banner(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def table(rows, headers):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*("-" * w for w in widths)))
    for r in rows:
        print(fmt.format(*r))


def live_inversion(masked: bool):
    import numpy as np
    import torch
    from src.attacks.gradient_inversion import INVERTING_GRADIENTS, invert_gradient, single_image_gradient
    from src.attacks.metrics import compute_psnr, compute_ssim
    from src.ml.datasets.medmnist_loader import MedMNISTDatasetManager
    from src.ml.models.toy_cnn import ToyCNN
    m = MedMNISTDatasetManager()
    m.download_and_load()
    x, y = m.test_dataset[5]
    y = int(np.asarray(y).reshape(-1)[0])
    torch.manual_seed(42)
    model = ToyCNN()
    g = single_image_gradient(model, x, y)
    if masked:
        from src.crypto.pairwise_masking import SecAggMasker, dequantize_from_uint64
        ms = {i: SecAggMasker(client_idx=i) for i in (1, 2, 3)}
        pks = {i: k.pk_bytes for i, k in ms.items()}
        for k in ms.values():
            k.establish_pairwise_seeds(pks)
        y_1 = ms[1].compute_masked_vector(g.numpy(), [1, 2, 3])
        g = torch.from_numpy(dequantize_from_uint64(y_1).astype(np.float32))
    t = time.perf_counter()
    r = invert_gradient(model, g, INVERTING_GRADIENTS, seed=0)
    return {"ssim": round(compute_ssim(x, r["image"]), 4), "psnr_db": round(compute_psnr(x, r["image"]), 2),
            "label_ok": r["recovered_label"] == y, "seconds": round(time.perf_counter() - t, 1)}


def scene1(live):
    banner("MÀN 1 - Plain FedAvg: server tò mò dựng lại ảnh X-quang từ gradient (DLG)")
    s1, dlg = load(1), load("dlg")["summary"]
    print(f"Plain FL 10 vòng: Clean Acc {s1['final_test_clean_acc']}% (test 624 ảnh chưa từng huấn luyện)")
    rows = [(k.replace("_", " "), v["ssim_mean"], v["ssim_std"], v["psnr_mean"], f"{v['label_accuracy']:.0%}", v["n"])
            for k, v in dlg.items() if k.startswith(("A_", "B_"))]
    table(rows, ["Tấn công (B=1)", "SSIM tb", "SSIM std", "PSNR dB", "Nhãn đúng", "Số lần"])
    print(f"Ảnh đối chứng: {load('dlg')['figure']}")
    out = {"clean_acc": s1["final_test_clean_acc"], "dlg": dlg}
    if live:
        out["live_inversion"] = live_inversion(masked=False)
        print(f"[LIVE] Inverting Gradients trên 1 ảnh: {out['live_inversion']}")
    return out


def scene2(live):
    banner("MÀN 2 - Bật SecAgg+: server chỉ thấy y_i; TW Huế rớt mạng sau khi upload")
    s2, dlg = load(2), load("dlg")["summary"]
    last = s2["rounds"][-1]
    d3 = last["D3"]
    print(f"Vòng {last['round_id']}: dropped={d3['dropped_clients']} contributors={d3['contributing_clients']} "
          f"sai số giải mã={d3['decode_error_max_abs']:.2e} unmask={d3['unmask_duration_ms']:.1f} ms -> {last['decision']}")
    print(f"Clean Acc sau 10 vòng: {s2['final_test_clean_acc']}% (bằng Plain FL: mặt nạ triệt tiêu hoàn toàn)")
    rows = [(k.replace("_", " "), v["ssim_mean"], v["psnr_mean"]) for k, v in dlg.items() if k.startswith(("C_", "D_"))]
    table(rows, ["Server tấn công lên", "SSIM tb", "PSNR dB"])
    out = {"clean_acc": s2["final_test_clean_acc"], "dropout_round": last["round_id"], "decode_error": d3["decode_error_max_abs"]}
    if live:
        out["live_inversion_masked"] = live_inversion(masked=True)
        print(f"[LIVE] Inverting Gradients trên y_i: {out['live_inversion_masked']}")
    return out


def scene3(live):
    banner("MÀN 3 - TW Huế cấy Backdoor (trigger 3x3, gamma=10) khi SecAgg+ bật, KHÔNG phòng vệ")
    s3 = load(3)
    pre, last = s3["rounds"][-2], s3["rounds"][-1]
    table([("trước tấn công (vòng 9)", pre["test_clean_acc"], pre["test_asr"]),
           ("sau tấn công (vòng 10)", last["test_clean_acc"], last["test_asr"])],
          ["Mô hình toàn cục", "Clean Acc %", "ASR %"])
    print(f"Chuẩn cập nhật của Huế: {last['update_norms']['hospital_hue']['sent']} (bệnh viện trung thực ~0,5) - "
          "server mù vì chỉ thấy y_i, mô hình bị cài cửa sau.")
    return {"pre": [pre["test_clean_acc"], pre["test_asr"]], "post": [last["test_clean_acc"], last["test_asr"]]}


def scene4(live):
    banner("MÀN 4 - Phòng vệ đa tầng F5 + F10 + F12 và ML-DSA-65 (F2/F3/F13)")
    s4, sweep, pqc = load(4), load("sweep"), None
    last = s4["rounds"][-1]
    d3 = last.get("D3", {})
    print(f"Vòng tấn công: ||tổng|| = {d3.get('aggregate_norm', 0):.2f} > cận {d3.get('norm_bound')} -> {last['decision']}; "
          f"mô hình & version giữ nguyên (v{last['version_monotonic']})")
    print(f"Kết quả cuối: Clean Acc {s4['final_test_clean_acc']}%, ASR {s4['final_test_asr']}% | "
          f"từ chối: F10={s4['rejections']['F10']} F12={s4['rejections']['F12']}")
    rows = [(r["gamma"], r["attacker_update_norm"], "lọt" if r["F10_passed"] else "CHẶN",
             r["F12_decision"] or "-", r["final_test_asr"]) for r in sweep["rows"] if r["scenario"] == 4]
    table(rows, ["gamma", "||Δ Huế||", "F10", "F12", "ASR cuối %"])
    if live:
        from src.attacks.rollback_tamper_attack import run_attacks
        pqc = run_attacks()
        print("[LIVE] tấn công sửa đổi / quay lùi phiên bản:")
    else:
        pqc = load("pqc")
    for a in pqc["attacks"]:
        print(f"  {'CHẶN' if a['blocked'] else 'LỌT!':5} {a['attack']}: {a['description']}")
    print(f"=> {pqc['blocked']}/{pqc['total']} bị chặn")
    return {"clean_acc": s4["final_test_clean_acc"], "asr": s4["final_test_asr"],
            "rejections": s4["rejections"], "pqc_blocked": f"{pqc['blocked']}/{pqc['total']}"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--scenario", type=int, nargs="+", choices=[1, 2, 3, 4])
    p.add_argument("--all", action="store_true")
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    scenes = [1, 2, 3, 4] if args.all or not args.scenario else args.scenario
    t0 = time.perf_counter()
    out = {}
    for s in scenes:
        out[f"scene{s}"] = {1: scene1, 2: scene2, 3: scene3, 4: scene4}[s](args.live)
    elapsed = round(time.perf_counter() - t0, 1)
    banner(f"Hoàn tất {len(scenes)} màn trong {elapsed} s")
    rec = {"event": "TV2_Live_Demo_Run", "live": args.live, "scenes": out, "elapsed_s": elapsed,
           "evidence_files": {str(k): str(v.relative_to(PROJECT_ROOT)) for k, v in FILES.items()},
           "timestamp": datetime.now(timezone.utc).isoformat()}
    path = EV / "ablation" / f"tv2_demo_run_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Tóm tắt -> {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
