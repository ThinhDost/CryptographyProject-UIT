"""
Regenerates every figure of report chapters 4-5 from the evidence corpora (no hand-typed numbers).

    python docs/report/make_figures.py
Outputs PNG (300 dpi) + PDF into docs/report/figures/.
"""

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "evidence"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Reference categorical palette (slots 1-3, fixed order) + text/grid inks, light surface
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "legend.frameon": False, "savefig.facecolor": SURFACE,
})


def load(rel):
    return json.loads((EV / rel).read_text(encoding="utf-8"))


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def partition_counts():
    """Class counts per hospital, taken from the loader (deterministic, seed 42)."""
    import sys
    sys.path.insert(0, str(ROOT))
    from src.ml.datasets.medmnist_loader import HospitalCohortManager, MedMNISTDatasetManager
    m = MedMNISTDatasetManager()
    m.download_and_load()
    c = HospitalCohortManager(m)
    c.partition_cohort()
    names = {"hospital_bach_mai": "Bạch Mai", "hospital_cho_ray": "Chợ Rẫy", "hospital_hue": "TW Huế"}
    return [(names[h], p.class_counts.get(0, 0), p.class_counts.get(1, 0)) for h, p in c.partitions.items()]


def figure_partition():
    rows = partition_counts()
    fig, ax = plt.subplots(figsize=(6.2, 2.2))
    labels = [r[0] for r in rows][::-1]
    normal = [r[1] for r in rows][::-1]
    pneu = [r[2] for r in rows][::-1]
    ax.barh(labels, normal, color=BLUE, height=0.55, label="Bình thường (0)", edgecolor=SURFACE, linewidth=1)
    ax.barh(labels, pneu, left=normal, color=ORANGE, height=0.55, label="Viêm phổi (1)", edgecolor=SURFACE, linewidth=1)
    for y, (n, p) in enumerate(zip(normal, pneu)):
        ax.text(n + p + 25, y, f"{n + p} ảnh  ({n} / {p})", va="center", color=INK, fontsize=8)
    ax.set_xlim(0, 2500)
    ax.set_xlabel("Số ảnh huấn luyện")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
    save(fig, "fig4_1_partition")


def figure_convergence():
    s1, s4 = load("ablation/tv2_scenario1.json"), load("ablation/tv2_scenario4.json")
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    r = [x["round_id"] for x in s1["rounds"]]
    ax.plot([0] + r, [s1["initial_test_clean_acc"]] + [x["test_clean_acc"] for x in s1["rounds"]],
            color=BLUE, lw=2, marker="o", ms=4, label="S1 Plain FL (= S2 SecAgg+)")
    acc4 = [s4["initial_test_clean_acc"]] + [x["test_clean_acc"] for x in s4["rounds"]]
    ax.plot([0] + r, acc4, color=ORANGE, lw=2, marker="o", ms=4, label="S4 kiến trúc đầy đủ")
    for x in s4["rounds"]:
        if x["decision"].startswith("REJECT"):
            ax.plot(x["round_id"], x["test_clean_acc"], marker="o", ms=9, mfc="none", mec=INK, mew=1)
            ax.annotate("từ chối " + x["decision"].replace("REJECT_", ""), (x["round_id"], x["test_clean_acc"]),
                        textcoords="offset points", xytext=(0, 9), ha="center", fontsize=7, color=INK2)
    ax.set_ylim(80, 90)
    ax.set_xlim(0.5, 10.5)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Vòng FL")
    ax.set_ylabel("Clean Acc trên test (%)")
    ax.text(1.25, 80.4, "vòng 0: 37,5% (ngoài khung)", fontsize=7, color=INK2)
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "fig4_2_convergence")


def figure_scenarios():
    names = ["S1 Plain FL", "S2 SecAgg+\n+ rớt mạng", "S3 Backdoor\nkhông phòng vệ", "S4 Kiến trúc\nđầy đủ"]
    data = [load(f"ablation/tv2_scenario{i}.json") for i in (1, 2, 3, 4)]
    clean = [d["final_test_clean_acc"] for d in data]
    asr = [d["final_test_asr"] for d in data]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    xs = range(len(names))
    w = 0.36
    b1 = ax.bar([x - w / 2 - 0.01 for x in xs], clean, w, color=BLUE, label="Clean Acc (%)")
    b2 = ax.bar([x + w / 2 + 0.01 for x in xs], asr, w, color=ORANGE, label="ASR backdoor (%)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}",
                    ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(list(xs), names, fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("%")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    save(fig, "fig5_3_scenarios")


def figure_gamma():
    rows = [r for r in load("ablation/tv2_gamma_sweep.json")["rows"] if r["scenario"] == 4]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    xs = list(range(len(rows)))
    vals = [r["aggregate_norm"] for r in rows]
    ax.bar(xs, vals, 0.5, color=BLUE)
    ax.set_xticks(xs, [f"{r['gamma']:g}" for r in rows])
    bound = rows[0]["norm_bound"]
    ax.axhline(bound, color=INK, lw=1, ls="--")
    ax.text(-0.35, 33, f"- - -  cận F10 = |U|·C = {bound:g}", ha="left", fontsize=8, color=INK)
    for x, r in zip(xs, rows):
        verdict = "F10: lọt → F12: REJECT" if r["F10_passed"] else "F10: CHẶN"
        y = max(r["aggregate_norm"], bound) + 1.0
        ax.text(x, y, f"{r['aggregate_norm']:.1f}\n{verdict}", ha="center", fontsize=7.5, color=INK)
    ax.set_ylim(0, 36)
    ax.set_xlabel("Hệ số khuếch đại γ của TW Huế")
    ax.set_ylabel("‖ΣΔ‖₂ vòng tấn công")
    ax.grid(axis="x", visible=False)
    save(fig, "fig5_4_gamma")


def figure_dlg_bars():
    s = load("d6_privacy_attacks/tv2_dlg_study.json")["summary"]
    order = [
        ("A_plain_init_DLG", "Gradient thô, vòng 0\nDLG (Zhu)"),
        ("A_plain_init_InvertingGradients", "Gradient thô, vòng 0\nInverting Gradients"),
        ("B_plain_trained_DLG", "Gradient thô, đã huấn luyện\nDLG (Zhu)"),
        ("B_plain_trained_InvertingGradients", "Gradient thô, đã huấn luyện\nInverting Gradients"),
        ("D_secagg_aggregate_of_3_InvertingGradients", "Tổng 3 bệnh viện (SecAgg+)\nInverting Gradients"),
        ("C_secagg_masked_upload_InvertingGradients", "y_i đã che (SecAgg+)\nInverting Gradients"),
    ]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    labels = [o[1] for o in order][::-1]
    means = [s[o[0]]["ssim_mean"] for o in order][::-1]
    stds = [s[o[0]]["ssim_std"] for o in order][::-1]
    lower = [min(sd, max(mu, 0.0)) for mu, sd in zip(means, stds)]  # SSIM std is clipped at 0 for display
    upper = [min(sd, 1.0 - mu) for mu, sd in zip(means, stds)]
    ax.barh(labels, means, 0.55, xerr=[lower, upper], color=BLUE, error_kw={"ecolor": INK2, "lw": 1, "capsize": 2})
    for y, mu in enumerate(means):
        ax.text(1.17, y, f"{mu:.3f}", va="center", ha="right", fontsize=7.5, color=INK)
    ax.axvline(0.85, color=INK, lw=1, ls="--")
    ax.text(0.84, len(labels) - 0.45, "mục tiêu SSIM ≥ 0,85", fontsize=7, color=INK, ha="right")
    ax.axvline(0.08, color=INK2, lw=1, ls=":")
    ax.text(0.09, 5.45, "0,08", fontsize=7, color=INK2)
    ax.set_xlim(-0.05, 1.18)
    ax.set_xlabel("SSIM trung bình ± độ lệch chuẩn (ảnh test, B = 1)")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.grid(axis="y", visible=False)
    save(fig, "fig5_1_dlg_ssim")


def copy_dlg_grid():
    src = EV / "d6_privacy_attacks" / "dlg_medmnist" / "tv2_dlg_study_grid.png"
    shutil.copy(src, OUT / "fig5_2_dlg_grid.png")


if __name__ == "__main__":
    figure_partition()
    figure_convergence()
    figure_scenarios()
    figure_gamma()
    figure_dlg_bars()
    copy_dlg_grid()
    print("figures ->", OUT)
