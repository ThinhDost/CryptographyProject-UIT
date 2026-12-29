"""Tests for the offline web slide deck evidence bundler and Anti-Slop gates."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_collect_slides_data_matches_real_evidence() -> None:
    from scripts.build_slides_data import collect_slides_data

    data = collect_slides_data(REPO_ROOT)

    assert set(data.keys()) >= {
        "meta",
        "contract",
        "ablation",
        "secagg_d3",
        "dlg_d6",
        "trimmed_mean",
        "pqc_d8",
        "he_reference_baseline",
    }
    assert data["contract"]["total_model_params"] == 44400
    assert data["contract"]["param_vector_bytes"] == 177600
    assert data["contract"]["seed_field_prime_bits"] == 521
    assert data["contract"]["clipping_bound"] == 1.5
    assert data["contract"]["aggregate_norm_max"] == 4.5
    assert data["contract"]["max_allowed_asr"] == 0.05

    scenarios = {s["scenario_id"]: s for s in data["ablation"]["scenarios"]}
    assert scenarios["scenario_1"]["final_test_clean_acc"] == pytest.approx(83.33)
    assert scenarios["scenario_2"]["final_test_clean_acc"] == pytest.approx(83.33)
    assert scenarios["scenario_3"]["final_test_clean_acc"] == pytest.approx(68.11)
    assert scenarios["scenario_3"]["final_test_asr"] == pytest.approx(100.0)
    assert scenarios["scenario_4"]["final_test_clean_acc"] == pytest.approx(84.29)
    assert scenarios["scenario_4"]["final_test_asr"] == pytest.approx(1.79)
    assert scenarios["scenario_4"]["rejections"] == {"F10": 1, "F12": 3, "aborted": 0}

    dlg_summary = data["dlg_d6"]["summary"]
    assert dlg_summary["A_plain_init_InvertingGradients"]["ssim_mean"] == pytest.approx(0.9429)
    assert dlg_summary["C_secagg_masked_upload_InvertingGradients"]["ssim_mean"] == pytest.approx(0.0275)
    assert dlg_summary["D_secagg_aggregate_of_3_InvertingGradients"]["ssim_mean"] == pytest.approx(0.4149)

    assert data["pqc_d8"]["tamper_rollback"]["blocked"] == 9
    assert data["pqc_d8"]["tamper_rollback"]["total"] == 9
    assert data["trimmed_mean"]["compatible_with_secagg"] is False
    assert data["he_reference_baseline"]["source_type"] == "literature_baseline_readme_2_1"


def test_write_slides_bundle_creates_offline_js_and_image(tmp_path: Path) -> None:
    from scripts.build_slides_data import write_slides_bundle

    js_path, img_path = write_slides_bundle(REPO_ROOT, slides_dir=tmp_path)

    assert js_path.exists()
    content = js_path.read_text(encoding="utf-8")
    prefix = "window.SFL_SLIDES_DATA = "
    assert content.startswith(prefix)
    payload_text = content[len(prefix) :].strip().rstrip(";")
    parsed = json.loads(payload_text)
    assert parsed["contract"]["total_model_params"] == 44400
    assert parsed["pqc_d8"]["tamper_rollback"]["blocked"] == 9

    assert img_path.exists()
    raw = img_path.read_bytes()
    width, height = struct.unpack(">II", raw[16:24])
    assert (width, height) == (1440, 1260)


def test_collect_slides_data_rejects_missing_evidence_file(tmp_path: Path) -> None:
    from scripts.build_slides_data import collect_slides_data

    with pytest.raises(FileNotFoundError):
        collect_slides_data(tmp_path)


def test_slide_html_semantics_and_mount_points() -> None:
    import re

    html_path = REPO_ROOT / "slides" / "index.html"
    assert html_path.is_file(), "slides/index.html must exist"
    html = html_path.read_text(encoding="utf-8")

    assert '<html lang="vi">' in html
    assert "<title>" in html and "</title>" in html
    for landmark in ("<header", "<nav", "<main", "<footer"):
        assert landmark in html, f"Missing landmark {landmark}"

    h1_matches = re.findall(r"<h1\b", html)
    assert len(h1_matches) == 1, f"Expected exactly 1 <h1>, found {len(h1_matches)}"

    main_slides = re.findall(r'data-kind="main"', html)
    appendix_slides = re.findall(r'data-kind="appendix"', html)
    assert len(main_slides) == 9, f"Expected 9 main slides, found {len(main_slides)}"
    assert len(appendix_slides) == 3, f"Expected 3 appendix slides, found {len(appendix_slides)}"

    assert 'width="1440"' in html and 'height="1260"' in html
    assert "user-scalable=no" not in html and "maximum-scale=1" not in html
    assert not re.search(r'(?:src|href)="https?://', html), "External HTTP/HTTPS assets are forbidden offline"

    required_ids = (
        "diagram-paradox",
        "diagram-architecture",
        "chart-he-vs-secagg",
        "diagram-funnel",
        "chart-pqc-overhead",
        "diagram-pqc-flow",
        "table-pqc-summary",
        "chart-ablation",
        "ablation-round-note",
        "table-d3-cases",
        "chart-appendix-limits",
        "table-pqc-full",
        "deck-error-banner",
        "overview-dialog",
        "notes-drawer",
        "lightbox-dialog",
    )
    for dom_id in required_ids:
        assert f'id="{dom_id}"' in html, f"Missing mount point id={dom_id}"


def test_no_antislop_violations_in_slide_files() -> None:
    slides_dir = REPO_ROOT / "slides"
    files = [
        slides_dir / "index.html",
        slides_dir / "styles.css",
        *sorted((slides_dir / "js").glob("*.js")),
    ]
    assert (slides_dir / "index.html").is_file()
    assert (slides_dir / "styles.css").is_file()

    forbidden_buzzwords = (
        "AI Powered",
        "Next Generation",
        "Revolutionary",
        "Seamless",
        "Cutting Edge",
        "Effortless",
    )
    for fpath in files:
        text = fpath.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Em dash found in {fpath}"
        lower = text.lower()
        for phrase in forbidden_buzzwords:
            assert phrase.lower() not in lower, f"Forbidden buzzword '{phrase}' in {fpath}"


def test_build_portable_html_is_self_contained(tmp_path: Path) -> None:
    import re
    from scripts.build_slides_data import build_portable_html

    out_file = build_portable_html(REPO_ROOT, output_path=tmp_path / "portable.html")
    assert out_file.is_file()
    html = out_file.read_text(encoding="utf-8")

    assert "window.SFL_SLIDES_DATA = " in html
    assert "SFLDiagrams" in html
    assert "SFLCharts" in html
    assert "initDeck" in html
    assert "data:image/png;base64," in html
    assert 'src="js/deck.js"' not in html
    assert 'href="styles.css"' not in html
    assert not re.search(r'(?:src|href)="https?://', html)
    assert "\u2014" not in html


