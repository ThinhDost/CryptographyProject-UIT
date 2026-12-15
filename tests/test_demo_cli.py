"""End-to-end tests for the TV3 `sfl` interactive Demo CLI (`src/infra/demo_cli.py`)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.infra.demo_cli import MENU_PRESETS, build_parser, main


@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["inspect-image", "--help"],
        ["privacy", "--help"],
        ["secagg", "--help"],
        ["defense", "--help"],
        ["pqc", "--help"],
        ["train-round", "--help"],
        ["docker", "--help"],
        ["show", "--help"],
        ["audit", "--help"],
    ],
)
def test_cli_help_exits_cleanly(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "usage:" in captured.out.lower()


def test_cli_inspect_image_with_trigger(tmp_path):
    out = tmp_path / "inspect"
    rc = main(["inspect-image", "--index", "0", "--split", "heldout", "--trigger", "--out-dir", str(out)])
    assert rc == 0
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["true_label"] == 1
    assert len(result["predictions"]) == 2
    # On Pneumonia ca #0 with trigger, unprotected model is fooled (0) while defended model stays right (1).
    trig_pred = result["predictions"][1]
    assert trig_pred["unprotected_backdoor_model"]["pred"] == 0
    assert trig_pred["defended_full_model"]["pred"] == 1
    assert (out / "inspect_image.png").is_file()


def test_cli_privacy_compare_masks_and_saves_png(tmp_path):
    out = tmp_path / "privacy"
    rc = main([
        "privacy", "--index", "5", "--mode", "compare",
        "--attack", "inverting", "--iterations", "15", "--out-dir", str(out),
    ])
    assert rc == 0
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["mask_stats"]["pairwise_cancellation_max_error"] < 1e-6
    assert len(result["results"]) == 2
    assert (out / "privacy_comparison.png").is_file()


def test_cli_secagg_after_and_before_upload_dropout(tmp_path):
    out_ok = tmp_path / "sa_after"
    assert main(["secagg", "--dropout", "after-upload", "--out-dir", str(out_ok)]) == 0
    r_ok = json.loads((out_ok / "result.json").read_text(encoding="utf-8"))
    assert r_ok["success"] is True
    assert r_ok["decode_error_max_abs"] < 1e-6

    out_fail = tmp_path / "sa_before"
    assert main(["secagg", "--dropout", "before-upload", "--out-dir", str(out_fail)]) == 0
    r_fail = json.loads((out_fail / "result.json").read_text(encoding="utf-8"))
    assert r_fail["success"] is False


def test_cli_defense_and_pqc_controls(tmp_path):
    out_def = tmp_path / "defense"
    assert main(["defense", "--gamma", "10", "--probe-norm", "3.5", "--out-dir", str(out_def)]) == 0
    r_def = json.loads((out_def / "result.json").read_text(encoding="utf-8"))
    assert r_def["f5"]["clipped_norm"] <= 1.5
    assert r_def["f10"]["ok_at_2"] is False
    assert r_def["f10"]["ok_at_3"] is True
    decisions = {item["candidate"]: item["decision"] for item in r_def["f12"]}
    assert decisions["scenario4.npy"] == "ADMIT"
    assert decisions["scenario3.npy"] == "REJECT"

    out_pqc = tmp_path / "pqc"
    assert main(["pqc", "--attack", "rollback", "--out-dir", str(out_pqc)]) == 0
    r_pqc = json.loads((out_pqc / "result.json").read_text(encoding="utf-8"))
    assert r_pqc["fips204"]["secret_key_zeroized"] is True
    assert all(a["blocked"] for a in r_pqc["attacks"])


def test_cli_train_round_real_pneumoniamnist(tmp_path):
    out_tr = tmp_path / "train"
    rc = main([
        "train-round", "--rounds", "1", "--epochs", "1",
        "--attack", "--gamma", "10", "--full-defense", "--out-dir", str(out_tr),
    ])
    assert rc == 0
    r_tr = json.loads((out_tr / "result.json").read_text(encoding="utf-8"))
    assert len(r_tr["rounds"]) == 1
    rd = r_tr["rounds"][0]
    assert rd["decision"] in ("REJECT_F10", "REJECT_F12")
    assert rd["test_clean_acc"] > 80.0
    assert rd["test_asr"] < 5.0


def test_cli_bare_menu_and_presets_parse(capsys):
    # Non-TTY invocation of bare `sfl` and `sfl menu` must render dashboard and exit 0.
    assert main([]) == 0
    out_bare = capsys.readouterr().out
    assert "SECURE FEDERATED LEARNING CLI" in out_bare
    assert "Kịch bản Demo" in out_bare

    assert main(["menu"]) == 0
    out_menu = capsys.readouterr().out
    assert "SECURE FEDERATED LEARNING CLI" in out_menu

    # Every interactive menu preset must parse cleanly without unrecognized flags.
    parser = build_parser()
    for num, _label, _scope, argv in MENU_PRESETS:
        parsed = parser.parse_args(argv)
        assert getattr(parsed, "func", None) is not None, f"Preset #{num} missing handler"

