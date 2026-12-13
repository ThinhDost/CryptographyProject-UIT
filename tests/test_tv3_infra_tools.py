"""Unit tests for TV3 infrastructure tools: Dockerfile CPU guard, corpus_audit, demo_tv3_all, and package_submission."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

from src.infra.corpus_audit import audit_evidence_tree, write_index_atomic
from src.infra.demo_tv3_all import run_tv3_demo
from src.infra.package_submission import build_submission_zip


def test_dockerfile_enforces_cpu_only_pytorch():
    dockerfile = Path("docker/Dockerfile").read_text(encoding="utf-8")
    assert "--index-url https://download.pytorch.org/whl/cpu" in dockerfile
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in dockerfile
    assert "torch.version.cuda is None" in dockerfile


def test_compose_tv3_avoids_parallel_shared_image_build_race():
    for rel in ("docker/compose.tv3.yml", "docker/compose.flower.yml"):
        compose_text = Path(rel).read_text(encoding="utf-8")
        assert compose_text.count("dockerfile: docker/Dockerfile") == 1
        assert "pull_policy: never" in compose_text


def test_corpus_audit_validates_real_synthetic_null_and_nan(tmp_path):
    ev = tmp_path / "evidence"
    (ev / "d1_participants").mkdir(parents=True)
    (ev / "d3_secagg").mkdir(parents=True)
    (ev / "d7_robustness_poisoning").mkdir(parents=True)

    (ev / "d1_participants" / "round_001.json").write_text(
        json.dumps({"round_id": 1, "samples": 2400}), encoding="utf-8"
    )
    (ev / "d3_secagg" / "synthetic.json").write_text(
        json.dumps([{"round_id": 2, "input_source": "synthetic_sparse_vectors", "note": None}]),
        encoding="utf-8",
    )
    (ev / "d7_robustness_poisoning" / "bad_nan.json").write_text(
        '[{"round_id": 3, "asr": NaN}]', encoding="utf-8"
    )

    report = audit_evidence_tree(ev, repo_root=tmp_path)
    assert report["audit_passed"] is False
    assert report["corpora"]["D1"]["status"] == "REAL_PRESENT"
    assert report["corpora"]["D3"]["status"] == "SYNTHETIC_ONLY"
    assert report["corpora"]["D7"]["status"] == "INVALID"
    assert "d7_robustness_poisoning/bad_nan.json" in report["summary"]["invalid_files"]
    assert "d3_secagg/synthetic.json" in report["summary"]["files_with_null_fields"]

    # Removing the invalid NaN file should make the audit pass and persist atomically.
    (ev / "d7_robustness_poisoning" / "bad_nan.json").unlink()
    clean_report = audit_evidence_tree(ev, repo_root=tmp_path)
    assert clean_report["audit_passed"] is True
    out = write_index_atomic(clean_report, ev / "INDEX.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["audit_passed"] is True
    assert loaded["summary"]["total_json_files"] == 2


def test_demo_tv3_all_executes_all_controls_and_persists_evidence(tmp_path):
    run_dir = tmp_path / "tv3-demo-run"
    summary = run_tv3_demo(run_dir)

    assert summary["f5_l2_clipping"]["passed"] is True
    assert summary["f10_aggregate_norm"]["rejected_at_2_nodes"] is True
    assert summary["f10_aggregate_norm"]["admitted_at_3_nodes"] is True
    assert summary["f12_validation_gate"]["clean_candidate_admitted"] is True
    assert summary["f12_validation_gate"]["backdoor_candidate_rejected"] is True
    pqc = summary["pqc_mldsa65_provenance"]
    assert pqc["manifest_verified"] is True
    assert pqc["manifest_tamper_blocked"] is True
    assert pqc["rollback_replay_blocked"] is True
    assert pqc["checkpoint_tamper_blocked"] is True
    assert pqc["secret_key_zeroized"] is True

    assert (run_dir / "tv3_demo_summary.json").is_file()
    assert (run_dir / "evidence" / "d3_secagg" / "corpus_d3_secagg.json").is_file()
    assert (run_dir / "admit" / "evidence" / "d7_robustness_poisoning" / "corpus_d7_robustness_poisoning.json").is_file()
    assert (run_dir / "admit" / "evidence" / "d8_pqc_provenance" / "corpus_d8_pqc_provenance.json").is_file()
    assert (run_dir / "admit" / "release" / "release.json").is_file()
    assert not (run_dir / "reject" / "release").exists()


def test_package_submission_excludes_secrets_and_local_artifacts(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src" / "pqc").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "team-hub").mkdir(parents=True)
    (repo / ".venv" / "Scripts").mkdir(parents=True)
    (repo / "output").mkdir(parents=True)

    # Allowed files
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    (repo / "src" / "pqc" / "mldsa_signer.py").write_text("# ok\n", encoding="utf-8")
    (repo / "tests" / "test_ok.py").write_text("def test_x(): assert True\n", encoding="utf-8")

    # Forbidden files (secrets, local state, scratch scripts)
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (repo / "src" / "pqc" / "signing.key").write_bytes(b"SECRET_KEY")
    (repo / "src" / "pqc" / "leaked.pem").write_text("PRIVATE KEY", encoding="utf-8")
    (repo / "src" / "state.sqlite").write_bytes(b"sqlite")
    (repo / "tests" / "exampleL2.py").write_text("print('scratch')\n", encoding="utf-8")
    (repo / "team-hub" / "token.txt").write_text("ghp_xxx", encoding="utf-8")
    (repo / ".venv" / "Scripts" / "python.exe").write_bytes(b"bin")
    (repo / "output" / "draft.pdf").write_bytes(b"pdf")

    out_zip = tmp_path / "submission.zip"
    stats = build_submission_zip(repo, out_zip)
    assert stats["file_count"] == 3

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
    assert names == {"README.md", "src/pqc/mldsa_signer.py", "tests/test_ok.py"}
