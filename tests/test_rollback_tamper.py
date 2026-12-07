"""Every tamper / rollback attack against the hospital verifier must be blocked (DoD #4)."""

from src.attacks.rollback_tamper_attack import run_attacks


def test_all_tamper_and_rollback_attacks_blocked(tmp_path):
    rep = run_attacks(tmp_path)
    assert rep["hospital_version_after_honest_history"] == 3
    assert rep["total"] == 9
    not_blocked = [a["attack"] for a in rep["attacks"] if not a["blocked"]]
    assert not_blocked == []
