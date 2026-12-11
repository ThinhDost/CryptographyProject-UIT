"""Checks for the retained real D3 corpus."""

import json
from pathlib import Path


def test_real_d3_corpus_contains_required_cases_and_current_seed_field():
    path = Path("evidence/d3_secagg/corpus_d3_secagg.json")
    records = json.loads(path.read_text(encoding="utf-8"))
    assert {record["case"] for record in records} == {
        "all_three_clients",
        "drop_before_upload",
        "drop_after_upload",
        "live_below_threshold",
    }
    assert all(record["data_source"] == "real" for record in records)
    assert all(record["performance_claim_allowed"] is False for record in records)
    assert all(int(record["prime_modulus"]) > 2**255 for record in records)
    assert not path.name.endswith("_stub.json")
