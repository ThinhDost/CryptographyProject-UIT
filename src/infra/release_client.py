"""Bệnh viện tải bản đã phát hành, xác minh bằng khóa đã cấp và lưu checkpoint theo phiên bản."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from src.common.config import PARAM_VECTOR_BYTES
from src.infra.corpus_recorder import CorpusRecorder
from src.pqc.provenance import accept_release


def receive(server: str, trusted_key: Path, state: Path, hospital: str) -> int:
    """Cổng phân phối phục vụ release.json và model.bin; khóa tin cậy đến từ tệp riêng."""
    with urlopen(server + "/release.json", timeout=30) as response:
        envelope = json.load(response)
    with urlopen(server + "/model.bin", timeout=30) as response:
        model = response.read(PARAM_VECTOR_BYTES + 1)
    version = accept_release(state / "client.sqlite", envelope, model, trusted_key.read_bytes())
    CorpusRecorder(str(state)).record_entry("D8", {"event": "client_accepted_release",
        "client_id": hospital, "version_monotonic": version,
        "round_id": envelope["metadata"]["round_id"], "model_hash": envelope["metadata"]["model_hash"]})
    return version


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--trusted-key", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--hospital", required=True)
    args = parser.parse_args()
    print("Đã nhận phiên bản", receive(args.server, args.trusted_key, args.state, args.hospital))
