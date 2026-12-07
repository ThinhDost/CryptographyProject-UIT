"""
Flower gRPC entrypoint for one hospital (D-08).

    python -m src.federation.run_client --client-id hospital_bach_mai --server 127.0.0.1:8080 \
        --trusted-pub checkpoint/tv3-keys/trusted.pub --release-db checkpoint/bach_mai_release.sqlite
    # TW Hue as attacker / dropout:
    python -m src.federation.run_client --client-id hospital_hue --backdoor-rounds 10 --dropout 5:after_upload

Environment fallbacks (Docker): CLIENT_ID, SERVER_ADDRESS, TRUSTED_PUB, RELEASE_DB.
The server strategy must drive the stages documented in FlowerHospitalClient.
"""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def build_client(args):
    from src.attacks.backdoor_trojan import MaliciousHospitalClient
    from src.federation.client import FlowerHospitalClient, HospitalClient
    from src.ml.datasets.medmnist_loader import HospitalCohortManager, MedMNISTDatasetManager
    from src.ml.secure_fl_driver import CLIENT_INDEX

    if args.client_id not in CLIENT_INDEX:
        raise SystemExit(f"Unknown client id {args.client_id}; expected one of {sorted(CLIENT_INDEX)}")
    manager = MedMNISTDatasetManager()
    manager.download_and_load()
    cohort = HospitalCohortManager(manager)
    cohort.partition_cohort()
    partition = cohort.get_hospital_partition(args.client_id)
    hospital = HospitalClient(args.client_id, partition)
    attacker = MaliciousHospitalClient(args.client_id, partition) if args.backdoor_rounds else None
    dropout = None
    if args.dropout:
        r, mode = args.dropout.split(":")
        dropout = (int(r), mode)
    trusted = Path(args.trusted_pub).read_bytes() if args.trusted_pub else None
    return FlowerHospitalClient(
        hospital, CLIENT_INDEX[args.client_id], trusted_public_key=trusted,
        release_db=Path(args.release_db) if args.release_db else None,
        attacker=attacker, attack_rounds=args.backdoor_rounds or (), dropout=dropout,
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--client-id", default=os.environ.get("CLIENT_ID"), required=os.environ.get("CLIENT_ID") is None)
    p.add_argument("--server", default=os.environ.get("SERVER_ADDRESS", "127.0.0.1:8080"))
    p.add_argument("--trusted-pub", default=os.environ.get("TRUSTED_PUB"))
    p.add_argument("--release-db", default=os.environ.get("RELEASE_DB"))
    p.add_argument("--backdoor-rounds", type=int, nargs="*", default=[])
    p.add_argument("--dropout", help="ROUND:before_upload|after_upload")
    args = p.parse_args(argv)

    import flwr as fl
    client = build_client(args)
    fl.client.start_client(server_address=args.server, client=client.to_client())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
