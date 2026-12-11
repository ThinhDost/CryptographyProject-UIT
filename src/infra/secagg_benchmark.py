"""D3: đối chiếu trung bình SecAgg của TV1 với tổng các cập nhật đã clip chia số người góp."""

import argparse
from pathlib import Path

import numpy as np

from src.common import config
from src.crypto.pairwise_masking import SecAggMasker
from src.federation.server import SecAggServer
from src.infra.benchmark import measure
from src.infra.corpus_recorder import CorpusRecorder
from src.robustness.l2_clipping import clip_l2
from src.robustness.validation_gate import check_aggregate


def profile_round(count: int, recorder: CorpusRecorder) -> None:
    cohort = list(range(1, config.NUM_CLIENTS_N + 1))
    weights = np.zeros(config.TOTAL_MODEL_PARAMS, dtype=np.float32)
    server = SecAggServer(weights)
    clients = {i: SecAggMasker(i) for i in cohort}
    keys = {i: client.pk_bytes for i, client in clients.items()}
    reference_sum = np.zeros_like(weights, dtype=np.float64)
    self_shares = {}
    pairwise_shares = {}
    try:
        server.start_round(round_id=count)
        for client in clients.values():
            client.establish_pairwise_seeds(keys)
        for i, client in clients.items():
            self_shares[i] = client.generate_self_seed_shares()
            for dropped_idx in cohort:
                if dropped_idx != i:
                    pairwise_shares[(i, dropped_idx)] = client.generate_pairwise_seed_shares(dropped_idx)

        with measure() as masking:
            for i, client in clients.items():
                if i > count:
                    server.report_client_dropout(i)
                    continue
                # Vector thưa giúp đọc được tổng tham chiếu, khóa che vẫn sinh ngẫu nhiên.
                update = weights.copy()
                update[i] = i
                clipped = clip_l2(update)
                reference_sum += clipped
                masked = client.compute_masked_vector(clipped, cohort)
                server.receive_masked_update(
                    i,
                    masked,
                    float(np.linalg.norm(clipped)),
                    cohort,
                )
        with measure() as unmasking:
            live_clients = server.begin_unmasking()
            dropped_before_upload = [i for i in cohort if i > count]
            for submitter in live_clients:
                server.submit_unmasking_shares(
                    submitter,
                    self_seed_shares={
                        owner: self_shares[owner][submitter - 1]
                        for owner in range(1, count + 1)
                    },
                )
                if dropped_before_upload:
                    server.submit_unmasking_shares(
                        submitter,
                        pairwise_seed_shares={
                            (owner, dropped): pairwise_shares[(owner, dropped)][submitter - 1]
                            for owner in range(1, count + 1)
                            for dropped in dropped_before_upload
                        },
                    )
            result = server.perform_secure_aggregation()
        record = server.get_round_evidence(result)
        record.update(input_source="synthetic_sparse_vectors", stage="in_process",
                      mask_and_shares=masking, unmask_and_update=unmasking)
        if result.success:
            recovered = result.global_model_update.astype(np.float64) * count
            valid, norm, bound = check_aggregate(recovered, count)
            record.update(tv3_bound=bound, recovered_norm=norm, tv3_norm_ok=valid,
                          max_abs_error=float(np.max(np.abs(recovered - reference_sum))),
                          matches_reference=bool(np.allclose(recovered, reference_sum)))
        recorder.record_entry("D3", record)
        if not result.success or not record["matches_reference"] or not record["tv3_norm_ok"]:
            raise RuntimeError("Tổng hợp chưa đạt. Xem kết quả D3 đã lưu.")
    finally:
        for client in clients.values():
            client.zeroize()
        server.zeroize_round_secrets()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=False)
    recorder = CorpusRecorder(str(args.run))
    for count in (config.NUM_CLIENTS_N, config.THRESHOLD_T):
        profile_round(count, recorder)
