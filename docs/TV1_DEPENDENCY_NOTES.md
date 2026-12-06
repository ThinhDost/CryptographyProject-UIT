# TV1 – Ghi chú phụ thuộc chưa sẵn sàng

Cập nhật: 2026-12-06 · Commit TV1: `069bc5f3f8d12dc9d587ee34953da3721fbf57fd` · TV3 ref: `b08fcbe34977c262e2d52790f2b3a07da42a2ba3` · TV2 ref: `93ab1cf7830e5215afda711f43dba380b141fd35`

Nhánh hiện tại là `feature/tv1-crypto`. Các module TV3 đã có trong working tree; adapter TV1 ưu tiên import bản thật và chỉ rơi về stub khi import runtime thất bại. Stub phát cảnh báo, giữ đúng chữ ký contract và gắn nhãn `dependency_source`/`data_source` trong evidence.

| ID | Thứ cần | Chủ sở hữu | Trạng thái | Đang dùng | File stub / vị trí | Ảnh hưởng tới hạng mục | Cần làm khi bản thật có |
|----|---------|-----------|-----------|-----------|--------------------|------------------------|-------------------------|
| D-01 | `check_aggregate(total, contributors)` trả `(passed, norm, bound)` | TV3 | sẵn sàng (đã có trong nhánh) | real khi import được, stub contract khi thiếu dependency | `src/federation/_compat/gate_compat.py` | TV1-02 | Chạy lại F10/evidence với `src/robustness/validation_gate.py` và xác nhận `dependency_source.check_aggregate=real` |
| D-02 | `ValidationGate(reference, clean, trigger)` / F12 | TV3 | sẵn sàng (đã có trong nhánh) | import từ `src.robustness.evaluation_harness` | `src/federation/_compat/gate_compat.py` | TV1-03 | Cài dependency runtime, chạy lại F12 trên held-out thật |
| D-03 | `sign_manifest`, `verify_manifest`, `sign_release`, `accept_release` | TV3 | sẵn sàng (đã có trong nhánh) | `src/pqc/provenance.py`, domain `RoundManifest`/`ModelRelease`, SQLite anti-rollback | `src/federation/_compat/pqc_compat.py` chỉ là boundary | TV1-04 | Cài `dilithium-py`, chạy lại tamper/domain-separation/replay tests |
| D-04 | `CorpusRecorder.record_event` dùng filelock | TV3 | sẵn sàng (đã có trong nhánh) | `src/infra/corpus_recorder.py` hoặc boundary fallback | `src/federation/_compat/evidence_compat.py` | TV1-01, 03, 04 | Cài `filelock`, chạy lại evidence audit và kiểm tra file corpus thật |
| D-05 | `zeroize()` | TV3 | sẵn sàng (đã có trong nhánh) | `MLDSASigner.zeroize(bytearray)` cho khóa/seed; TV1 dọn vector/share trong `zeroize_round_secrets()` | `src/federation/_compat/evidence_compat.py` | TV1-01, 03, 04 | Cài PQC runtime, chạy lại kiểm tra zeroization cuối vòng |
| D-06 | `clip_l2(delta)` | TV3 | sẵn sàng (đã có trong nhánh) | `src/robustness/l2_clipping.py` cho client/e2e; TV1 không sửa vùng TV2 | — | test e2e | Khi client TV2 nối vào, chạy lại e2e và ghi norm thật |
| D-07 | `SecAggMasker` phía client và routing share đích danh | TV2 | chưa có | test in-process 3 client dùng `src/crypto/pairwise_masking.py`; chưa có client Flower nối giao thức F6–F9 | `tests/test_secagg_phases.py` chỉ là test fixture | TV1-01, TV1-04 | TV2 bàn giao payload peer-to-peer/opaque envelope và test dropout thật; cần chốt trường hợp đồng thời phục hồi `b_i` và `s_i*` |
| D-08 | Flower `NumPyClient`, `client.py`, `run_client.py` | TV2 | chữ ký lệch contract | `src/federation/client.py` hiện là client PyTorch nội bộ, chưa phải Flower `NumPyClient`; chưa có `run_client.py` | — | TV1-04 | TV2 bàn giao client Flower và entrypoint; sau đó chạy gRPC/Docker integration |
| D-09 | `heldout.npz` clean + trigger, `uint8 (N,28,28)` | TV2 | chưa có | không có file thật; loader/contract đã kiểm tra schema | `tests/fixtures/` chỉ dành cho synthetic nếu cần | TV1-03 | Giao file thật, đặt `data_source=real`, chạy lại F12 và D7 |
| D-10 | Checkpoint/backdoor thật (`Δmal`, `γ=10`) | TV2 | chưa có | chưa có; ablation chỉ giữ synthetic control | — | TV1-03, TV1-05 | Giao checkpoint/vector thật, chạy lại D7 và 4 kịch bản ablation |
| D-11 | Cập nhật chỉ tiêu mẫu sau train/val/test split | TV2 | chưa có | `src/common/config.py` vẫn dùng chỉ tiêu cũ; TV2 loader hiện còn gộp các split | — | tất cả evidence | TV2 cập nhật contract sau khi chốt split; TV1 không tự sửa file dùng chung |

## Câu hỏi / quyết định cần chủ nhân phụ thuộc xác nhận

- TV3 đã xác nhận D-01 giữ tuple `(passed, norm, bound)`; TV1 đã truyền đủ ba giá trị vào D3.
- TV3 đã xác nhận F12 chính thức nằm ở `src.robustness.evaluation_harness.ValidationGate` và trả `(passed, metrics)`; adapter đã đổi import đúng module.
- TV3 đã xác nhận `MLDSASigner.zeroize(buffer: bytearray) -> None`; server TV1 xóa `masked_vector`, seed-share maps và metadata round tại F14.
- TV2 cần chốt payload chuyển share đích danh giữa peers và `NumPyClient` contract.
- Với `t=2`, nếu một client rớt trước F7 nhưng các client sống đã tạo pairwise mask với nó, cần TV2/TV3 chốt cách phân phối share để không yêu cầu một submitter gửi đồng thời `b_i` và `s_i*` của cùng owner. TV1 hiện fail-closed nếu không đủ share.
- TV2 cần cung cấp path/tên của `heldout.npz`, checkpoint thật và chỉ tiêu mẫu mới.

## Evidence đang dán nhãn synthetic/stub (cần chạy lại)

- `evidence/d3_secagg/corpus_d3_secagg_stub.json` – bốn case F7–F9 trên vector tham chiếu synthetic; chạy lại với `CorpusRecorder` và `check_aggregate` thật.
- `evidence/d3_secagg/tv3_cpu_reference.json` – benchmark sparse synthetic của TV3; không dùng để kết luận hiệu năng PneumoniaMNIST.
- `evidence/d7_robustness_poisoning/corpus_d7_robustness_poisoning_stub.json` – reject candidate synthetic; chạy lại với held-out thật.
- `evidence/d8_pqc_provenance/corpus_d8_pqc_provenance_stub.json` – fallback chưa dùng ML-DSA-65 thật; chạy lại sau khi `dilithium-py` sẵn sàng.
- `evidence/ablation/ablation_results.json` và `evidence/plots/` – chỉ các phần có dữ liệu đầu vào thật mới được xem là kết quả; các scenario thiếu D6/TV2/TV3 phải giữ nhãn `synthetic` và `performance_claim_allowed=false`.

## Tiến độ TV1 sau triển khai

| Hạng mục | Kết quả | Kiểm thử/evidence |
|---|---|---|
| TV1-01 | F7 chỉ nhận `y_i`; F9 mở riêng và chỉ nhận share sau `begin_unmasking`; có đủ 3 client, rớt trước/sau F7, dưới ngưỡng; server zeroize cuối vòng | `tests/test_secagg_phases.py`; D3 ghi live/dead, norm error và unmask duration |
| TV1-02 | F10 gọi `check_aggregate(total, len(contributing_clients))` trên tổng trước average và dùng tuple norm/bound động | `tests/test_dynamic_aggregate_bound.py`; kiểm tra 3.5 bị từ chối ở 2 client và chấp nhận ở 3 client |
| TV1-03 | Candidate không mutate model/version; chỉ F12 `True` mới commit; thiếu F12 fail-closed; reject giữ hash/version cũ | `tests/test_candidate_model.py`, `tests/test_strategy_pqc_contract.py`; D7 có hash trước/sau và lý do |
| TV1-04 | F2 dùng manifest signer; F13 dùng release signer/acceptor sau ADMIT; F14 zeroize; có `src/federation/run_server.py` | strategy contract tests; D8 ghi domain/version/hash; replay/tamper chạy lại với ML-DSA-65 thật |
| TV1-05 | Có ablation runner và plot generator PNG/PDF 300 DPI đọc evidence D1–D8 | chạy lại khi TV2-01/02 và TV3-01 bàn giao; không dùng synthetic để kết luận ASR/Clean Acc |

## Trạng thái kiểm thử môi trường hiện tại

Trong virtualenv kiểm thử tạm, nhóm TV1/contract đạt `17 passed`; toàn bộ test sau khi loại ba nhóm cần dữ liệu ngoài hoặc benchmark TV3 cũ đạt `106 passed, 8 subtests`. Full suite đạt `110 passed, 7 errors, 1 failure`: 7 error là MedMNIST chưa có file local và socket Zenodo bị policy chặn; failure còn lại là `src/infra/secagg_benchmark.py` của TV3 vẫn gọi chữ ký `receive_masked_update` cũ, gửi shares trước F9. TV1 không sửa vùng TV3; cần TV3 đổi benchmark sang `receive_masked_update(y_i)` rồi `begin_unmasking()`/`submit_unmasking_shares()`.

Khi runtime thiếu dependency, warning `[STUB]` là có chủ đích và evidence phải giữ nhãn `stub`/`synthetic`; khi TV2 giao dataset/checkpoint thật và TV3 cập nhật benchmark, chạy lại full suite để đối chiếu baseline 86 test pass + 8 subtests.
