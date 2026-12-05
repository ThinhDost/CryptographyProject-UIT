# TV1 – Ghi chú phụ thuộc chưa sẵn sàng

Cập nhật: 2026-12-05 · Commit TV1: `35662300e9d0007dc8e60cafdc4ffb8ff0d0c5b6` · TV3 ref: `b08fcbe34977c262e2d52790f2b3a07da42a2ba3` · TV2 ref: `93ab1cf7830e5215afda711f43dba380b141fd35`

Local `feature/tv1-crypto` đang đứng tại `3566230`, chưa fast-forward lên `origin/feature/tv1-crypto` (`0c1e0a4`). Không merge/cherry-pick dependency branch khi chưa có yêu cầu riêng.

| ID | Thứ cần | Chủ sở hữu | Trạng thái | Đang dùng | File stub / vị trí | Ảnh hưởng tới hạng mục | Cần làm khi bản thật có |
|----|---------|-----------|-----------|-----------|--------------------|------------------------|-------------------------|
| D-01 | `check_aggregate(total, contributors)` | TV3 | chữ ký lệch contract | stub compat | `src/federation/_compat/gate_compat.py` | TV1-02 | Xác nhận kiểu trả về; dùng bản thật, bỏ stub, chạy lại F10 tests |
| D-02 | `ValidationGate(ref, clean, trigger)` / F12 | TV3 | chữ ký lệch contract | stub compat | `src/federation/_compat/gate_compat.py` | TV1-03 | TV3 cung cấp class/callable đúng contract; chạy lại gate và rollback tests |
| D-03 | `sign_manifest`, `verify_manifest`, `sign_release`, `accept_release` | TV3 | có ở nhánh khác, chưa merge | stub compat nếu import thất bại | `src/federation/_compat/pqc_compat.py` | TV1-04 | Dùng `src/pqc/provenance.py`, kiểm tra domain separation và SQLite anti-rollback |
| D-04 | `CorpusRecorder.record_event` | TV3 | có ở nhánh khác, chưa merge | stub compat nếu import thất bại | `src/federation/_compat/evidence_compat.py` | TV1-01, TV1-03, TV1-04 | Truyền trực tiếp `record_event`, kiểm tra filelock và schema corpus |
| D-05 | `zeroize()` | TV3 | chữ ký lệch contract | zeroize nội bộ TV1; cảnh báo nếu compat thiếu | `src/federation/_compat/evidence_compat.py` | TV1-01, TV1-04 | TV3 chốt API zeroization; thay adapter và kiểm tra RAM cleanup |
| D-06 | `clip_l2(delta)` | TV3 | có ở nhánh khác, chưa merge | chưa gọi trong TV1 server | `src/federation/_compat/gate_compat.py` | test e2e | Dùng bản thật cho client/e2e, không kết luận hiệu năng từ stub |
| D-07 | `SecAggMasker` phía client | TV2 | có ở nhánh khác, chưa merge | client protocol fixture only | `tests/fixtures/` khi cần | TV1-01, TV1-04 | Nhận API share routing thật và chạy e2e 3-client |
| D-08 | Flower `NumPyClient`, `client.py`, `run_client.py` | TV2 | chữ ký lệch contract | chưa giả lập gRPC | — | TV1-04 | TV2 bàn giao Flower client thật; chỉ khi đó chạy Docker/Flower integration |
| D-09 | `heldout.npz` clean + trigger | TV2 | chưa có | chưa dùng | `tests/fixtures/` chỉ cho synthetic test | TV1-03 | Giao file thật, ghi `data_source=real`, chạy lại F12 |
| D-10 | Checkpoint/backdoor thật (`Δmal`, `γ=10`) | TV2 | chưa có | chưa dùng | — | TV1-03, TV1-05 | Giao vector/checkpoint thật và chạy lại D7/ablation |
| D-11 | Cập nhật chỉ tiêu mẫu trong `src/common/config.py` | TV2 | chưa có | đang dùng chỉ tiêu cũ | — | tất cả evidence | TV2 cập nhật sau train/val/test split; TV1 không tự sửa contract |

## Câu hỏi / quyết định cần chủ nhân phụ thuộc xác nhận

- TV3 xác nhận `check_aggregate` giữ kiểu trả về `tuple[bool, norm, bound]` hay đổi thành `bool` theo README.
- TV3 cung cấp callable F12 chính thức: `ValidationGate(reference, clean_loader, trigger_loader)` trả `(passed, metrics)`.
- TV3 chốt chữ ký `zeroize()` và phạm vi dữ liệu phải xóa cuối vòng.
- TV2 chốt giao thức chuyển share đích danh giữa peers và payload Flower của `NumPyClient`.
- Với `t=2`, chỉ còn 2 nút sống: xác nhận cách phân bổ share khi cần phục hồi đồng thời `b_i` và `s_i3`, vì cấm một submitter gửi cả hai loại cho cùng owner làm thiếu 1 share cho mỗi bí mật.
- TV2 cung cấp tên/path checkpoint thật, `heldout.npz`, source split và chỉ tiêu mẫu mới.

## Evidence đang dán nhãn synthetic/stub (cần chạy lại)

- `evidence/d3_secagg/corpus_d3_secagg_stub.json` – 4 case F7-F9, round_id 1-4, dữ liệu vector tham chiếu synthetic; cần chạy lại với `CorpusRecorder`/`check_aggregate` thật.
- `evidence/d7_robustness_poisoning/corpus_d7_robustness_poisoning_stub.json` – kiểm thử reject candidate synthetic; chưa phải ASR/Clean Accuracy thật.
- `evidence/d8_pqc_provenance/corpus_d8_pqc_provenance_stub.json` – chưa ký ML-DSA-65 vì TV3 provenance chưa có trong nhánh local.
- `evidence/ablation/ablation_results.json` – Scenario 1/2 còn thiếu D6; Scenario 3/4 chỉ là synthetic và `performance_claim_allowed=false`.

## Tiến độ TV1 sau triển khai

| Hạng mục | Kết quả | Kiểm thử cuối hạng mục |
|---|---|---|
| TV1-01 | F7 chỉ nhận `y_i`; F9 mở riêng, nhận share từ client sống; xử lý đủ 3 nút, pre-upload dropout, post-upload dropout, dưới ngưỡng | 6 test phase pass |
| TV1-02 | F10 gọi compat `check_aggregate(total, contributors)` trên tổng trước average; cận lấy theo contributor thực tế | 2 F10 bound test + hồi quy pass |
| TV1-03 | Candidate không mutate model/version; F12 ADMIT mới commit; REJECT trả model/hash/version cũ | candidate/rollback tests pass |
| TV1-04 | Tách manifest signer khỏi release signer/acceptor; thêm Flower entrypoint và zeroize/evidence hooks; F13 failure khôi phục model/version | 4 strategy contract tests pass |
| TV1-05 | Thêm evidence-driven ablation runner và 4 plot pairs PNG/PDF 300 DPI | runner/plot generation hoàn tất; dữ liệu thật còn thiếu |

Full suite cuối: **65 passed, 1 skipped, 0 failed**; skip là test PyTorch tại `tests/test_cryptographic_prg.py:125`. Năm warning là cảnh báo compat stub có chủ đích.
