# TV2 – Ghi chú bàn giao & phát hiện khi tích hợp (07/12/2026)

Nhánh `feature/tv2-ml-attacks`. Mọi số liệu dưới đây trỏ tới file JSON có `commit_hash`.

## 1. TV2 đã bàn giao

| ID | Thứ bàn giao | Vị trí | Cách dùng |
|---|---|---|---|
| D-09 | `heldout.npz` từ tập **val** (516 sạch + 516 trigger, uint8 28×28, nhãn gốc) | `src/ml/datasets/heldout_builder.py`, manifest `evidence/d7_robustness_poisoning/heldout_manifest.json` | `python -m src.ml.datasets.heldout_builder` → `data/heldout.npz` (tất định; đối chiếu `array_sha256` trong manifest). Đã bỏ 8 ảnh val trùng pixel với train trong bản MedMNIST gốc. |
| D-10 | Backdoor Trojan + checkpoint thật | `src/attacks/backdoor_trojan.py`, `models/scenarios/*.npy` (float32, 44.400) | `scenario{1..4}.npy` = mô hình cuối của 4 kịch bản; `scenario{N}_round09.npy` = trước vòng tấn công |
| D-07/D-08 | Client Flower + phiên SecAgg+ phía bệnh viện | `src/federation/client.py` (`SecAggClientSession`, `FlowerHospitalClient`), `src/federation/run_client.py` | Xem mục 2 |
| — | Driver 4 kịch bản trên code thật của cả nhóm | `src/ml/secure_fl_driver.py`, `scripts/run_golden_scenarios.py` | Evidence `evidence/ablation/tv2_scenario{1..4}.json` |
| — | Tấn công sửa đổi/quay lùi (F3/F13) | `src/attacks/rollback_tamper_attack.py` | D8 `tv2_tamper_rollback_attacks.json` |

Lệnh TV3 chạy ablation trên checkpoint thật:

```powershell
python -m src.robustness.ablation_eval --reference models/scenarios/scenario1_round09.npy `
  --candidates models/scenarios/scenario1.npy models/scenarios/scenario2.npy models/scenarios/scenario3.npy models/scenarios/scenario4.npy `
  --heldout data/heldout.npz --run "checkpoint/ablation-real"
```

## 2. Hợp đồng client Flower (cần TV1 cập nhật strategy)

Flower chỉ vận chuyển **giá trị vô hướng** (`str/int/float/bool/bytes`) trong `config` và `metrics`.
Strategy hiện gửi `active_cohort` (list), `client_indices` (dict) và đọc `unmasking_*_shares` dạng dict → **sẽ lỗi khi chạy gRPC thật**. Client TV2 dùng JSON string/hex cho mọi trường có cấu trúc.

Một vòng SecAgg+ đúng mô hình an ninh cần **4 lượt Flower** (`config["stage"]`):

| stage | config server gửi | metrics client trả |
|---|---|---|
| `advertise_keys` | `round_id` | `client_id`, `client_idx`, `pk_hex` |
| `share_keys` | `peer_public_keys_json` `{idx: hex}` | `envelopes_json` `{to_idx: hex}` (AES-GCM, server chỉ chuyển tiếp) |
| `masked_input` | `round_id, model_hash, clipping_bound, version_monotonic, active_cohort_json, manifest_signature(hex), envelopes_json {from_idx: hex}` + parameters `[w_t]` | `client_id, masked_vector_hex (float64), delta_norm, masking_cohort_json, train_loss` |
| `unmask` | `contributors_json`, `dropped_before_json` | `unmasking_self_seed_shares_json`, `unmasking_pairwise_seed_shares_json` (`"o:k"`) |
| `release` | `release_envelope_json` + parameters `[w_{t+1}]` | `accepted_version` |

Bản tham chiếu điều phối 4 pha (đóng vai strategy) nằm ở `tests/test_flower_client.py::drive_round`, đã chạy với `SecAggServer` thật: kết quả khớp tổng Δ (sai số ≤ 1e-6), cứu rớt mạng sau upload, F3 chặn manifest bị sửa.

## 3. Phát hiện cần xử lý

| # | Phát hiện | Bằng chứng | Đề xuất | Chủ |
|---|---|---|---|---|
| 1 | **Seed SecAgg+ chỉ 31 bit** (`b_i`, `s_ij` ∈ Z_p, p = 2³¹−1). Server tò mò có thể vét cạn ~2,1·10⁹ seed để gỡ `PRG(b_i)` khỏi `y_i` của một bệnh viện. | `pairwise_masking.py`: `secrets.randbelow(p)`, `derive_pairwise_seed_zp(...) % p` | Seed 128–256 bit (chia seed thành nhiều khối 31 bit rồi Shamir từng khối, hoặc Shamir trên trường lớn hơn) | TV1 |
| 2 | **ĐÃ SỬA** (01/01/2027): Δ được lượng tử hóa ×2^44, mặt nạ uint64 đều, cộng mod 2^64; phép thử phân biệt hai giả thuyết về ~50% (`tests/test_pairwise_masking.py`). Mô tả lỗi cũ: mặt nạ là số thực đều trong (−1, 1), cộng trên ℝ chứ không mod q → che giấu không hoàn hảo về lý thuyết thông tin (biên của y_i lộ một ít thông tin). Thực nghiệm DLG trên y_i vẫn chỉ ra nhiễu. | `prg.generate_float_array`; D6 `C_secagg_masked_upload` | Ghi rõ trong báo cáo; bản chuẩn dùng lượng tử hóa + cộng mod 2^k | TV1 |
| 3 | Với t = 2, n = 3, **rớt mạng TRƯỚC upload không cứu được**: 2 nút sống phải nộp cả `b_i` và `s_ik` của cùng chủ, server cấm → vòng bị hủy an toàn (model, version giữ nguyên). Rớt **sau** upload cứu được. | `tests/test_secure_fl_driver.py::test_dropout_before_upload_fails_closed` | Kịch bản 2 dùng "rớt sau upload"; báo cáo nêu rõ giới hạn | TV1 |
| 4 | **F12 từ chối oan vòng trung thực** (Kịch bản 4: vòng 2, 5, 8). Nguyên nhân chính là **ASR nền của mô hình sạch** (ảnh viêm phổi gắn ô trắng bị đoán nhầm "bình thường" dù không có backdoor) dao động 2,4–8,4% trên 381 ảnh, quanh đúng ngưỡng tuyệt đối 5%. Vòng 2: Clean Acc tăng 93,0 → 94,4% nhưng ASR 6,3% → REJECT. Vòng 5/8 còn thêm Clean Acc giảm > 1 điểm. | `evidence/ablation/tv2_scenario4.json` (trường `F12`) | Dùng ngưỡng tương đối `ASR − ASR_ref ≤ 5 điểm` (hoặc ngưỡng tuyệt đối cao hơn nhiễu, ví dụ 15%); nới ngưỡng Clean Acc theo sai số thống kê (~2 điểm với n = 516) | TV3 |
| 5 | Kẻ tấn công **không khuếch đại (γ = 1) lọt qua F10** (‖tổng‖ 2,95 < 4,5) nhưng **F12 chặn** (ASR heldout 100%). γ ≥ 3 bị F10 chặn. | `evidence/ablation/tv2_gamma_sweep.json` | Bằng chứng cho phòng vệ nhiều lớp — đưa vào Chương 7 | cả nhóm |
| 6 | γ = 10 (config) không phải "model replacement" với luật F11 `w + ΣΔ/|U|` (hệ số đúng là |U| = 3). γ = 10 làm Clean Acc S3 tụt (68%); γ = 5 giữ 88% mà ASR vẫn 100%. | `tv2_gamma_sweep.json` | Giữ γ = 10 theo hợp đồng, báo cáo bảng quét | TV2 |
| 7 | `src/infra/secagg_benchmark.py` vẫn gọi `receive_masked_update` chữ ký cũ → 1 test TV3 fail. | `pytest tests` (181 pass, 1 fail) | Đổi sang `receive_masked_update(y_i)` + `begin_unmasking()` / `submit_unmasking_shares()` | TV3 |
| 8 | Client độc hại không gọi `clip_l2` (F5 chỉ hiệu quả với client trung thực). | `tv2_scenario4.json` (‖Δ Huế‖ ≈ 28) | Báo cáo: F10/F12 là lớp chặn kẻ tấn công | cả nhóm |
| 10 | **"DLG thất bại trên mô hình đã huấn luyện" chỉ đúng với DLG gốc.** Inverting Gradients (cosine + TV) dựng lại ảnh từ gradient một ảnh trên mô hình 10 vòng với SSIM 0,927 (DLG gốc 0,124). Trên mô hình vòng 0: 0,943 ± 0,027, PSNR 30,4 dB (vượt mục tiêu 0,85 / 22 dB). | D6 `tv2_dlg_study.json` (8 ảnh test × 3 seed) | Màn 1 dùng Inverting Gradients; báo cáo sửa kết luận cũ | TV2 |
| 11 | SecAgg+ chặn tấn công lên y_i (SSIM 0,011 trung bình, tối đa 0,073 – 8/8 ảnh dưới 0,08) nhưng **tổng gộp của 3 bệnh viện vẫn lộ** khi mỗi bên chỉ có B = 1 (SSIM 0,41, tối đa 0,69). | D6 `C_…`, `D_…` | Báo cáo nêu giới hạn: SecAgg+ giấu từng Δ_i, không giấu tổng; Δ thực tế gộp hàng nghìn ảnh nên khó đảo hơn; có thể bổ sung DP nếu cần | cả nhóm |
| 9 | ~~`config.py` vẫn ghi 2400/2400/1056~~ **Đã cập nhật** thành 1930/1930/848 (`TOTAL_SAMPLES_NATIONAL` = 4708 = tập train), kèm test bảo đảm loader khớp config; D1/D2 chạy lại cho kết quả trùng khớp (83,01%). | `src/common/config.py`, `tests/test_ml_correctness.py::test_loader_partition_matches_shared_config` | TV1, TV3 xác nhận khi review PR (file hợp đồng chung) | cả nhóm |
