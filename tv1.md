# TV1 – Crypto & SecAgg+ Lead

> **Môn**: NT219/NT2205 – Mật mã học và Ứng dụng, UIT
> **Đề tài 23**: Secure Federated Learning với SecAgg+, chống Poisoning nhiều lớp, và chữ ký hậu lượng tử ML-DSA-65
> **Phạm vi thư mục của TV1**: `src/crypto/`, `src/federation/server.py`, `src/federation/strategy/`

---

## 1. TV1 đã có những file gì?

```
src/
├── crypto/
│   ├── __init__.py
│   ├── shamir_math.py          ✅ Shamir Secret Sharing trên Z_p
│   ├── prg.py                  ✅ PRG dùng AES-256-CTR
│   └── pairwise_masking.py     ✅ SecAgg+ double-masking (ECDH X25519)
├── federation/
│   ├── __init__.py
│   ├── server.py               ✅ SecAggServer (F8–F11, F14)
│   └── strategy/
│       └── __init__.py         ✅ SecAggPlusStrategy (Flower)
└── common/
    └── config.py               🔒 Hợp đồng chung (chỉ đọc)

tests/
├── test_shamir_math.py         8 test
├── test_prg.py                 8 test
├── test_pairwise_masking.py    3 test
└── test_config.py              6 test        → Tổng: 24/24 pass
```

### 1.1. Mô tả từng file

| File | Chức năng chính |
|------|-----------------|
| `shamir_math.py` | Chia/khôi phục bí mật bằng Shamir (t=2, n=3) trên trường Z_p với p = 2³¹ − 1. Có Extended GCD, nghịch đảo modular, nội suy Lagrange tại x=0. |
| `prg.py` | Mở rộng seed thành vector 44.400 chiều bằng AES-256-CTR. Mặt nạ SecAgg+ dùng `generate_uint64_array()` (số nguyên đều trên $[0, 2^{64})$); bản float32 chỉ giữ cho các kiểm thử cũ. Xác định (deterministic) nên `PRG(s) − PRG(s) = 0.0` chính xác. Có context manager để zeroize bộ nhớ. Dùng được với NumPy và PyTorch. |
| `pairwise_masking.py` | Lớp `SecAggMasker`: sinh khóa X25519, tính ECDH, dẫn xuất pairwise seed, sinh self-seed, tạo masked vector, tạo Shamir shares để khôi phục khi có client rớt mạng. |
| `server.py` | `SecAggServer` (cộng gộp, khôi phục seed, kiểm tra norm, cập nhật model, zeroize), `ClientState`, `RoundManifest`, `SecAggRoundResult`. |
| `strategy/__init__.py` | `SecAggPlusStrategy` kế thừa `flwr.server.strategy.FedAvg`; `SecAggConfig`; hàm factory `create_secagg_strategy()` có các hook cho TV3. |

### 1.2. Các luồng dữ liệu (Flow) TV1 phụ trách

| Flow | Nội dung | Nằm ở |
|------|----------|-------|
| F2 | Tạo `RoundManifest` (TV3 ký ML-DSA-65) | `server.py`, `strategy` |
| F8 | Secure Aggregation: cộng các y_i | `SecAggServer` |
| F9 | Dropout Unmasking: khôi phục seed bằng Shamir shares | `SecAggServer` |
| F10 | Kiểm tra norm tổng hợp: ‖Δ_agg‖₂ ≤ \|U\| · C | `SecAggServer` |
| F11 | Cập nhật global model: w_{t+1} = w_t + Δ_agg / \|U\| | `SecAggServer` |
| F14 | Audit và zeroize seed | `SecAggServer` |

---

## 2. TV1 cần kết nối gì với TV2 và TV3?

### 2.1. Với TV2 (Client – `src/federation/client.py`)

TV2 **bắt buộc** trả về `FitRes.metrics` đúng định dạng sau để server của TV1 đọc được:

```python
{
    "client_id": "hospital_bach_mai",          # khớp cấu hình HOSPITAL_CLIENTS
    "masked_vector_hex": masked_vector.tobytes().hex(),   # bytes uint64 little-endian, mod 2^64
    "self_seed_shares": [{"x": 1, "y": ...}, {"x": 2, "y": ...}, {"x": 3, "y": ...}],
    "pairwise_seed_shares": {
        "2": [{"x": 1, "y": ...}, {"x": 2, "y": ...}, {"x": 3, "y": ...}],  # shares của s_12
        "3": [{"x": 1, "y": ...}, ...],                                      # shares của s_13
    },
    "delta_norm": float(np.linalg.norm(delta)),   # để server kiểm tra
}
```

**Quy trình phía client (TV2 viết, dùng `SecAggMasker` của TV1):**

1. `SecAggMasker(client_idx).generate_x25519_keypair()` → lấy `pk_bytes`
2. Trao đổi public key với các peer (qua server hoặc P2P)
3. `masker.establish_pairwise_seeds({peer_idx: pk_bytes})`
4. Huấn luyện cục bộ → Δᵢ (float32)
5. Clip: `if norm > C: delta = delta * C / norm` (Flow F5, C = 1.5)
6. `y_i = masker.compute_masked_vector(delta, active_cohort)`
7. `shares_b = masker.generate_self_seed_shares()`
8. `shares_s = {peer: masker.generate_pairwise_seed_shares(peer) for peer in cohort if peer != client_idx}`
9. Gửi `y_i` và các shares lên server
10. `masker.zeroize()` sau mỗi round

**Các flow liên quan TV2:** F0/F1 (client tự sinh keypair), F3 (client xác minh chữ ký manifest ML-DSA-65 trước khi train), F6 (tính y_i), F7 (gửi y_i + shares).

### 2.2. Với TV3 (Validation, PQC, Evidence)

TV3 **phải cung cấp 3 callback** truyền vào `create_secagg_strategy()`:

```python
from typing import Any, Dict, Tuple
import numpy as np

# 1) Validation gate (Flow F12) – Corpus D7
def validation_gate_fn(candidate_model: np.ndarray) -> Tuple[bool, Dict[str, float]]:
    """Đánh giá model ứng viên trên tập clean + trigger.
    Trả về (passed, metrics) với metrics có: clean_acc, asr, acc_drop, ..."""

# 2) Ký ML-DSA-65 (Flow F2, F13) – Corpus D8
def pqc_sign_fn(manifest: "RoundManifest") -> bytes:
    """Ký manifest bằng khóa riêng ML-DSA-65. Trả về chữ ký (3309 byte)."""

# 3) Ghi bằng chứng (Corpus D3, D7, D8)
def evidence_recorder_fn(evidence: Dict[str, Any]) -> None:
    """Ghi JSON vào thư mục theo evidence["corpus"]:
    D3_secagg -> evidence/d3_secagg/
    D7_robustness -> evidence/d7_robustness/
    D8_pqc -> evidence/d8_pqc/"""
```

| Flow | Điểm nối với TV3 |
|------|------------------|
| F2 | TV1 tạo manifest → TV3 `pqc_sign_fn(manifest)` |
| F12 | TV1 gọi `validation_gate_fn(model)`; nếu bị từ chối thì rollback |
| F13 | TV3 ký `ModelRelease` bằng ML-DSA-65 |
| F14 | TV1 zeroize seed → `evidence_recorder_fn()` ghi vào D3, D7, D8 |

### 2.3. Hợp đồng chung `src/common/config.py`

**Chỉ đọc.** Chỉ sửa khi cả 3 thành viên đồng ý. TV1 dùng các hằng số:

| Hằng số | Giá trị |
|---------|---------|
| `PRIME_MERSENNE_31` | 2³¹ − 1 |
| `THRESHOLD_T` | 2 |
| `NUM_CLIENTS_N` | 3 |
| `TOTAL_MODEL_PARAMS` | 44400 |
| `L2_NORM_CLIPPING_BOUND` | 1.50 |
| `SERVER_AGGREGATE_NORM_MAX` | 4.50 |

---

## 3. Cơ sở kiến thức đằng sau từng file

### 3.1. `shamir_math.py` – Shamir Secret Sharing

- **Ý tưởng**: giấu bí mật s làm hệ số tự do của đa thức bậc t−1 trên Z_p: f(x) = s + a₁x + … ; mỗi người giữ điểm (xᵢ, f(xᵢ)). Cần ít nhất t điểm để khôi phục, ít hơn t thì không lộ thông tin gì về s.
- **Khôi phục**: nội suy Lagrange tại x = 0.
- **Toán cần nắm**: số học modular, nghịch đảo modular bằng Extended GCD, trường hữu hạn Z_p.
- **Vì sao p = 2³¹ − 1**: số nguyên tố Mersenne, phép mod nhanh và vừa với seed 31-bit.
- **Nguồn**: Shamir, "How to share a secret", CACM 1979.

### 3.2. `prg.py` – PRG dựa trên AES-256-CTR

- **Ý tưởng**: biến một seed ngắn thành chuỗi giả ngẫu nhiên dài (44.400 số nguyên uint64) để làm mask.
- **Tính chất quan trọng**: cùng seed → cùng output, nên hai client dùng chung seed s_ij sinh ra mask giống hệt nhau, cộng rồi trừ sẽ triệt tiêu chính xác (0.0).
- **Chi tiết kỹ thuật**: nonce = khối 0 để giữ tính xác định; khóa AES-256 được dẫn xuất từ seed qua SHA-256 với tiền tố domain separation (`SecAggPlus:ZpSeed:AES256Key:`).
- **Zeroize**: xóa seed/khóa khỏi bộ nhớ sau khi dùng.
- **Nguồn**: NIST SP 800-38A (chế độ CTR).

### 3.3. `pairwise_masking.py` – SecAgg+ double-masking

- **ECDH X25519** (RFC 7748): hai client i, j tính chung một shared secret mà server không biết.
- **Pairwise seed**: s_ij = SHA256(ECDH ‖ min(i,j) ‖ max(i,j)) mod p.
- **Self-seed** bᵢ: số ngẫu nhiên trong Z_p, bảo vệ trường hợp server bị "lừa" rằng một client đã rớt.
- **Công thức masked vector**:

  yᵢ = round(Δᵢ·2^44) + Σ_{j>i} PRG(s_ij) − Σ_{j<i} PRG(s_ji) + PRG(bᵢ)   (mod 2^64)

- **Triệt tiêu**: Σ yᵢ = Σ Δᵢ + Σ PRG(bᵢ) (các mask cặp tự mất đi). Server khôi phục bᵢ từ Shamir shares của người sống sót rồi trừ PRG(bᵢ) mod 2^64, cuối cùng giải mã một lần bằng cách chia 2^44.
- **Dropout**: nếu client k rớt, các client còn lại đưa shares của s_ik để server khôi phục và gỡ mask tương ứng.
- **Nguồn**: Bonawitz et al., CCS 2017 (SecAgg) và Bell et al. (SecAgg+).

### 3.4. `server.py` và `strategy/` – Điều phối phía server

- **Flower**: framework FL; `Strategy` quyết định cách cấu hình client (`configure_fit`) và gộp kết quả (`aggregate_fit`).
- **FedAvg** là lớp cha; TV1 mở rộng để chèn SecAgg+ vào bước gộp.
- **Norm check (F10)**: kiểm tra ‖Δ_agg‖₂ ≤ |U|·C để phát hiện cập nhật quá lớn (dấu hiệu poisoning). Clipping bound C = 1.5, ngưỡng tối đa 4.5.
- **Monotonic version**: mỗi bản model có số phiên bản tăng đơn điệu để chống rollback (NIST SP 800-193).

### 3.5. Danh sách tài liệu tham khảo

1. Bonawitz et al., *Practical Secure Aggregation for Privacy-Preserving Machine Learning*, CCS 2017; Bell et al. (SecAgg+)
2. Shamir, *How to share a secret*, CACM 1979
3. RFC 7748 (X25519); Bernstein, *Curve25519*, 2006
4. NIST SP 800-38A (AES-CTR)
5. NIST SP 800-108 (dẫn xuất khóa / domain separation)
6. NIST FIPS 204 (ML-DSA-65)
7. NIST SP 800-193 (monotonic counter)

---

## 4. Cách chạy và test (Windows PowerShell)

### 4.1. Chuẩn bị môi trường

```powershell
cd D:\GitHub\CryptographyProject-UIT
.venv\Scripts\Activate.ps1
```

Nếu báo lỗi chặn chạy script:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

> Lưu ý: lệnh `source .venv/bin/activate` chỉ dùng trên Linux/macOS. Trên Windows dùng `.venv\Scripts\Activate.ps1` (PowerShell) hoặc `.venv\Scripts\activate.bat` (CMD).

### 4.2. Chạy toàn bộ test của TV1

Luôn chạy **từ thư mục gốc** của project để Python tìm thấy package `src`:

```powershell
python -m pytest tests/test_shamir_math.py tests/test_prg.py tests/test_pairwise_masking.py tests/test_config.py -v
```

Chạy từng file:

```powershell
python -m pytest tests/test_shamir_math.py -v
python -m tests.test_shamir_math
```

> Không chạy `python tests\test_shamir_math.py` trực tiếp, vì sẽ gặp `ModuleNotFoundError: No module named 'src'`. Nếu bắt buộc, đặt tạm: `$env:PYTHONPATH = "D:\GitHub\CryptographyProject-UIT"`.

### 4.3. Kiểm tra nhanh toàn bộ stack TV1

```powershell
python -c "from src.federation.server import create_server_with_random_model; from src.federation.strategy import create_secagg_strategy; import numpy as np; model = np.random.randn(44400).astype(np.float32) * 0.01; s = create_secagg_strategy(model); print('TV1 stack OK')"
```

### 4.4. Các test hiện có

| File test | Nội dung kiểm tra |
|-----------|-------------------|
| `test_shamir_math.py` | GCD, nghịch đảo modular, bí mật biên, 1000 lần khôi phục ngẫu nhiên, mọi tập con đủ ngưỡng |
| `test_prg.py` | Tính xác định, seed khác nhau cho output khác nhau, đủ 44.400 chiều, triệt tiêu 0.0, zeroize |
| `test_pairwise_masking.py` | ECDH đồng thuận, 3 client triệt tiêu (sai số 0.0), toán khôi phục khi dropout |
| `test_config.py` | Số nguyên tố Mersenne, ngưỡng, thông số ToyCNN, giới hạn robustness, thông số PQC |

---

## 5. Việc còn lại của TV1

### Ưu tiên cao

| # | Việc | Phụ thuộc |
|---|------|-----------|
| 1 | Tích hợp với client của TV2 (đúng định dạng `FitRes.metrics`) | TV2: `client.py` |
| 2 | Test end-to-end 1 round: 3 client → server → gộp → cập nhật model | TV2 client, TV3 gate (mock) |
| 3 | Test dropout: Client 3 (Huế) rớt, client 1 và 2 khôi phục qua Shamir | TV2 logic dropout |
| 4 | Định nghĩa JSON schema bằng chứng cho Corpus D3 (round ID, cohort, norm, thời gian) | TV3: `src/infra/evidence.py` |

### Ưu tiên trung bình

| # | Việc |
|---|------|
| 5 | Rollback `global_model` và `version_monotonic` khi TV3 từ chối (F12) |
| 6 | Xử lý client Byzantine: phát hiện vector sai / share không hợp lệ, đánh dấu `BYZANTINE` |
| 7 | Giảm rò rỉ timing: thao tác hằng thời gian khi khôi phục seed và sinh PRG |
| 8 | Stress test 100+ round với dropout ngẫu nhiên; kiểm tra zeroize và tính đơn điệu của version |

### Ưu tiên thấp

| # | Việc |
|---|------|
| 9 | Batch PRG: tối ưu `generate_float_array` cho nhiều seed |
| 10 | Tài liệu cách thay X25519 bằng P-256/P-384 (không bắt buộc) |
| 11 | Ghi chú bất biến phục vụ mô hình hóa ProVerif/Tamarin |

---

## 6. Các kịch bản ablation liên quan TV1

| Kịch bản | Vai trò của TV1 | Kết quả mong đợi |
|----------|-----------------|------------------|
| 1. Baseline Plain FL | Tắt SecAgg+ | DLG SSIM ≥ 0.85 |
| 2. SecAgg+ Shield và Dropout | SecAgg+ chạy đầy đủ; Client 3 rớt trước bước unmask | Client còn lại khôi phục được; DLG SSIM < 0.08 |
| 3. SecAgg+ dưới Backdoor | SecAgg+ bật, TV3 tắt robustness | Clean Acc ≈ 83.8%, ASR > 90% (server "mù") |
| 4. Kiến trúc đầy đủ | SecAgg+ + robustness TV3 (F5, F10, F12) + PQC | ASR ≤ 3.2%, Clean Acc ≥ 83.5%, rollback bị chặn 100% |

---

> **Cập nhật lần cuối**: 2026-10-20  
> **Rà soát tiếp theo**: sau khi tích hợp client TV2 và nối validation gate của TV3