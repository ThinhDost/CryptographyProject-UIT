# Kiến trúc Federated Learning Bảo mật với SecAgg+, Phòng vệ Đa tầng và Xác thực Hậu lượng tử ML-DSA-65

> **Môn học:** NT219 / NT2205 (Mật mã học và Ứng dụng)  
> **Đơn vị:** Khoa Mạng máy tính & Truyền thông, Trường Đại học Công nghệ Thông tin (ĐHQG-HCM)  
> **Đề tài:** Topic 23, Đề tài hẹp 1 (Đồ án môn học 3 tín chỉ, chạy 100% trên CPU)

---

## 1. Giới thiệu nhanh & Kiến trúc hệ thống

Đồ án xây dựng hệ thống **Federated Learning (FL)** bảo mật cho liên minh **3 bệnh viện** (Bạch Mai: 1.930 ảnh, Chợ Rẫy: 1.930 ảnh, TW Huế: 848 ảnh) cùng huấn luyện mô hình chẩn đoán viêm phổi **ToyCNN** (44.400 tham số float32, ~173,4 KB) trên **MedMNIST PneumoniaMNIST** (4.708 ảnh train Non-IID Dirichlet $\alpha = 0.5$; 524 ảnh val cho cổng F12; 624 ảnh test). Ảnh bệnh án không rời khỏi bệnh viện; chỉ vector cập nhật đã che giấu được gửi về máy chủ điều phối.

| Thành phần | Cơ chế mật mã & kiểm soát cốt lõi | Mục tiêu bảo vệ |
| :--- | :--- | :--- |
| **Trụ cột 1: SecAgg+** | ECDH X25519 + PRG AES-256-CTR trên vành $\mathbb{Z}_{2^{64}}$ (lượng tử hóa $2^{44}$) + Shamir $(t=2, n=3)$ trên $\mathbb{Z}_p$ ($p = 2^{521}-1$) | Chống tái tạo ảnh từ gradient (DLG); chịu lỗi rớt mạng `after_upload` (`before_upload` fail-closed an toàn) |
| **Trụ cột 2: Phòng vệ đa tầng** | **F5** Local $L_2$ Clipping ($C = 1.50$) + **F10** Aggregate Norm Verify ($\le |\mathcal{U}| \cdot C$) + **F12** Held-out Validation Gate ($\text{ASR} \le 5\%$) | Vượt "nghịch lý mật mã" để chặn Backdoor Trojan (trigger 3x3, $\gamma = 10$) |
| **Trụ cột 3: PQC Control Plane** | **ML-DSA-65** (NIST FIPS 204, pure Python `dilithium-py`) ký `RoundManifest` (F2) & `ModelRelease` (F13) + SQLite Monotonic Counter (NIST SP 800-193) | Chống giả mạo cấu hình/mô hình (Tamper) và ép lùi phiên bản (Rollback) |
| **Lớp Zero-Trust Mức 1** | Two-Hop **mTLS 1.3 + SPIFFE X.509-SVID** qua Envoy Gateway + **KeyStore AES-256-GCM/Scrypt** (`signing.key.enc`) + **Hash-Chain SHA-256** neo ML-DSA-65 | Xác thực định danh hai chiều giữa các node, bảo vệ khóa ký khi lưu trữ và chống sửa log kiểm toán |

**Phạm vi & giả định mô hình đe dọa:**
- Mật mã hậu lượng tử (ML-DSA-65) bảo vệ toàn vẹn và nguồn gốc trên Control Plane (F2/F13); kênh mTLS 1.3 dùng ECDSA P-256 và SecAgg+ dùng X25519 (Hybrid PQ-TLS là hướng phát triển).
- Xóa vùng nhớ nhạy cảm (zeroization) trong Pure Python thực hiện ở mức best-effort qua `bytearray` (`zeroize_buffer`).
- Cổng F12 đánh giá ASR theo mô hình *known-pattern audit* kết hợp kiểm soát sụt giảm Clean Accuracy.
- Hash-Chain SHA-256 và mã hóa SQLite BLOB (`--storage-key-file`) áp dụng cho luồng Zero-Trust (`--hash-chain`, `compose.zero_trust.yml`, Tab 6 Web UI); các tệp thực nghiệm gốc trong `evidence/` giữ định dạng JSON phẳng để tương thích báo cáo và slide.

---

## 2. Kết quả thực nghiệm (4 Kịch bản Vàng)

Số liệu thực nghiệm trích từ `evidence/ablation/ablation_results.json`, `evidence/d6_privacy_attacks/tv2_dlg_study.json` và `evidence/d8_pqc_provenance/tv2_tamper_rollback_attacks.json` (10 vòng, seed 42, tập test 624 ảnh):

| Kịch bản | Cơ chế bật | Clean Acc (%) | Backdoor ASR (%) | DLG SSIM | Ghi chú thực nghiệm |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **S1. Plain FL** | Không bảo vệ | **83,33%** | **0,77%** | **0,94** (init) / **0,93** (trained) | Lộ rõ ảnh X-quang khi tấn công gradient đơn |
| **S2. SecAgg+ & Dropout** | SecAgg+ (X25519 + AES-CTR + Shamir 2/3) | **83,33%** | **0,77%** | **0,01** (bản che) | TW Huế rớt `after_upload`; sai số phục hồi $1.49 \times 10^{-8}$; unmask 0,94–1,47 ms |
| **S3. SecAgg+ bị Backdoor** | SecAgg+ (không có F5/F10/F12) | **68,11%** | **100,0%** | **0,01** (bản che) | TW Huế tấn công vòng 10 ($\gamma = 10$) |
| **S4. Kiến trúc đầy đủ** | SecAgg+ + F5/F10/F12 + ML-DSA-65 | **84,29%** | **1,79%** | **0,01** (bản che) | F10 chặn vòng 10 (norm 27,97); F12 chặn $\gamma = 1$; PQC chặn **9/9** Tamper/Rollback |

---

## 3. Cấu trúc thư mục dự án

```text
.
├── README.md                           # Tổng quan đồ án và hướng dẫn chạy
├── CONTRIBUTING.md                     # Quy ước Gitflow và phối hợp nhóm
├── AGENTS.md                           # Ràng buộc kiến trúc và hợp đồng dự án
├── requirements.txt                    # Thư viện Python CPU-only
├── pytest.ini                          # Cấu hình kiểm thử tự động
├── sfl.cmd                             # Lệnh chạy nhanh CLI và Web Demo Console (Windows)
├── docker-compose.yml                  # Compose mặc định (cụm xác minh F13)
│
├── src/
│   ├── common/                         # Hằng số hợp đồng dùng chung (config.py)
│   ├── crypto/                         # [TV1] Shamir Z_p, PRG AES-256-CTR, SecAgg+ masking
│   ├── ml/                             # [TV2] ToyCNN (44.400 params), MedMNIST Non-IID, trainer
│   ├── attacks/                        # [TV2] DLG/Inverting Gradients, Backdoor Trojan, Rollback
│   ├── federation/                     # [TV1+TV2] Flower server/client, SecAgg+ strategy, driver
│   ├── robustness/                     # [TV3] F5 L2 clipping, F10 norm verify, F12 gate, ablation
│   ├── pqc/                            # [TV3] ML-DSA-65, KeyStore AES-GCM/Scrypt, SPIFFE CA, provenance
│   └── infra/                          # [TV3] Web Demo Console (web_ui.py), CLI, mTLS release, audit
│
├── docker/
│   ├── Dockerfile                      # Multi-stage CPU image (verifier + training)
│   ├── compose.tv3.yml                 # Cụm xác minh phát hành F13 (4 container)
│   ├── compose.flower.yml              # Cụm Flower SecAgg+ 4 container (1 server + 3 bệnh viện)
│   ├── compose.zero_trust.yml          # Cụm Zero-Trust 10 container (Envoy + Sidecars + mTLS + KEK)
│   └── envoy/                          # Cấu hình Envoy Gateway và mTLS Sidecar (TLS 1.3 + SPIFFE)
│
├── scripts/                            # Script thực nghiệm, chuẩn bị Zero-Trust, demo CLI, build slides
├── experiments/                        # Bộ chạy ablation và baseline Trimmed Mean
├── models/scenarios/                   # Trọng số mẫu phục vụ kiểm chứng nhanh trên Web UI
├── evidence/                           # 6 bộ Evidence Corpus (D1, D2, D3, D6, D7, D8), ablation & INDEX.json
├── tests/                              # Bộ kiểm thử tự động (220+ test cases)
├── docs/                               # Báo cáo LaTeX, sơ đồ kiến trúc tương tác (HTML), đặc tả
└── slides/                             # Slide trình chiếu HTML tương tác offline
```

---

## 4. Cài đặt & Chạy nhanh

### 4.1. Cài đặt môi trường (Python 3.10–3.12, CPU-only)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 4.2. Mở Giao diện Web Demo 6 Tab (khuyên dùng khi trình diễn)

```powershell
.\sfl.cmd ui
```

Giao diện chạy hoàn toàn offline trên `http://127.0.0.1:8000` gồm 6 tab thực thi thật:
1. **SecAgg+ & Đảo ngược** (DLG trên ảnh X-quang gốc vs vector che mặt nạ)
2. **Backdoor & F5–F12** (kiểm chứng ảnh trigger, cắt chuẩn $L_2$, cận động F10 và cổng F12)
3. **Chạy 1 Vòng FL** (huấn luyện trực tiếp 3 bệnh viện trên CPU)
4. **Hậu Lượng Tử** (ký/xác minh ML-DSA-65, chặn Tamper/Rollback, zeroize RAM)
5. **Docker & Audit** (kiểm toán 6 bộ Evidence Corpus và điều khiển cụm Docker)
6. **Zero-Trust & Lưu trữ** (mTLS 1.3 SPIFFE thật, KeyStore AES-256-GCM + soi hex/RAM, Hash-Chain + mỏ neo ML-DSA-65)

### 4.3. Chạy kiểm thử & Kiểm toán bằng chứng

```powershell
pytest -q tests/
python -m src.infra.corpus_audit --strict
```

### 4.4. Chạy cụm Docker Zero-Trust (10 container)

```powershell
# 1. Tạo SPIFFE PKI và signing.key.enc (file KEK đặt ngoài thư mục chạy)
python scripts/prepare_zero_trust_run.py --out checkpoint/zt-run --kek-secret C:\secrets\fl_kek.secret

# 2. Dựng cụm 3 vùng (consortium_net -> envoy-gateway -> internal_backend)
$env:ZT_RUN = (Resolve-Path .\checkpoint\zt-run).Path
$env:FL_KEK_FILE = "C:\secrets\fl_kek.secret"
docker compose -f docker/compose.zero_trust.yml up --build

# 3. Dọn dẹp sau khi chạy
docker compose -f docker/compose.zero_trust.yml down -v
```

---

## 5. Phân vai thành viên

| Thành viên | Phụ trách chính | Thư mục sở hữu |
| :--- | :--- | :--- |
| **TV1** *(Lead)* | Toán học mật mã & Lõi giao thức SecAgg+ | `src/crypto/`, `src/common/config.py`, `src/federation/server.py`, `src/federation/strategy/` |
| **TV2** | Pipeline ML MedMNIST, tấn công DLG & Backdoor | `src/ml/`, `src/attacks/`, `src/federation/client.py`, `scripts/` |
| **TV3** | Phòng vệ F5–F12, PQC ML-DSA-65, Zero-Trust mTLS, Docker & Web UI | `src/pqc/`, `src/robustness/`, `src/infra/`, `docker/`, `evidence/` |

Xem thêm quy trình nhánh Git và quy chuẩn đóng góp tại [CONTRIBUTING.md](CONTRIBUTING.md).
