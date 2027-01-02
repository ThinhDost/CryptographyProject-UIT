# Secure Federated Learning (NT219 / NT2205)

Đồ án môn học **Mật mã học và Ứng dụng** (Khoa Mạng máy tính và Truyền thông, Trường Đại học Công nghệ Thông tin, ĐHQG-HCM, Đề tài 23, Đề tài hẹp 1).

Hệ thống mô phỏng 3 bệnh viện (Bạch Mai: 1.930 ảnh, Chợ Rẫy: 1.930 ảnh, TW Huế: 848 ảnh) cùng huấn luyện mô hình chẩn đoán viêm phổi `ToyCNN` (44.400 tham số float32, khoảng 173,4 KB) trên tập **PneumoniaMNIST** (4.708 ảnh train Non-IID Dirichlet $\alpha = 0.5$, 524 ảnh val cho kiểm duyệt F12, 624 ảnh test). Ảnh bệnh án giữ nguyên tại bệnh viện; các nút chỉ trao đổi vector cập nhật đã che mặt nạ và chạy hoàn toàn trên CPU.

> [!NOTE]
> **Phạm vi và giả định mô hình đe dọa (đồ án 3 tín chỉ):**
> - Chữ ký hậu lượng tử **ML-DSA-65** (NIST FIPS 204) bảo vệ tính toàn vẹn và nguồn gốc trên Control Plane (F2/F13); kênh truyền mTLS 1.3 dùng ECDSA P-256 và SecAgg+ dùng X25519 (Hybrid PQ-TLS là hướng mở rộng).
> - Xóa khóa trong RAM (zeroization) ở Pure Python dùng `bytearray` ở mức best-effort.
> - Cổng F12 đánh giá tỷ lệ cửa sau (ASR) theo kịch bản kiểm thử trigger đã biết kết hợp kiểm soát độ sụt giảm Clean Accuracy.
> - Toàn bộ 53/53 tệp JSON trong 6 bộ `evidence/` (D1, D2, D3, D6, D7, D8) đã được đóng dấu chuỗi băm SHA-256 (`VALID` trong `evidence/INDEX.json`); mã hóa SQLite BLOB (`--storage-key-file`) và mỏ neo ký ML-DSA-65 áp dụng cho luồng Zero-Trust và Tab 6 Web UI.

## Thành phần hệ thống

| Phân hệ | Cơ chế kỹ thuật | Vai trò |
| :--- | :--- | :--- |
| **SecAgg+** | ECDH X25519, PRG AES-256-CTR trên vành $\mathbb{Z}_{2^{64}}$ (lượng tử hóa $2^{44}$), Shamir $(t=2, n=3)$ trên $\mathbb{Z}_p$ với $p = 2^{521}-1$ | Ngăn máy chủ tái tạo ảnh X-quang từ gradient (DLG); phục hồi khi bệnh viện rớt `after_upload` và fail-closed an toàn khi rớt `before_upload` |
| **Phòng vệ đầu độc (F5, F10, F12)** | Cắt chuẩn $L_2$ cục bộ ($C = 1.50$), kiểm tra chuẩn tổng trên server ($\le |\mathcal{U}| \cdot C$), kiểm duyệt trên tập held-out ($\text{ASR} \le 5\%$) | Chặn tấn công Backdoor Trojan (trigger 3x3, hệ số phóng đại $\gamma = 10$) ngay cả khi server không thấy từng cập nhật riêng lẻ |
| **Xác thực hậu lượng tử** | ML-DSA-65 (`dilithium-py`) ký `RoundManifest` (F2) và `ModelRelease` (F13), bộ đếm phiên bản tăng đơn điệu trong SQLite (NIST SP 800-193) | Chặn sửa tham số vòng huấn luyện (Tamper) và ép nạp lại mô hình cũ (Rollback) |
| **Hạ tầng Zero-Trust mức 1** | Two-Hop mTLS 1.3 + SPIFFE X.509-SVID qua Envoy Gateway, KeyStore AES-256-GCM + Scrypt (`signing.key.enc`), Hash-Chain SHA-256 neo ML-DSA-65 | Xác thực hai chiều giữa các dịch vụ, bảo vệ khóa ký trên đĩa bằng KEK tách biệt và phát hiện sửa log kiểm toán |

Sơ đồ kiến trúc Zero-Trust tương tác: [docs/diagrams/mtls_zero_trust_architecture.html](docs/diagrams/mtls_zero_trust_architecture.html).

## Kết quả thực nghiệm

Số liệu đo từ `evidence/ablation/ablation_results.json`, `evidence/d6_privacy_attacks/tv2_dlg_study.json` và `evidence/d8_pqc_provenance/tv2_tamper_rollback_attacks.json` (10 vòng, seed 42, tập test 624 ảnh):

| Kịch bản thực nghiệm | Cơ chế kích hoạt | Clean Acc (%) | Backdoor ASR (%) | DLG SSIM | Kết quả ghi nhận |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **S1. Plain FL** | Không bảo vệ | 83,33% | 0,77% | 0,94 (init) / 0,93 (trained) | Tái tạo rõ ảnh X-quang từ gradient đơn |
| **S2. SecAgg+ và Dropout** | SecAgg+ (X25519 + AES-CTR + Shamir 2/3) | 83,33% | 0,77% | 0,01 (bản che) | TW Huế rớt `after_upload`; sai số phục hồi $1.49 \times 10^{-8}$; unmask 0,94 đến 1,47 ms |
| **S3. SecAgg+ bị Backdoor** | SecAgg+ (tắt F5, F10, F12) | 68,11% | 100,0% | 0,01 (bản che) | TW Huế cấy cửa sau vòng 10 ($\gamma = 10$) |
| **S4. Đầy đủ phòng vệ** | SecAgg+ + F5/F10/F12 + ML-DSA-65 | 84,29% | 1,79% | 0,01 (bản che) | F10 chặn vòng 10 (norm 27,97); F12 chặn $\gamma = 1$; PQC chặn 9/9 Tamper/Rollback |

## Cấu trúc thư mục

```text
.
├── README.md                           # Giới thiệu đồ án và hướng dẫn chạy
├── AGENTS.md                           # Ràng buộc kỹ thuật và hợp đồng dùng chung
├── requirements.txt                    # Thư viện Python CPU-only
├── pytest.ini                          # Cấu hình bộ kiểm thử pytest
├── sfl.cmd                             # Lệnh chạy nhanh CLI và Web Demo (Windows)
├── docker-compose.yml                  # Compose mặc định (cụm xác minh F13)
│
├── src/
│   ├── common/                         # Hằng số dùng chung (config.py)
│   ├── crypto/                         # Shamir Z_p, PRG AES-256-CTR, SecAgg+ masking
│   ├── ml/                             # ToyCNN (44.400 params), MedMNIST Non-IID, trainer
│   ├── attacks/                        # DLG / Inverting Gradients, Backdoor Trojan, Rollback
│   ├── federation/                     # Flower server/client, SecAgg+ strategy, driver
│   ├── robustness/                     # F5 L2 clipping, F10 norm check, F12 gate, ablation
│   ├── pqc/                            # ML-DSA-65, KeyStore AES-GCM/Scrypt, SPIFFE CA, provenance
│   └── infra/                          # Web Demo Console (web_ui.py), CLI, mTLS release, audit
│
├── docker/
│   ├── Dockerfile                      # Multi-stage CPU image (verifier và training)
│   ├── compose.tv3.yml                 # Cụm xác minh phát hành F13 (4 container)
│   ├── compose.flower.yml              # Cụm Flower SecAgg+ 4 container
│   ├── compose.zero_trust.yml          # Cụm Zero-Trust 10 container (Envoy, Sidecars, mTLS, KEK)
│   └── envoy/                          # Cấu hình Envoy Gateway và Sidecar (TLS 1.3 + SPIFFE)
│
├── scripts/                            # Script thực nghiệm, chuẩn bị Zero-Trust, demo CLI
├── experiments/                        # Bộ chạy ablation và baseline Trimmed Mean
├── models/scenarios/                   # Trọng số mẫu phục vụ kiểm chứng trên Web UI
├── evidence/                           # 6 bộ Evidence Corpus (D1, D2, D3, D6, D7, D8) và INDEX.json
├── tests/                              # Bộ kiểm thử tự động (220+ test cases)
├── docs/                               # Báo cáo LaTeX, sơ đồ kiến trúc HTML, tài liệu kỹ thuật
└── slides/                             # Slide trình chiếu HTML offline
```

## Cài đặt và chạy thử

### 1. Môi trường Python (3.10 đến 3.12, CPU-only)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Chạy giao diện Web Demo 6 tab (offline)

```powershell
.\sfl.cmd ui
```

Mở trình duyệt tại `http://127.0.0.1:8000` với 6 màn hình thực thi trực tiếp:

1. **SecAgg+ & Đảo ngược**: thử tấn công DLG trên ảnh X-quang gốc so với vector đã che mặt nạ.
2. **Backdoor & F5–F12**: kiểm tra ảnh gắn trigger 3x3, cắt chuẩn $L_2$, cận động F10 và cổng F12.
3. **Chạy 1 Vòng FL**: huấn luyện trực tiếp 3 bệnh viện trên CPU.
4. **Hậu Lượng Tử**: ký/xác minh ML-DSA-65, chặn Tamper/Rollback và kiểm tra zeroize RAM.
5. **Docker & Audit**: kiểm toán 6 bộ Evidence Corpus và chạy cụm Docker xác minh F13.
6. **Zero-Trust & Lưu trữ**: kiểm chứng bắt tay mTLS 1.3 SPIFFE thật, mở khóa KeyStore AES-256-GCM (soi hex đĩa và RAM) và phát hiện sửa log bằng Hash-Chain + mỏ neo ML-DSA-65.

### 3. Chạy kiểm thử và kiểm toán bằng chứng

```powershell
pytest -q tests/
python -m src.infra.corpus_audit --strict
```

### 4. Chạy cụm Docker Zero-Trust (10 container)

```powershell
# Tạo SPIFFE PKI và signing.key.enc (file KEK nằm ngoài thư mục chạy)
python scripts/prepare_zero_trust_run.py --out checkpoint/zt-run --kek-secret C:\secrets\fl_kek.secret

# Khởi chạy cụm 3 vùng (consortium_net -> envoy-gateway -> internal_backend)
$env:ZT_RUN = (Resolve-Path .\checkpoint\zt-run).Path
$env:FL_KEK_FILE = "C:\secrets\fl_kek.secret"
docker compose -f docker/compose.zero_trust.yml up --build

# Dừng cụm và xóa volume tạm
docker compose -f docker/compose.zero_trust.yml down -v
```

## Phân công thành viên

| Thành viên | Phụ trách | Thư mục mã nguồn |
| :--- | :--- | :--- |
| **TV1** | Toán học mật mã và lõi giao thức SecAgg+ | `src/crypto/`, `src/common/config.py`, `src/federation/server.py`, `src/federation/strategy/` |
| **TV2** | Pipeline ML MedMNIST, tấn công DLG và Backdoor | `src/ml/`, `src/attacks/`, `src/federation/client.py`, `scripts/` |
| **TV3** | Phòng vệ F5–F12, ML-DSA-65, Zero-Trust mTLS, Docker và Web UI | `src/pqc/`, `src/robustness/`, `src/infra/`, `docker/`, `evidence/` |
