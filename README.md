# Secure Federated Learning (NT219 / NT2205)

Đồ án môn học **Mật mã học và Ứng dụng** (Khoa Mạng máy tính và Truyền thông, Trường Đại học Công nghệ Thông tin, ĐHQG-HCM, Đề tài 23, Đề tài hẹp 1).

Hệ thống mô phỏng 3 bệnh viện (Bạch Mai: 1.930 ảnh, Chợ Rẫy: 1.930 ảnh, TW Huế: 848 ảnh) cùng huấn luyện mô hình chẩn đoán viêm phổi `ToyCNN` (44.400 tham số float32, khoảng 173,4 KB) trên tập **PneumoniaMNIST** (4.708 ảnh train Non-IID Dirichlet $\alpha = 0.5$, 524 ảnh val cho cổng kiểm duyệt, 624 ảnh test). Ảnh bệnh án giữ nguyên tại bệnh viện; các nút chỉ trao đổi vector cập nhật đã che mặt nạ và chạy hoàn toàn trên CPU.

> [!NOTE]
> **Phạm vi và giả định mô hình đe dọa (đồ án 3 tín chỉ):**
> - Chữ ký hậu lượng tử **ML-DSA-65** (NIST FIPS 204) bảo vệ tính toàn vẹn và nguồn gốc bản tin điều phối và gói phát hành mô hình; kênh truyền mTLS 1.3 dùng ECDSA P-256 và SecAgg+ dùng X25519 (Hybrid PQ-TLS là hướng mở rộng).
> - Xóa khóa trong RAM (zeroization) ở Pure Python dùng `bytearray` ở mức best-effort.
> - Cổng kiểm duyệt mô hình đánh giá tỷ lệ cửa sau (ASR) theo kịch bản kiểm thử trigger đã biết kết hợp kiểm soát độ sụt giảm Clean Accuracy.
> - Toàn bộ 53/53 tệp JSON trong 6 bộ bằng chứng `evidence/` đã được đóng dấu chuỗi băm SHA-256 (`VALID` trong `evidence/INDEX.json`); mã hóa SQLite BLOB (`--storage-key-file`) và mỏ neo ký ML-DSA-65 áp dụng cho luồng Zero-Trust và Tab 6 Web UI.

## Thành phần hệ thống

| Phân hệ | Cơ chế kỹ thuật | Vai trò |
| :--- | :--- | :--- |
| **SecAgg+ (tổng hợp an toàn)** | ECDH X25519, PRG AES-256-CTR trên vành $\mathbb{Z}_{2^{64}}$ (lượng tử hóa $2^{44}$), Shamir $(t=2, n=3)$ trên $\mathbb{Z}_p$ với $p = 2^{521}-1$ | Ngăn máy chủ tái tạo ảnh X-quang từ gradient (DLG); phục hồi khi bệnh viện rớt sau khi gửi cập nhật (`after_upload`) và hủy vòng an toàn (`fail-closed`) khi rớt trước khi gửi (`before_upload`) |
| **Phòng vệ đầu độc 3 lớp** | Cắt chuẩn $L_2$ cục bộ ($C = 1.50$, bước F5), kiểm tra chuẩn tổng trên server ($\le \lvert\mathcal{U}\rvert \cdot C$, bước F10), kiểm duyệt trên tập held-out ($\text{ASR} \le 5\%$, bước F12) | Chặn tấn công Backdoor Trojan (trigger 3x3, hệ số phóng đại $\gamma = 10$) ngay cả khi server không thấy từng cập nhật riêng lẻ |
| **Xác thực hậu lượng tử** | ML-DSA-65 (`dilithium-py`) ký bản tin đầu vòng `RoundManifest` (bước F2) và gói phát hành `ModelRelease` (bước F13), bộ đếm phiên bản tăng đơn điệu trong SQLite (NIST SP 800-193) | Chặn sửa tham số vòng huấn luyện (Tamper) và ép nạp lại mô hình cũ (Rollback) |
| **Hạ tầng Zero-Trust mức 1** | Two-Hop mTLS 1.3 + SPIFFE X.509-SVID qua Envoy Gateway, KeyStore AES-256-GCM + Scrypt (`signing.key.enc`), Hash-Chain SHA-256 neo ML-DSA-65 | Xác thực hai chiều giữa các dịch vụ, bảo vệ khóa ký trên đĩa bằng KEK tách biệt và phát hiện sửa log kiểm toán |

Sơ đồ kiến trúc Zero-Trust tương tác (nhấn vào từng thành phần để xem giải thích): [docs/diagrams/mtls_zero_trust_architecture.html](docs/diagrams/mtls_zero_trust_architecture.html).

## Quy ước ký hiệu luồng dữ liệu (F0–F14) và bộ bằng chứng (D1–D8)

Mã nguồn, giao diện demo và báo cáo dùng ký hiệu ngắn `F0` đến `F14` để đánh số 15 bước trong một vòng huấn luyện, và `D1` đến `D8` để phân nhóm các tệp bằng chứng JSON trong `evidence/`. Bấm vào từng mục bên dưới để tra cứu nhanh:

<details>
<summary><strong>Tra cứu 15 bước luồng dữ liệu (F0 đến F14)</strong></summary>

| Mã bước | Tên bước | Mô tả ngắn |
| :--- | :--- | :--- |
| **F0** | Khởi tạo khóa | Sinh cặp khóa ký ML-DSA-65 (mã hóa thành `signing.key.enc`) và chứng thư SPIFFE X.509-SVID |
| **F1** | Đăng ký bệnh viện | 3 bệnh viện đăng ký tham gia vòng huấn luyện với máy chủ điều phối |
| **F2** | Phát hành bản tin vòng | Server lập `RoundManifest` (số vòng, mã băm mô hình, cận $C = 1.50$, phiên bản) và ký ML-DSA-65 |
| **F3** | Tải mô hình & xác minh | Bệnh viện tải $w_t$ và kiểm tra chữ ký ML-DSA-65, mã băm và bộ đếm phiên bản trước khi huấn luyện |
| **F4** | Huấn luyện cục bộ | Huấn luyện `ToyCNN` tại bệnh viện trên ảnh X-quang cục bộ (3 epoch, batch 32, $\text{lr} = 0.01$) |
| **F5** | Cắt chuẩn $L_2$ cục bộ | Trích vector cập nhật $\Delta_i$ và cắt chuẩn $\lVert \Delta_i \rVert_2 \le 1.50$ |
| **F6** | Che mặt nạ SecAgg+ | Áp dụng mặt nạ cặp ECDH X25519 + mặt nạ tự thân trên $\mathbb{Z}_{2^{64}}$ và chia mảnh Shamir $(2, 3)$ |
| **F7** | Tải lên vector đã che | Bệnh viện gửi vector đã che mặt nạ $y_i$ về máy chủ qua kênh mTLS 1.3 |
| **F8** | Tổng hợp an toàn | Máy chủ cộng các $y_i$ modulo $2^{64}$; các mặt nạ cặp tự triệt tiêu về $0$ |
| **F9** | Gỡ mặt nạ & cứu Dropout | Các bệnh viện còn sống gửi mảnh Shamir để khôi phục mặt nạ tự thân và gỡ mặt nạ nút rớt |
| **F10** | Kiểm tra chuẩn tổng | Kiểm tra $\lVert \Delta_{\text{agg}} \rVert_2 \le \lvert\mathcal{U}\rvert \cdot 1.50$; vượt ngưỡng sẽ hủy vòng |
| **F11** | Tạo mô hình ứng viên | Tính ứng viên $w_{\text{cand}} = w_t + \Delta_{\text{agg}} / \lvert\mathcal{U}\rvert$ (chưa ghi đè bản đang dùng) |
| **F12** | Cổng kiểm duyệt mô hình | Đánh giá $w_{\text{cand}}$ trên tập held-out (516 ảnh sạch + 516 ảnh trigger); loại nếu $\text{ASR} > 5\%$ |
| **F13** | Ký & phát hành mô hình | Tăng bộ đếm phiên bản đơn điệu, ký `ModelRelease` bằng ML-DSA-65 và lưu SQLite chống rollback |
| **F14** | Ghi kiểm toán & xóa RAM | Ghi nhật ký vào `evidence/` kèm chuỗi băm SHA-256 và xóa vùng nhớ đệm chứa khóa/seed trong RAM |

</details>

<details>
<summary><strong>Tra cứu 6 bộ bằng chứng thực nghiệm (D1, D2, D3, D6, D7, D8)</strong></summary>

| Mã bộ | Thư mục lưu trữ | Nội dung ghi nhận |
| :--- | :--- | :--- |
| **D1** | `evidence/d1_participants/` | Danh sách bệnh viện tham gia và phân bổ số lượng ảnh qua từng vòng |
| **D2** | `evidence/d2_local_training/` | Kết quả huấn luyện cục bộ (loss, accuracy, thời gian) của từng bệnh viện |
| **D3** | `evidence/d3_secagg/` | Sai số phục hồi tổng SecAgg+, thời gian gỡ mặt nạ và kiểm chứng cứu dropout |
| **D6** | `evidence/d6_privacy_attacks/` | Kết quả tấn công đảo ngược ảnh từ gradient (DLG / Inverting Gradients: SSIM, PSNR và ảnh tái tạo) |
| **D7** | `evidence/d7_robustness_poisoning/` | Kết quả kiểm duyệt phòng vệ Backdoor (F5, F10, F12) và manifest tập held-out |
| **D8** | `evidence/d8_pqc_provenance/` | Tốc độ ký/xác minh ML-DSA-65, 9 kịch bản chặn Tamper/Rollback và nhật ký phát hành |

*Ghi chú: Đánh số gốc theo đề cương dành D4 và D5 cho phương án Homomorphic Encryption (CKKS/BFV), đã loại bỏ khỏi đồ án để hệ thống chạy gọn 100% trên CPU.*

</details>

## Kết quả thực nghiệm

Số liệu đo từ `evidence/ablation/ablation_results.json`, `evidence/d6_privacy_attacks/tv2_dlg_study.json` và `evidence/d8_pqc_provenance/tv2_tamper_rollback_attacks.json` (10 vòng, seed 42, tập test 624 ảnh):

| Kịch bản thực nghiệm | Cơ chế kích hoạt | Clean Acc (%) | Backdoor ASR (%) | DLG SSIM | Kết quả ghi nhận |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **S1. Plain FL** | Không bảo vệ | 83,33% | 0,77% | 0,94 (init) / 0,93 (trained) | Tái tạo rõ ảnh X-quang từ gradient đơn |
| **S2. SecAgg+ và Dropout** | SecAgg+ (X25519 + AES-CTR + Shamir 2/3) | 83,33% | 0,77% | 0,01 (bản che) | TW Huế rớt `after_upload`; sai số phục hồi $1.49 \times 10^{-8}$; unmask 0,94 đến 1,47 ms |
| **S3. SecAgg+ bị Backdoor** | SecAgg+ (tắt F5, F10, F12) | 68,11% | 100,0% | 0,01 (bản che) | TW Huế cấy cửa sau vòng 10 ($\gamma = 10$) |
| **S4. Đầy đủ phòng vệ** | SecAgg+ + F5/F10/F12 + ML-DSA-65 | 84,29% | 1,79% | 0,01 (bản che) | Bước F10 chặn vòng 10 (norm 27,97); bước F12 chặn $\gamma = 1$; PQC chặn 9/9 Tamper/Rollback |

## Cấu trúc thư mục

```text
.
├── README.md                           # Giới thiệu đồ án, quy ước ký hiệu và hướng dẫn chạy
├── requirements.txt                    # Thư viện Python CPU-only
├── pytest.ini                          # Cấu hình bộ kiểm thử pytest
├── sfl.cmd                             # Lệnh chạy nhanh CLI và Web Demo (Windows)
├── docker-compose.yml                  # Compose mặc định (cụm xác minh phát hành F13)
│
├── src/
│   ├── common/                         # Hằng số hợp đồng dùng chung (config.py)
│   ├── crypto/                         # Shamir Z_p, PRG AES-256-CTR, SecAgg+ masking
│   ├── ml/                             # ToyCNN (44.400 params), MedMNIST Non-IID, trainer
│   ├── attacks/                        # DLG / Inverting Gradients, Backdoor Trojan, Rollback
│   ├── federation/                     # Flower server/client, SecAgg+ strategy, driver
│   ├── robustness/                     # Cắt chuẩn L2 (F5), kiểm tra tổng (F10), cổng F12, ablation
│   ├── pqc/                            # ML-DSA-65, KeyStore AES-GCM/Scrypt, SPIFFE CA, provenance
│   └── infra/                          # Web Demo Console (web_ui.py), CLI, mTLS release, audit
│
├── docker/
│   ├── Dockerfile                      # Multi-stage CPU image (verifier và training)
│   ├── compose.tv3.yml                 # Cụm xác minh phát hành (4 container)
│   ├── compose.flower.yml              # Cụm Flower SecAgg+ (4 container)
│   ├── compose.zero_trust.yml          # Cụm Zero-Trust 10 container (Envoy, Sidecars, mTLS, KEK)
│   └── envoy/                          # Cấu hình Envoy Gateway và Sidecar (TLS 1.3 + SPIFFE)
│
├── scripts/                            # Script thực nghiệm, chuẩn bị Zero-Trust, demo CLI
├── experiments/                        # Bộ chạy ablation và baseline Trimmed Mean
├── models/scenarios/                   # Trọng số mẫu phục vụ kiểm chứng nhanh trên Web UI
├── evidence/                           # 6 bộ bằng chứng (53/53 tệp SHA-256 Hash-Chain), plots & INDEX.json
├── tests/                              # Bộ kiểm thử tự động (220+ test cases)
├── docs/                               # Báo cáo LaTeX, sơ đồ kiến trúc HTML, đề cương gốc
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
2. **Backdoor & F5–F12**: kiểm tra ảnh gắn trigger 3x3, cắt chuẩn $L_2$, cận động F10 và cổng kiểm duyệt F12.
3. **Chạy 1 Vòng FL**: huấn luyện trực tiếp 3 bệnh viện trên CPU.
4. **Hậu Lượng Tử**: ký/xác minh ML-DSA-65, chặn Tamper/Rollback và kiểm tra xóa RAM.
5. **Docker & Audit**: kiểm toán 6 bộ bằng chứng trong `evidence/` và chạy cụm Docker xác minh phát hành.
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
| **TV3** | Phòng vệ đầu độc, ML-DSA-65, Zero-Trust mTLS, Docker và Web UI | `src/pqc/`, `src/robustness/`, `src/infra/`, `docker/`, `evidence/` |
