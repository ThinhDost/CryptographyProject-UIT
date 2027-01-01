# KIẾN TRÚC FEDERATED LEARNING BẢO MẬT SỬ DỤNG GIAO THỨC SECAGG+, PHÒNG VỆ ĐA TẦNG POISONING VÀ XÁC THỰC HẬU LƯỢNG TỬ ML-DSA (NIST FIPS 204)

> **Môn học:** NT219 / NT2205 — Mật mã học và Ứng dụng  
> **Đơn vị:** Khoa Mạng máy tính & Truyền thông — Trường Đại học Công nghệ Thông tin (ĐHQG-HCM)  
> **Đề tài:** Topic 23 — Đề tài Hẹp 1 (Phiên bản Đồ án Môn học 3 Tín chỉ, 12 tuần liên tục)  
> **Khả lập:** 100% trên CPU Laptop thông thường (không cần GPU chuyên dụng)  
> 📖 **Dành cho Thành viên:** Xem quy tắc làm việc nhóm tại [CONTRIBUTING.md](CONTRIBUTING.md)  
> 🤖 **Dành cho AI Agents:** Xem đặc tả bối cảnh và quy tắc vận hành tại [AGENTS.md](AGENTS.md)  
> 📋 **Kế hoạch Đề tài 12 tuần:** Xem chi tiết tại [docs/spec/Ke_Hoach_Do_An_Mon_Hoc_12_Tuan_De_Tai_Hep_1.md](docs/spec/Ke_Hoach_Do_An_Mon_Hoc_12_Tuan_De_Tai_Hep_1.md)

---

## 📌 1. TỔNG QUAN ĐỀ TÀI & BỐI CẢNH THỰC TIỄN

### 1.1. Bối cảnh Liên minh Y tế 3 Bệnh viện
Trong bài toán y tế bảo vệ quyền riêng tư hồ sơ bệnh án (tuân thủ HIPAA, GDPR), ba bệnh viện lớn tại Việt Nam cùng tham gia huấn luyện phân tán mô hình AI chẩn đoán viêm phổi trên tập dữ liệu chuẩn hóa quốc tế **MedMNIST (PneumoniaMNIST 28x28 grayscale, ~5 MB)**:
- **Client 1 — Bệnh viện Bạch Mai (Hà Nội):** Phân bổ 1.930 ảnh train (41.0%).
- **Client 2 — Bệnh viện Chợ Rẫy (TP.HCM):** Phân bổ 1.930 ảnh train (41.0%).
- **Client 3 — Bệnh viện Trung ương Huế (Huế):** Phân bổ 848 ảnh train (18.0%) — Giả định là node bị tấn công Byzantine cấy backdoor hoặc rớt mạng (Dropout).

Chỉ tập **train (4.708 ảnh)** được chia cho bệnh viện; tập **val (524)** giữ riêng cho cổng F12 và tập **test (624)** chỉ dùng để đánh giá. Dữ liệu phân bổ không đồng nhất **Non-IID theo phân phối Dirichlet $\alpha = 0.5$**. Các bệnh viện tuyệt đối không gửi ảnh gốc về Máy chủ Trung tâm (Bộ Y tế) mà chỉ trao đổi vector cập nhật mô hình.

```
+---------------------------------------------------------------------------------------------------+
|               BỐI CẢNH THỰC TIỄN: LIÊN MINH Y TẾ 3 BỆNH VIỆN TRÊN PNEUMONIAMNIST                  |
+---------------------------------------------------------------------------------------------------+
|  BỆNH VIỆN BẠCH MAI (Hà Nội)      BỆNH VIỆN CHỢ RẪY (TP.HCM)       BỆNH VIỆN TW HUẾ (Huế)         |
|  - Mẫu: 1.930 ảnh (41.0%)         - Mẫu: 1.930 ảnh (41.0%)         - Mẫu: 848 ảnh (18.0%)         |
|  - Non-IID Dirichlet alpha=0.5    - Non-IID Dirichlet alpha=0.5    - Non-IID Dirichlet alpha=0.5  |
|  - Trạng thái: TRUNG THỰC         - Trạng thái: TRUNG THỰC         - Trạng thái: PHẢN BỘI / RỚT   |
+-----------------------------------+--------------------------------+------------------------------+
                                \                  |                  /
                                 \                 |                 /
                                  v                v                v
                       +-------------------------------------------------------+
                       |        MÁY CHỦ BỘ Y TẾ (FEDERATED ORCHESTRATOR)       |
                       | - Semi-honest (Honest-but-Curious)                    |
                       | - Điều phối Giao thức SecAgg+ & Phòng vệ Đa tầng      |
                       | - Mô hình Toy CNN: 44.400 tham số float32 (~173.4 KB)  |
                       +-------------------------------------------------------+
```

### 1.2. Mô hình Đe dọa Đa Chiều (Threat Model)
1. **Semi-honest Server:** Máy chủ tò mò trích xuất gradient thô để tái tạo ảnh phổi bệnh nhân qua thuật toán **DLG (Deep Leakage from Gradients)**.
2. **Malicious Client (TW Huế):** Cấy cửa sau **Backdoor Trojan** (trigger 3x3 pixel) kết hợp khuếch đại vector $\gamma=10$ (**Constrain-and-Scale**), hoặc cố tình **ngắt mạng (Dropout)** trước khi nộp khóa giải mã.
3. **Quantum & Network Adversary:** Nghe lén, can thiệp tham số cấu hình (Tamper Attack), hoặc ép nạp lại mô hình cũ có lỗ hổng (Rollback Attack).

---

## 🏛️ 2. KIẾN TRÚC 3 TRỤ CỘT CỐT LÕI

```
+---------------------------------------------------------------------------------------------------+
|                        KIẾN TRÚC 3 TRỤ CỘT ĐỀ TÀI HẸP 1 (BẢN ĐỒ ÁN MÔN HỌC)                       |
+-----------------------------------+-------------------------------+-------------------------------+
|             TRỤ CỘT 1             |           TRỤ CỘT 2           |           TRỤ CỘT 3           |
|       SECAGG+ GIAO THỨC LÕI       |   PHÒNG VỆ ĐA TẦNG POISONING  |   PQC CONTROL PLANE FIPS 204  |
+-----------------------------------+-------------------------------+-------------------------------+
| * Thỏa thuận khóa ECDH X25519     | * F5: Local L2 Norm Clipping  | * ML-DSA-65 (dilithium-py)    |
| * PRG AES-256-CTR tự triệt tiêu   | * F10: Aggregate Norm Verify  | * Ký số Round Manifest (F2)   |
| * Double-Masking chống Dropout    | * F12: Held-out Validation    | * Ký số Model Release (F13)   |
| * Shamir Secret Sharing (t=2,n=3) | * Chống Constrain-and-Scale   | * Monotonic Anti-Rollback     |
+-----------------------------------+-------------------------------+-------------------------------+
```

### 2.1. Luận cứ Kỹ thuật Loại bỏ 100% Homomorphic Encryption (HE)
Đề tài loại bỏ Homomorphic Encryption (CKKS/BFV) để bảo đảm đồ án chạy mượt mà 100% trên CPU laptop:
1. **Dãn nở nhỏ:** CKKS làm vector 177,6 KB phình to gấp 25–30 lần (~5 MB/round theo tài liệu tham khảo). SecAgg+ giữ nguyên 44.400 phần tử; mỗi phần tử đã che là một số nguyên 64 bit, tức 355,2 KB (gấp 2 lần float32).
2. **Tốc độ tính toán vượt trội:** Thời gian gỡ mặt nạ (Unmasking) đo thực tế trong `evidence/d3_secagg/corpus_d3_secagg.json` chỉ mất **0,94 – 1,47 ms** (so với 15–20 giây tính toán đa thức của HE trên CPU).
3. **Chịu lỗi Dropout thanh thoát:** Giải quyết rớt mạng sau khi tải lên bằng nội suy Lagrange của Shamir Secret Sharing ($t=2, n=3$) trên trường nguyên tố Mersenne $\mathbb{Z}_p$ với $p = 2^{521}-1$ (đủ chứa bí mật 256-bit; bản đầu 31-bit $2^{31}-1$ chỉ giữ làm bộ test tham chiếu).
4. **Mặt nạ số nguyên modulo $2^{64}$:** $\Delta_i$ được lượng tử hóa dấu phẩy tĩnh (hệ số $2^{44}$) rồi cộng mặt nạ `uint64` phân bố đều từ AES-256-CTR. Mặt nạ triệt tiêu chính xác; `test_modular_masking_indistinguishability` xác nhận server chỉ đoán đúng khoảng 50% khi biết trước hai bản cập nhật (bản cũ dùng mặt nạ số thực: 82% sau một vòng, 100% sau mười vòng).

### 2.2. Kiến trúc Zero-Trust (mTLS 1.3 + SPIFFE + KEK Envelope Encryption + Hash-Chain)
Bổ sung trên nền tảng SecAgg+ và ML-DSA-65, hạ tầng Zero-Trust mức 1 đã được hiện thực hóa và kiểm thử tự động trong `tests/test_zero_trust_security.py`:
- **SPIFFE X.509-SVID PKI (`src/pqc/spiffe_ca.py`):** Cấp chứng thư ngắn hạn gắn định danh `spiffe://fl.uit/bv/{bach-mai,cho-ray,tw-hue}`, `spiffe://fl.uit/gw/envoy`, `spiffe://fl.uit/srv/{flower,release}`.
- **Two-Hop mTLS 1.3 (`docker/compose.zero_trust.yml`, `docker/envoy/*.yaml`, `src/infra/release_server.py`, `src/infra/release_client.py`):** Envoy Gateway đứng giữa `consortium_net` và `internal_backend` (`internal: true`), xác thực chéo TLS 1.3 + kiểm tra SPIFFE URI allowlist; cụm đã chạy đủ ba vòng huấn luyện trên một máy, chặn client không chứng thư, CA lạ, SPIFFE ID ngoài danh sách và TLS 1.2 (`evidence/zero_trust_cluster/cluster_run.json`).
- **Secure Storage & KEK (`src/pqc/keystore.py`, `src/pqc/provision.py`, `src/pqc/provenance.py`):** Khóa ký ML-DSA-65 được mã hóa trên đĩa thành `signing.key.enc` bằng **AES-256-GCM** với KEK 256-bit dẫn xuất qua **Scrypt** từ bí mật tách biệt ngoài repo (`/run/secrets/fl_kek`), mở khóa trong RAM khi ký và ghi đè zeroize sau khi dùng; hỗ trợ mã hóa BLOB SQLite và chuỗi băm kiểm toán SHA-256 có neo ký ML-DSA-65 (`src/infra/corpus_recorder.py`).

---

## 👥 3. MA TRẬN PHÂN VAI 3 THÀNH VIÊN & CODE OWNERSHIP

| Thành viên | Vai trò & Trọng tâm | Thư mục & File Code Phụ trách | Sản phẩm Bàn giao Cụ thể |
| :--- | :--- | :--- | :--- |
| **TV1** *(Lead)* | **Kiến trúc Mật mã & Lõi SecAgg+** | `src/crypto/`<br>`src/common/config.py`<br>`src/federation/strategy/`<br>`src/federation/server.py` | - Module Shamir Secret Sharing trên $\mathbb{Z}_p$ sai số $= 0$.<br>- Lõi Pairwise Masking ECDH X25519 + AES-CTR.<br>- Cơ chế cứu Dropout qua Shamir Lagrange.<br>- Chương 1, 2, 3 Báo cáo Kỹ thuật UIT. |
| **TV2** | **ML Pipeline & Tấn công Đối kháng** | `src/ml/`<br>`src/attacks/`<br>`src/federation/client.py`<br>`scripts/demo_attack_defense.py` | - Pipeline MedMNIST Non-IID Dirichlet $\alpha=0.5$.<br>- Mạng Toy CNN PyTorch chuẩn 44.400 tham số.<br>- Script tấn công DLG tái tạo ảnh phổi (SSIM $\ge 0.85$).<br>- Script cấy Backdoor Trojan ($\gamma=10$, ASR $\ge 90\%$).<br>- Chương 4, 5 Báo cáo Kỹ thuật UIT. |
| **TV3** | **Hạ tầng, Phòng vệ & PQC FIPS 204** | `src/pqc/`<br>`src/robustness/`<br>`src/infra/`<br>`docker/`<br>`evidence/` | - Module ký/verify hậu lượng tử ML-DSA-65 (pure Python).<br>- L2 Clipping (F5), Norm Check (F10), Validation Gate (F12).<br>- Hệ thống ghi nhận 5 bộ Evidence Corpus (JSON).<br>- Cụm Docker Compose 4 containers chạy 1-click CPU.<br>- Chương 6, 7 Báo cáo Kỹ thuật & Slide UIT. |

---

## 📊 4. MA TRẬN 4 KỊCH BẢN VÀNG (KẾT QUẢ THỰC NGHIỆM TỪ `evidence/`)

Toàn bộ số liệu dưới đây được trích trực tiếp từ `evidence/ablation/ablation_results.json`, `evidence/d6_privacy_attacks/tv2_dlg_study.json`, và `evidence/d8_pqc_provenance/tv2_tamper_rollback_attacks.json` (10 vòng, seed 42, tập test 624 ảnh PneumoniaMNIST):

| Kịch bản Thực nghiệm Vàng | Bảo mật Gộp (In-Processing) | Phòng vệ Đầu độc (Robustness) | Xác thực PQC F2/F13 | Clean Acc (%) | Backdoor ASR (%) | Inverting Gradients SSIM | Ghi chú thực nghiệm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **S1. Baseline Plain FL** | Không (Plaintext) | Không | Không | **83,33%** | **0,77%** | **0,94** *(init)* / **0,93** *(trained)* | Lộ rõ ảnh X-quang khi tấn công gradient đơn |
| **S2. SecAgg+ & Cứu Dropout** | SecAgg+ (X25519 + AES-CTR + Shamir 2/3) | Không | Không | **83,33%** | **0,77%** | **0,01** *(bản đã che)* / **0,41** *(tổng)* | Huế rớt sau upload; khôi phục sai số $1{,}49 \times 10^{-8}$ |
| **S3. SecAgg+ bị Backdoor Trojan** | SecAgg+ (Server bị mù từng $\Delta_i$) | Không | Không | **68,11%** | **100,0%** | **0,01** *(bản đã che)* | TW Huế tấn công vòng 10 ($\gamma=10$) |
| **S4. Toàn diện Kiến trúc Đề xuất** | SecAgg+ | F5 ($C=1{,}5$) + F10 ($\le 4{,}5$) + F12 (Gate 516 ảnh) | ML-DSA-65 + SQLite Anti-Rollback (**9/9 bị chặn**) | **84,29%** | **1,79%** *(lỗi nền vòng 9)* | **0,01** *(bản đã che)* | F10 hủy vòng 10 (norm 27,97); F12 chặn $\gamma=1$ (norm 2,95) |

---

## 📁 5. CẤU TRÚC THƯ MỤC DỰ ÁN

```
├── .gitignore                          # Loại trừ venv, cache, model checkpoints nặng
├── README.md                           # Tài liệu kỹ thuật tổng quan và hướng dẫn dự án
├── requirements.txt                    # Thư viện Python chuẩn CPU (torch, medmnist, flwr, dilithium-py, ...)
├── docker-compose.yml                  # Điều phối 4 containers (1 server + 3 clients) trên CPU
├── docker/                             # Cấu hình containerization
│   └── Dockerfile                      # Image python:3.10-slim tinh gọn (< 800 MB)
├── src/                                # Toàn bộ mã nguồn hệ thống
│   ├── common/                         # Khế ước dữ liệu & hằng số toàn cục (Contract-First)
│   │   └── config.py                   # Cấu hình chuẩn cho cả 3 thành viên
│   ├── crypto/                         # [TV1] Shamir math, ECDH X25519, PRG AES-CTR, SecAgg+
│   ├── ml/                             # [TV2] Toy CNN, MedMNIST loader, Local trainer, Clipping
│   ├── federation/                     # [TV1 + TV2] Flower Server, HospitalClient, Strategies
│   ├── attacks/                        # [TV2] Tấn công DLG, Backdoor Trojan, Rollback attack
│   ├── robustness/                     # [TV3] Norm check, Held-out Validation Gate, Ablation
│   ├── pqc/                            # [TV3] Chữ ký số hậu lượng tử ML-DSA-65 (NIST FIPS 204)
│   └── infra/                          # [TV3] Logging có cấu trúc, Benchmarking, Evidence logger
├── tests/                              # Bộ kiểm thử tự động (Unit Tests & Integration Tests)
├── scripts/                            # Các kịch bản chạy thử nghiệm và Live Demo 4 Màn
├── experiments/                        # Thử nghiệm bóc tách thành phần (Ablation runner)
├── evidence/                           # Lưu trữ 5 Evidence Corpus (định dạng JSON chuẩn)
│   ├── d1_participants/                # Corpus D1: Thông tin và phân bổ mẫu bệnh viện
│   ├── d2_local_training/              # Corpus D2: Lịch sử hội tụ loss/acc cục bộ
│   ├── d3_secagg/                      # Corpus D3: Benchmark tính toán mặt nạ & unmasking
│   ├── d6_privacy_attacks/             # Corpus D6: Ảnh tái tạo DLG và chỉ số SSIM/PSNR
│   ├── d7_robustness_poisoning/        # Corpus D7: Chi tiết phòng vệ Backdoor & Gate
│   └── d8_pqc_provenance/              # Corpus D8: Chữ ký ML-DSA và Monotonic Counter
└── docs/                               # Tài liệu học thuật, bản thảo báo cáo UIT và biểu đồ IEEE
```

---

## 🚀 6. HƯỚNG DẪN BẮT ĐẦU NHANH (QUICK START)

### Cách 1: Chạy trực tiếp trên máy tính cá nhân (Khuyên dùng cho phát triển)

1. **Khởi tạo môi trường ảo Python 3.10 hoặc 3.11:**
   ```bash
   python -m venv .venv
   # Trên Windows:
   .venv\Scripts\activate
   # Trên Linux/macOS:
   source .venv/bin/activate
   ```

2. **Cài đặt các gói phụ thuộc:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Chạy kiểm thử hệ thống ban đầu:**
   ```bash
   pytest tests/
   ```

### Cách 2: Khởi chạy Cụm Docker Compose

**A. Cụm Flower SecAgg+ cơ bản (đã tách khóa ký khỏi 3 bệnh viện):**
```powershell
$env:TV1_RUN = (Resolve-Path .\checkpoint\flower-run).Path
docker compose -f docker/compose.flower.yml up --build --abort-on-container-exit
```

**B. Cụm Zero-Trust mức 1 (Two-Hop mTLS 1.3 + SPIFFE + Envoy Gateway + KEK AES-256-GCM + Hash-Chain):**
```powershell
# 1. Chuẩn bị thư mục chạy cách ly (tạo SPIFFE PKI + signing.key.enc; KEK nằm ngoài repo)
python scripts/prepare_zero_trust_run.py --out checkpoint/zt-run --kek-secret C:\secrets\fl_kek.secret

# 2. Khởi chạy cụm 3 vùng (consortium_net -> envoy-gateway -> internal_backend)
$env:ZT_RUN = (Resolve-Path .\checkpoint\zt-run).Path
$env:FL_KEK_FILE = "C:\secrets\fl_kek.secret"
docker compose -f docker/compose.zero_trust.yml up --build

# 3. Dừng và xóa kho phát hành cũ trước lần chạy sau (chứng thư chỉ có hạn 24 giờ)
docker compose -f docker/compose.zero_trust.yml down -v
```
Cần thêm `initial.npy`, `reference.npy`, `heldout.npz` trong `checkpoint/zt-run/server-inputs` (hoặc truyền `--inputs-from`). Với Docker Compose, tệp KEK được gắn từ đĩa máy chủ; chỉ Docker Swarm mới đặt secret trên tmpfs.

---

## 🔀 7. QUY CHUẨN CỘNG TÁC GIT CHO 3 THÀNH VIÊN (GITFLOW)

> 💡 **Dành cho các thành viên:** Vui lòng đọc kỹ cẩm nang chi tiết tại [CONTRIBUTING.md](CONTRIBUTING.md) để nắm trọn vẹn quy trình onboarding từ A-Z, ba quy tắc vàng, quy chuẩn commit và hướng dẫn tạo Pull Request.

Nhóm áp dụng mô hình phân nhánh nghiêm ngặt để đảm bảo 3 thành viên làm việc song song mà không gây xung đột mã nguồn:

### 7.1. Sơ đồ Nhánh Git
- `main`: Nhánh ổn định, chỉ chứa code đã hoàn thiện và được kiểm thử toàn diện.
- `develop`: Nhánh tích hợp chính.
- `feature/tv1-crypto`: Không gian làm việc riêng của **TV1** (chỉ sửa trong `src/crypto/` và `src/federation/strategy/`).
- `feature/tv2-ml-attacks`: Không gian làm việc riêng của **TV2** (chỉ sửa trong `src/ml/`, `src/attacks/` và `src/federation/client.py`).
- `feature/tv3-infra-pqc`: Không gian làm việc riêng của **TV3** (chỉ sửa trong `src/pqc/`, `src/robustness/` và `src/infra/`).

### 7.2. Lệnh chuyển nhánh làm việc cho từng thành viên:
```bash
# Dành cho Thành viên 1:
git checkout feature/tv1-crypto

# Dành cho Thành viên 2:
git checkout feature/tv2-ml-attacks

# Dành cho Thành viên 3:
git checkout feature/tv3-infra-pqc
```

### 7.3. Quy tắc Vàng khi Commit & Pull Request:
1. **Contract-First:** Tuyệt đối không tự ý sửa đổi file `src/common/config.py` khi chưa thảo luận và được sự đồng thuận của cả 3 thành viên.
2. **Quy tắc Đối soát chéo (Cross-Verification):** Mọi PR vào `develop` bắt buộc phải có ít nhất 1 thành viên khác review và chạy đối soát chéo (ví dụ: TV2 review code SecAgg+ của TV1 bằng script DLG; TV3 review code Backdoor của TV2 bằng Validation Gate).

---

## 🔗 8. LIÊN KẾT REPO LÊN GITHUB REMOTE

Repository chính thức của nhóm tại GitHub:
`https://github.com/ThinhDost/CryptographyProject-UIT.git`

Lệnh đồng bộ toàn bộ các nhánh lên GitHub:
```bash
git remote set-url origin https://github.com/ThinhDost/CryptographyProject-UIT.git
git push -u origin main
git push origin develop
git push origin feature/tv1-crypto
git push origin feature/tv2-ml-attacks
git push origin feature/tv3-infra-pqc
```

---

## 📚 9. DANH MỤC HỌC LIỆU & NGUỒN THAM KHẢO CHÍNH
1. **Dan Boneh & Victor Shoup:** *A Graduate Course in Applied Cryptography* (Shamir Secret Sharing & Zeroization).
2. **NIST FIPS 204 (13/8/2024):** *Module-Lattice-Based Digital Signature Standard (ML-DSA)*.
3. **J. H. Bell et al. (ACM CCS 2020):** *Secure Single-Server Aggregation with Robustness to Dropping Out (SecAgg+)*.
4. **Ligeng Zhu et al. (NeurIPS 2019):** *Deep Leakage from Gradients (DLG)*.
5. **Eugene Bagdasaryan et al. (AISTATS 2020):** *How To Backdoor Federated Learning (Constrain-and-Scale)*.
6. **Jiancheng Yang et al. (Nature Scientific Data 2023):** *MedMNIST v2 - A large-scale lightweight benchmark for 2D biomedical image classification*.
