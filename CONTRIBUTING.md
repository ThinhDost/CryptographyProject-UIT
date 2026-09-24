# 📘 CẨM NANG HƯỚNG DẪN THÀNH VIÊN & QUY TẮC LÀM VIỆC NHÓM
## ĐỒ ÁN MÔN HỌC: MẬT MÃ HỌC VÀ ỨNG DỤNG (NT219 / NT2205) — UIT
### Đề tài: Secure Federated Learning with SecAgg+, Poisoning Robustness & Post-Quantum ML-DSA (Topic 23)

---

Chào mừng bạn đến với không gian làm việc kỹ thuật của nhóm!  
Tài liệu này được biên soạn nhằm giúp cả 3 thành viên (**TV1: Crypto Lead**, **TV2: ML & Attacks**, **TV3: Infra & PQC**) nhanh chóng bắt nhịp, thiết lập môi trường cá nhân, nắm vững quy chuẩn lập trình và quy trình cộng tác Git để hoàn thành xuất sắc đồ án trong 12 tuần mà không gặp xung đột mã nguồn.

---

## 🧭 MỤC LỤC
1. [Bắt đầu Nhanh từ A đến Z (Onboarding Guide)](#1-bắt-đầu-nhanh-từ-a-đến-z-onboarding-guide)
2. [Ma trận Phân vai & Quyền Sở hữu Mã nguồn (Code Ownership)](#2-ma-trận-phân-vai--quyền-sở-hữu-mã-nguồn-code-ownership)
3. [Ba Quy Tắc Vàng Bắt Buộc Tuân Thủ](#3-ba-quy-tắc-vàng-bắt-buộc-tuân-thủ)
4. [Quy chuẩn Git & Quy trình Làm việc Hàng ngày (Daily Git Workflow)](#4-quy-chuẩn-git--quy-trình-làm-việc-hàng-ngày-daily-git-workflow)
5. [Quy chuẩn Đặt tên Commit & Tạo Pull Request (PR)](#5-quy-chuẩn-đặt-tên-commit--tạo-pull-request-pr)
6. [Lộ trình 12 Tuần & Các Điểm Chạm Tích Hợp (T1 → T8)](#6-lộ-trình-12-tuần--các-điểm-chạm-tích-hợp-t1--t8)
7. [Xử lý Sự cố Thường Gặp (Troubleshooting FAQ)](#7-xử-lý-sự-cố-thường-gặp-troubleshooting-faq)

---

## 🚀 1. BẮT ĐẦU NHANH TỪ A ĐẾN Z (ONBOARDING GUIDE)

Khi mới tham gia vào repo, mỗi thành viên thực hiện tuần tự 4 bước sau trên máy tính của mình:

### Bước 1: Clone Repository về máy tính cá nhân
Mở Terminal / PowerShell và chạy:
```bash
git clone https://github.com/ThinhDost/CryptographyProject-UIT.git
cd CryptographyProject-UIT
```

### Bước 2: Tạo môi trường ảo Python (Khuyên dùng Python 3.10 hoặc 3.11)
```bash
# Tạo môi trường ảo:
python -m venv .venv

# Kích hoạt môi trường:
# Trên Windows:
.venv\Scripts\activate
# Trên Linux / macOS:
source .venv/bin/activate

# Nâng cấp pip và cài đặt thư viện:
pip install --upgrade pip
pip install -r requirements.txt
```

### Bước 3: Kiểm tra tính sẵn sàng của hệ thống
Chạy bộ kiểm thử kiểm tra hợp đồng giao diện cấu hình ban đầu:
```bash
python -m unittest tests/test_config.py
```
> ✅ **Kết quả đạt chuẩn:** Hệ thống in ra `Ran 6 tests ... OK`.

### Bước 4: Chuyển sang nhánh làm việc cá nhân
Nhóm đã tạo sẵn 3 nhánh riêng cho từng thành viên. Bạn thuộc vai trò nào thì chuyển sang nhánh đó:
```bash
# Nếu bạn là TV1 (Kiến trúc Mật mã & SecAgg+):
git checkout feature/tv1-crypto

# Nếu bạn là TV2 (Pipeline Học máy & Tấn công):
git checkout feature/tv2-ml-attacks

# Nếu bạn là TV3 (Hạ tầng, Phòng vệ & PQC):
git checkout feature/tv3-infra-pqc
```

---

## 👥 2. MA TRẬN PHÂN VAI & QUYỀN SỞ HỮU MÃ NGUỒN (CODE OWNERSHIP)

Để triệt tiêu 100% rủi ro merge conflicts (xung đột mã nguồn), nhóm áp dụng nguyên tắc: **Mỗi thành viên là "Chủ sở hữu duy nhất" của các thư mục được phân công.**

```
                               CÂY THƯ MỤC & PHÂN QUYỀN SỞ HỮU
src/
├── common/             <--- [DÙNG CHUNG] Đóng băng, chỉ sửa khi họp cả 3 thành viên
├── crypto/             <--- [TV1 TOÀN QUYỀN] Toán Shamir, ECDH X25519, PRG, SecAgg+
├── ml/                 <--- [TV2 TOÀN QUYỀN] Toy CNN, MedMNIST loader, Local trainer
├── attacks/            <--- [TV2 TOÀN QUYỀN] Tấn công DLG, Backdoor Trojan, Rollback
├── federation/
│   ├── server.py       <--- [TV1 PHỤ TRÁCH] Orchestrator và gộp SecAgg+
│   ├── strategy/       <--- [TV1 PHỤ TRÁCH] Plain FedAvg & SecAgg+ Strategy
│   └── client.py       <--- [TV2 PHỤ TRÁCH] Flower HospitalClient
├── robustness/         <--- [TV3 TOÀN QUYỀN] L2 Norm check, Validation Gate, Ablation
├── pqc/                <--- [TV3 TOÀN QUYỀN] Chữ ký số ML-DSA-65 (NIST FIPS 204)
└── infra/              <--- [TV3 TOÀN QUYỀN] Benchmark, Logger, 5 Evidence Corpus
```

### Chi tiết Phân công:

| Thành viên | Vai trò | Không gian Code | Sản phẩm Bàn giao Trọng tâm |
| :--- | :--- | :--- | :--- |
| **TV1** *(Lead)* | **Crypto Architecture & SecAgg+ Core** | `src/crypto/`<br>`src/federation/server.py`<br>`src/federation/strategy/` | 1. Toán Shamir trên $\mathbb{Z}_p$ sai số $= 0$.<br>2. Bắt tay ECDH X25519 + AES-CTR PRG triệt tiêu mặt nạ.<br>3. Cơ chế cứu node rớt mạng (Dropout Recovery).<br>4. Viết Chương 1, 2, 3 Báo cáo Kỹ thuật UIT. |
| **TV2** | **ML Pipeline & Adversarial Attacks** | `src/ml/`<br>`src/attacks/`<br>`src/federation/client.py`<br>`scripts/` | 1. Pipeline nạp MedMNIST Non-IID Dirichlet $\alpha=0.5$.<br>2. Mạng Toy CNN PyTorch đúng 44.400 tham số.<br>3. Tấn công DLG tái tạo ảnh phổi (SSIM $\ge 0.85$).<br>4. Tấn công Backdoor Trojan ($\gamma=10$, ASR $\ge 90\%$).<br>5. Viết Chương 4, 5 Báo cáo Kỹ thuật UIT. |
| **TV3** | **Infra, Robustness & PQC Engineer** | `src/pqc/`<br>`src/robustness/`<br>`src/infra/`<br>`docker/`<br>`evidence/` | 1. Chữ ký số hậu lượng tử ML-DSA-65 FIPS 204.<br>2. L2 Clipping (F5), Norm Check (F10), Validation Gate (F12).<br>3. Hệ thống ghi 5 Evidence Corpus (JSON chuẩn schema).<br>4. Cụm Docker Compose 4 containers 1-click.<br>5. Slide thuyết trình, Chương 6, 7 Báo cáo Kỹ thuật. |

---

## 🏆 3. BA QUY TẮC VÀNG BẮT BUỘC TUÂN THỦ

### 🟡 Quy tắc 1: Thiết kế Giao diện Khế ước trước (Contract-First Interface)
- Tệp `src/common/config.py` là **Bản Khế ước Tối cao** của hệ thống.
- Chứa các hằng số không được phép thay đổi tùy tiện: kích thước vector `44400`, ngưỡng clipping `C = 1.5`, số nguyên tố Mersenne `PRIME_MERSENNE_31 = 2^31 - 1`, ngưỡng Shamir `t=2, n=3`.
- **Nếu cần bổ sung hằng số mới:** Phải trao đổi trong nhóm trước khi chỉnh sửa.

### 🟡 Quy tắc 2: Đối soát Chéo Bắt buộc (Cross-Verification)
- Thành viên này viết mã tấn công để kiểm chứng phòng tuyến của thành viên kia:
  - **TV2** dùng thuật toán DLG "bắn phá" vector mặt nạ của **TV1** để chứng minh SecAgg+ bảo vệ an toàn (SSIM tụt về $< 0.08$ - nhiễu tuyết).
  - **TV3** kích hoạt rào chắn Held-out Validation Gate để chặn đứng trigger Backdoor Trojan do **TV2** cấy vào (đè bẹp ASR từ $93.4\%$ xuống còn $3.2\%$).
- Khi một thành viên tạo Pull Request, ít nhất một thành viên còn lại phải kéo code về chạy thử nghiệm đối soát chéo trước khi bấm **Approve**.

### 🟡 Quy tắc 3: Thu thập Bằng chứng Khoa học (Evidence Retention)
- Tuyệt đối **KHÔNG** in số liệu trôi nổi ra màn hình terminal rồi tắt đi.
- Mọi thử nghiệm đều phải được lưu trữ dưới dạng các tệp JSON chuẩn vào thư mục `evidence/` thuộc 5 bộ Evidence Corpus (D1, D2, D3, D6, D7, D8).
- Đây là "bằng chứng thép" nộp kèm mã nguồn để giảng viên và Hội đồng chấm điểm thực nghiệm.

---

## 🔄 4. QUY CHUẨN GIT & QUY TRÌNH LÀM VIỆC HÀNG NGÀY

### Chu trình 5 bước mỗi ngày của thành viên:

```
[BƯỚC 1: Bắt đầu ngày mới]
  git checkout feature/tvX-...
  git pull origin develop             <-- Cập nhật code mới nhất từ nhóm

[BƯỚC 2: Viết code & Unit test]
  Viết code trong thư mục phụ trách
  Chạy test cục bộ đảm bảo không lỗi

[BƯỚC 3: Lưu trữ thay đổi]
  git status
  git add .
  git commit -m "feat(module): mô tả ngắn gọn việc vừa làm"

[BƯỚC 4: Đẩy lên nhánh cá nhân trên GitHub]
  git push origin feature/tvX-...

[BƯỚC 5: Tạo Pull Request (PR)]
  Lên GitHub tạo PR từ nhánh feature/tvX-... vào nhánh develop
```

> [!CAUTION]
> **Hai điều TUYỆT ĐỐI CẤM:**
> 1. **KHÔNG BAO GIỜ** dùng lệnh `git push --force` lên bất kỳ nhánh nào.
> 2. **KHÔNG BAO GIỜ** push code trực tiếp vào 2 nhánh `main` và `develop`!

---

## 🏷️ 5. QUY CHUẨN ĐẶT TÊN COMMIT & PULL REQUEST

### Cú pháp Commit chuẩn quốc tế (Conventional Commits):
```
<loại-thay-đổi>(<phạm-vi>): <mô tả ngắn bằng tiếng Việt hoặc tiếng Anh>
```

**Các tiền tố quy định:**
- `feat`: Khi viết tính năng hoặc module mới.
  - *Ví dụ:* `feat(crypto): implement Shamir secret sharing on Z_p`
  - *Ví dụ:* `feat(ml): add MedMNIST Non-IID Dirichlet partition`
- `fix`: Khi sửa lỗi mã nguồn hoặc công thức toán.
  - *Ví dụ:* `fix(robustness): correct L2 clipping tensor dimension`
- `test`: Khi viết thêm unit test.
  - *Ví dụ:* `test(crypto): add 1000 random testcases for Lagrange interpolation`
- `docs`: Khi cập nhật tài liệu, README hoặc báo cáo.
  - *Ví dụ:* `docs(guidelines): add onboarding guide for team members`
- `refactor`: Khi tối ưu hóa lại code mà không thay đổi chức năng.
  - *Ví dụ:* `refactor(secagg): optimize matrix multiplication for unmasking`

### Mẫu mô tả khi tạo Pull Request (PR) trên GitHub:
```markdown
### 📝 Tóm tắt thay đổi:
- Đã hoàn thành tính năng: ...
- Thuộc luồng dữ liệu: F... (hoặc điểm chạm T...)

### 🧪 Đã kiểm thử như thế nào:
- [x] Đã chạy unit test `pytest tests/...` kết quả PASS 100%.
- [x] Đã đo lường thời gian thực thi: ... ms trên CPU.

### 👥 Người review đề xuất:
- @ThanhVienX (nhờ bạn chạy đối soát chéo module này nhé)
```

---

## 📅 6. LỘ TRÌNH 12 TUẦN & 8 ĐIỂM CHẠM TÍCH HỢP (T1 → T8)

| Giai đoạn | Tuần | Trọng tâm Kỹ thuật | Sản phẩm Bàn giao Cốt lõi |
| :--- | :---: | :--- | :--- |
| **Khởi động** | **Tuần 01** | Thiết lập môi trường, Toán Shamir $\mathbb{Z}_p$, nạp MedMNIST | Chạy thông `test_config.py` & `test_shamir_math.py` |
| **Baseline** | **Tuần 02** | Xây dựng Flower FL cơ sở (3 bệnh viện Non-IID) | 10 rounds FL hoàn thành trong ~35s CPU, Acc $\ge 82\%$ |
| **Bẻ gãy Baseline** | **Tuần 03** | Tấn công nghịch đảo gradient DLG trên ảnh đơn | Tái tạo ảnh phổi Bạch Mai (SSIM $\ge 0.85$, lộ bệnh án) |
| **Thiết kế SecAgg+** | **Tuần 04** | Đánh giá rủi ro rò rỉ & Soạn thảo đặc tả 4 Phase SecAgg+ | Tệp `src/crypto/secagg_spec.py` và cơ chế zeroization |
| **Xây dựng Khiên** | **Tuần 05** | Hiện thực lõi Pairwise Masking X25519 + AES-CTR | Triệt tiêu mặt nạ về vector $\mathbf{0}$ sai số $= 0$ |
| **Cứu Dropout** | **Tuần 06** | Triển khai Shamir shares, cứu tổng khi TW Huế rớt mạng | **MOCK DEFENSE 1 (Diễn tập Giữa kỳ nội bộ nhóm)** |
| **CỘT MỐC 1** | **Tuần 07** | **BÁO CÁO GIỮA KỲ CHÍNH THỨC TRƯỚC HỘI ĐỒNG UIT** | Nộp Báo cáo Giữa kỳ & Live Demo Phần 1 (2.5 phút) |
| **Cấy Cửa Sau** | **Tuần 08** | TW Huế cấy Backdoor Trojan + Constrain-and-Scale | Bẻ gãy SecAgg+, backdoor ASR $\ge 90\%$ |
| **Phòng vệ Đa tầng** | **Tuần 09** | Xây dựng L2 Norm Clip (F5) + Norm Check (F10) + Gate (F12) | Đè bẹp Backdoor ASR từ $93.4\%$ xuống $3.2\%$ |
| **PQC Control Plane** | **Tuần 10** | Tích hợp chữ ký số ML-DSA-65 & Chống Rollback | Chặn đứng giả mạo manifest và nạp mô hình cũ |
| **Thực nghiệm & Docker**| **Tuần 11** | Chạy 4 Kịch bản Vàng (Ablation), đóng gói Docker 1-click | **MOCK DEFENSE 2 (Diễn tập Cuối kỳ 60 phút)** |
| **CỘT MỐC 2** | **Tuần 12** | **BẢO VỆ CHÍNH THỨC ĐỒ ÁN MÔN HỌC TRƯỚC HỘI ĐỒNG** | Báo cáo hoàn chỉnh 30-35 trang, Video Demo 5 phút |

---

## ❓ 7. XỬ LÝ SỰ CỐ THƯỜNG GẶP (TROUBLESHOOTING FAQ)

### Q1: Khi kéo code về (`git pull`) gặp xung đột (Merge Conflict)?
> **Cách xử lý:**  
> Đừng hoảng sợ! Nếu các thành viên tuân thủ đúng quyền sở hữu thư mục, xung đột hầu như chỉ xảy ra nếu có ai đó sửa nhầm `config.py`.  
> Hãy mở file bị báo conflict trong VSCode, nhấn **Compare Changes**, thảo luận trực tiếp với bạn cùng nhóm trên Zalo/Discord để quyết định giữ dòng code nào, sau đó:
> ```bash
> git add <file-da-fix>
> git commit -m "fix(merge): resolve conflict in config.py"
> ```

### Q2: Máy tính không có card đồ họa GPU thì có chạy được không?
> **Giải đáp:**  
> Đồ án này được thiết kế **dành riêng cho 100% CPU laptop**. Mô hình Toy CNN chỉ có 44.400 tham số và tập ảnh MedMNIST chỉ nặng ~5 MB. Cả 10 vòng huấn luyện chỉ mất khoảng 35 giây. Bạn hoàn toàn không cần GPU chuyên dụng.

### Q3: Thư viện `dilithium-py` cài đặt có cần trình biên dịch C++ (Visual Studio Build Tools) không?
> **Giải đáp:**  
> Không! Dự án đã chọn phiên bản **Pure Python** của Dilithium (`dilithium-py`). Cài đặt chạy mượt mà ngay trên mọi hệ điều hành Windows, Linux và macOS mà không đòi hỏi bất kỳ trình biên dịch C/C++ nào.

---

**Chúc cả nhóm phối hợp ăn ý, lập trình hiệu quả và đạt điểm số cao nhất trong đợt bảo vệ Đồ án Môn học Mật mã học UIT!** 🎓
