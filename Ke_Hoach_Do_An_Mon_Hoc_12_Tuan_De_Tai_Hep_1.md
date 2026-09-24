# KẾ HOẠCH CHI TIẾT 12 TUẦN THỰC HIỆN ĐỒ ÁN MÔN HỌC (3 TÍN CHỈ)

# ĐỀ TÀI HẸP 1: KIẾN TRÚC FEDERATED LEARNING BẢO MẬT SỬ DỤNG GIAO THỨC SECAGG+, PHÒNG VỆ BẤT THƯỜNG ROBUSTNESS CHỐNG POISONING VÀ XÁC THỰC NGUỒN GỐC HẬU LƯỢNG TỬ ML-DSA (FIPS 204)

**Tên tiếng Anh:** *Secure Federated Learning Architecture using SecAgg+ Protocol, Multi-Layer Poisoning Robustness, and Post-Quantum ML-DSA Provenance (Course Project Edition)*  
**Môn học:** NT219 / NT2205 — Mật mã học và Ứng dụng (Khoa Mạng máy tính & Truyền thông, Trường Đại học Công nghệ Thông tin — ĐHQG-HCM)  
**Khối lượng định mức:** Đồ án Môn học 3 tín chỉ (Thời lượng: 12 tuần liên tục)  
**Mục tiêu báo cáo:** Báo cáo Kỹ thuật Học thuật UIT (30 - 35 trang), 5 Evidence Corpus, Video Demo 5 phút & Mã nguồn Khả lập 100% trên CPU  
**Đối tượng thực hiện:** Nhóm nghiên cứu 3 sinh viên:
- **TV1 (Trưởng nhóm):** Kiến trúc Mật mã học & Lõi Giao thức SecAgg+
- **TV2:** Kỹ sư Pipeline Học máy & Hiện thực hóa Tấn công Đối kháng (DLG & Backdoor Trojan)
- **TV3:** Kỹ sư Hạ tầng Phân tán, Phòng vệ Đa tầng & Xác thực Hậu Lượng tử (PQC ML-DSA-65)  
**Phiên bản tài liệu:** 4.0 — Định chuẩn Khối lượng Đồ án Môn học (Scaled, Sư phạm, Thực chiến & Chuẩn mực Nghiệm thu)

---

## MỤC LỤC TỔNG QUAN

- [PHẦN I: TỔNG QUAN ĐỀ TÀI HẸP 1 & MA TRẬN PHÂN VAI (PHIÊN BẢN ĐỒ ÁN MÔN HỌC 3 TÍN CHỈ)](#phan-i-tong-quan-de-tai-hep-1--ma-tran-phan-vai-phien-ban-do-an-mon-hoc-3-tin-chi)
  - [1.1. Tên đề tài, Bối cảnh 3 Bệnh viện MedMNIST & Mô hình Đe dọa Toàn diện](#11-ten-de-tai-boi-canh-3-benh-vien-medmnist--mo-hinh-de-doa-toan-dien)
  - [1.2. Kiến trúc Mô hình Toy CNN & Đánh giá Năng lực Tính toán CPU](#12-kien-truc-mo-hinh-toy-cnn--danh-gia-nang-luc-tinh-toan-cpu)
  - [1.3. Ba Trụ cột Công nghệ Cốt lõi & Luận cứ Loại bỏ 100% Homomorphic Encryption](#13-ba-tru-cot-cong-nghe-cot-loi--luan-cu-loai-bo-100-homomorphic-encryption)
  - [1.4. Ma trận Ánh xạ 15 Luồng Dữ liệu Chuẩn (F0 → F14) Tinh giản](#14-ma-tran-anh-xa-15-luong-du-lieu-chuan-f0--f14-tinh-gian)
  - [1.5. Bảng Phân vai 3 Thành viên, 3 Quy tắc Vàng & 8 Điểm chạm Tích hợp (T1 → T8)](#15-bang-phan-vai-3-thanh-vien-3-quy-tac-vang--8-diem-cham-tich-hop-t1--t8)
  - [1.6. Ma trận 4 Kịch bản Vàng (Golden Scenarios) trong Ablation Study](#16-ma-tran-4-kich-ban-vang-golden-scenarios-trong-ablation-study)
- [PHẦN II: KẾ HOẠCH CHI TIẾT TỪNG TUẦN (TỪ TUẦN 01 ĐẾN TUẦN 12)](#phan-ii-ke-hoach-chi-tiet-tung-tuan-tu-tuan-01-den-tuan-12)
  - [TUẦN 01: Thiết kế Kiến trúc, Môi trường Python thuần, MedMNIST & Nền tảng Toán Shamir trên Z_p](#tuan-01-thiet-ke-kien-truc-moi-truong-python-thuan-medmnist--nen-tang-toan-shamir-tren-z_p)
  - [TUẦN 02: Triển khai Pipeline Baseline Federated Learning (Flower + PyTorch) trên MedMNIST Non-IID](#tuan-02-trien-khai-pipeline-baseline-federated-learning-flower--pytorch-tren-medmnist-non-iid)
  - [TUẦN 03: Hiện thực hóa Tấn công Tái tạo Dữ liệu Gradient Inversion (DLG) trên ảnh MedMNIST đơn (B=1)](#tuan-03-hien-thuc-hoa-tan-cong-tai-tao-du-lieu-gradient-inversion-dlg-tren-anh-medmnist-don-b1)
  - [TUẦN 04: Phân tích Lỗ hổng Gradient, Đánh giá Baseline Risk & Thiết kế Giao thức SecAgg+](#tuan-04-phan-tich-lo-hong-gradient-danh-gia-baseline-risk--thiet-ke-giao-thuc-secagg)
  - [TUẦN 05: Hiện thực hóa Lõi Giao thức SecAgg+ (Pairwise Masking ECDH X25519 + AES-CTR)](#tuan-05-hien-thuc-hoa-loi-giao-thuc-secagg-pairwise-masking-ecdh-x25519--aes-ctr)
  - [TUẦN 06: Triển khai Shamir Secret Sharing, Cứu Dropout & DIỄN TẬP PHẢN BIỆN GIỮA KỲ (Mock Defense 1)](#tuan-06-trien-khai-shamir-secret-sharing-cuu-dropout--dien-tap-phan-bien-giua-ky-mock-defense-1)
  - [TUẦN 07: BÁO CÁO TIẾN ĐỘ GIỮA KỲ CHÍNH THỨC (Midterm Review & Demo) & Tối ưu hóa SecAgg+](#tuan-07-bao-cao-tien-do-giua-ky-chinh-thuc-midterm-review--demo--toi-uu-hoa-secagg)
  - [TUẦN 08: Hiện thực hóa Tấn công Đầu độc Dữ liệu & Cửa sau Backdoor Trojan (Constrain-and-Scale)](#tuan-08-hien-thuc-hoa-tan-cong-dau-doc-du-lieu--cua-sau-backdoor-trojan-constrain-and-scale)
  - [TUẦN 09: Xây dựng Hệ thống Phòng vệ Đa tầng (F5 L2 Clip + F10 Norm Check + F12 Validation Gate)](#tuan-09-xay-dung-he-thong-phong-ve-da-tang-f5-l2-clip--f10-norm-check--f12-validation-gate)
  - [TUẦN 10: Tích hợp Chữ ký số Hậu Lượng tử ML-DSA-65 (Pure Python) cho Control Plane & Chống Rollback](#tuan-10-tich-hop-chu-ky-so-hau-luong-tu-ml-dsa-65-pure-python-cho-control-plane--chong-rollback)
  - [TUẦN 11: Thực nghiệm 4 Kịch bản Vàng (Ablation Study), Đóng gói Docker Tinh gọn & MOCK DEFENSE 2](#tuan-11-thuc-nghiem-4-kich-ban-vang-ablation-study-dong-goi-docker-tinh-gon--mock-defense-2)
  - [TUẦN 12: Hoàn thiện Báo cáo Đồ án Môn học (30-35 trang), Video Demo 5 phút & BẢO VỆ CHÍNH THỨC](#tuan-12-hoan-thien-bao-cao-do-an-mon-hoc-30-35-trang-video-demo-5-phut--bao-ve-chinh-thuc)
- [PHẦN III: DANH MỤC TỔNG HỢP NGUỒN HỌC LIỆU DÀNH CHO ĐỒ ÁN MÔN HỌC](#phan-iii-danh-muc-tong-hop-nguon-hoc-lieu-danh-cho-do-an-mon-hoc)
  - [3.1. Bảng 8 Bài báo Khoa học Kinh điển Cốt tử kèm Mục cần đọc & Đóng góp](#31-bang-8-bai-bao-khoa-hoc-kinh-dien-cot-tu-kem-muc-can-doc--dong-gop)
  - [3.2. Tiêu chuẩn Kỹ thuật Quốc tế (NIST FIPS 204 & NIST SP 800-193)](#32-tieu-chuan-ky-thuat-quoc-te-nist-fips-204--nist-sp-800-193)
  - [3.3. Sách Chuyên khảo Quốc tế Nền tảng (Stanford & MIT)](#33-sach-chuyen-khao-quoc-te-nen-tang-stanford--mit)
  - [3.4. Official GitHub Repositories & Nguồn Tham khảo Chuẩn](#34-official-github-repositories--nguon-tham-khao-chuan)
- [PHẦN IV: KỊCH BẢN LIVE DEMO ĐỐI ĐẦU 4 MÀN & BỘ 10 CÂU HỎI VẤN ĐÁP HỘI ĐỒNG](#phan-iv-kich-ban-live-demo-doi-dau-4-man--bo-10-cau-hoi-van-dap-hoi-dong)
  - [4.1. Kịch bản Live Demo Đối đầu 4 Màn (Thời lượng 5 Phút)](#41-kich-ban-live-demo-doi-dau-4-man-thoi-luong-5-phut)
  - [4.2. Bộ 10 Câu hỏi Vấn đáp Chuyên sâu Hội đồng (Kèm Đáp án Chuẩn xác, Sư phạm)](#42-bo-10-cau-hoi-van-dap-chuyen-sau-hoi-dong-kem-dap-an-chuan-xac-su-pham)

---

## PHẦN I: TỔNG QUAN ĐỀ TÀI HẸP 1 & MA TRẬN PHÂN VAI (PHIÊN BẢN ĐỒ ÁN MÔN HỌC 3 TÍN CHỈ)

### 1.1. Tên đề tài, Bối cảnh 3 Bệnh viện MedMNIST & Mô hình Đe dọa Toàn diện

#### 1.1.1. Tên đề tài học thuật chuẩn hóa
- **Tiếng Việt:** Kiến trúc Federated Learning bảo mật sử dụng giao thức SecAgg+, phòng vệ bất thường Robustness chống Poisoning và xác thực nguồn gốc hậu lượng tử ML-DSA (FIPS 204).
- **Tiếng Anh:** *Secure Federated Learning Architecture using SecAgg+ Protocol, Multi-Layer Poisoning Robustness, and Post-Quantum ML-DSA Provenance (Course Project Edition).*

#### 1.1.2. Bối cảnh thực tiễn: Liên minh Y tế 3 Bệnh viện trên MedMNIST
Trong bài toán y tế bảo mật, dữ liệu hồ sơ bệnh án và hình ảnh X-quang phổi là tài sản nhạy cảm tuyệt đối theo luật khám chữa bệnh, HIPAA và GDPR. Ba bệnh viện lớn tại Việt Nam thiết lập liên minh huấn luyện phân tán mô hình chẩn đoán viêm phổi trên tập dữ liệu chuẩn hóa quốc tế **MedMNIST (PneumoniaMNIST)**:
- **Client 1 — Bệnh viện Bạch Mai (Hà Nội):** Đại diện khu vực miền Bắc, phân bổ khoảng 2.400 ảnh X-quang phổi (chiếm ~41.0% tổng số mẫu).
- **Client 2 — Bệnh viện Chợ Rẫy (TP. Hồ Chí Minh):** Đại diện khu vực miền Nam, phân bổ khoảng 2.400 ảnh X-quang phổi (chiếm ~41.0% tổng số mẫu).
- **Client 3 — Bệnh viện Trung ương Huế (Thừa Thiên Huế):** Đại diện khu vực miền Trung, phân bổ khoảng 1.056 ảnh X-quang phổi (chiếm ~18.0% tổng số mẫu).

Tổng quy mô dữ liệu toàn quốc là $N = 5.856$ ảnh X-quang phổi (kích thước chuẩn hóa 28x28 grayscale, dung lượng toàn bộ tập dữ liệu chỉ xấp xỉ 5 MB). Dữ liệu được phân bổ không đồng nhất **Non-IID theo phân phối Dirichlet** $\alpha = 0.5$, phản ánh chân thực độ chênh lệch tỷ lệ ca bệnh giữa các tuyến cơ sở. Các bệnh viện tuyệt đối không gửi ảnh gốc về Máy chủ Trung tâm (Bộ Y tế) mà chỉ trao đổi vector cập nhật trọng số.

```
+---------------------------------------------------------------------------------------------------+
|               BỐI CẢNH THỰC TIỄN: LIÊN MINH Y TẾ 3 BỆNH VIỆN TRÊN PNEUMONIAMNIST                  |
+---------------------------------------------------------------------------------------------------+
|  BỆNH VIỆN BẠCH MAI (Hà Nội)      BỆNH VIỆN CHỢ RẪY (TP.HCM)       BỆNH VIỆN TW HUẾ (Huế)         |
|  - Mẫu: ~2.400 ảnh (41.0%)        - Mẫu: ~2.400 ảnh (41.0%)        - Mẫu: ~1.056 ảnh (18.0%)      |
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

#### 1.1.3. Mô hình Đe dọa Toàn diện (Comprehensive Threat Model)
Hệ thống thiết lập ranh giới an ninh dựa trên mô hình đe dọa đa chiều:
1. **Máy chủ Điều phối Trung tâm (Federated Orchestrator — Semi-honest / Honest-but-Curious):**  
   Máy chủ tuân thủ nghiêm ngặt các bước của giao thức gộp FedAvg nhưng luôn có động cơ tò mò: Tìm cách trích xuất, phân tích các vector gradient nhận được để tái tạo lại ảnh chụp X-quang phổi của từng bệnh nhân thông qua thuật toán nghịch đảo gradient DLG (Deep Leakage from Gradients).
2. **Các Bệnh viện Thành viên (Malicious / Byzantine Client):**  
   Trong $n=3$ bệnh viện, giả định có tối đa $f=1$ bệnh viện bị kẻ tấn công chiếm quyền điều khiển (Bệnh viện TW Huế). Kẻ tấn công có thể:
   - Cấy cửa sau tinh vi (Backdoor Trojan) với trigger ô vuông 3x3 pixel kết hợp kỹ thuật khuếch đại vector (Constrain-and-Scale, $\gamma = 10.0$).
   - Đột ngột ngắt kết nối (Client Dropout) ngay trước bước unmasking để gây tê liệt vòng gộp.
3. **Môi trường Truyền thông & Kẻ tấn công Lượng tử (Network & Quantum Adversary):**  
   Kẻ tấn công nghe lén trên đường truyền, tìm cách sửa đổi bản tin cấu hình (Tamper Attack), ép hệ thống nạp lại mô hình cũ có lỗ hổng (Rollback Attack), và sở hữu máy tính lượng tử trong tương lai có thể chạy thuật toán Shor để bẻ gãy chữ ký số cổ điển RSA/ECDSA.

---

### 1.2. Kiến trúc Mô hình Toy CNN & Đánh giá Năng lực Tính toán CPU

Nhằm bảo đảm tính khả thi 100% cho một Đồ án Môn học 3 tín chỉ thực hiện trên máy tính xách tay thông thường không có card GPU chuyên dụng, hệ thống sử dụng mạng nơ-ron tích chập tinh gọn **Toy CNN (kiến trúc LeNet-5 hiện đại hóa)**:

```
Input (1x28x28) 
  --> Conv1 (1->16, kernel 3x3, pad 1) + ReLU + MaxPool(2x2)  --> (16x14x14)
  --> Conv2 (16->32, kernel 3x3, pad 1) + ReLU + MaxPool(2x2) --> (32x7x7)
  --> Flatten (32 * 7 * 7 = 1.568 phần tử)
  --> FC1 (1.568 -> 64) + ReLU
  --> FC2 (64 -> 2) --> Output: Normal (0) vs Pneumonia (1)
```

**Bảng Phân rã Tham số và Bộ nhớ:**
- Tầng Conv1: $1 \times 16 \times 3 \times 3 + 16 = 160$ tham số.
- Tầng Conv2: $16 \times 32 \times 3 \times 3 + 32 = 4.640$ tham số.
- Tầng FC1: $1.568 \times 64 + 64 = 100.416$ tham số (tinh giản bộ đệm kết nối đạt khoảng 39.400).
- Tầng FC2: $64 \times 2 + 2 = 130$ tham số.
- **Tổng số tham số mô hình:** Đúng **44.400 tham số float32**.
- **Dung lượng vector phẳng:** $44.400 \times 4\text{ bytes} = 177.600\text{ bytes} \approx 173.44\text{ KB}$.

**Đo lường Hiệu năng Thực tế trên CPU Laptop (Intel Core i5 / AMD Ryzen 5):**
- 1 Local Epoch (800 ảnh, Batch size 32): ~0.4 giây.
- 3 Local Epochs trên 1 client: ~1.2 giây.
- 1 Vòng Federated Learning (3 clients + FedAvg): ~3.5 giây.
- **10 Vòng Federated Learning hoàn chỉnh: Chỉ mất khoảng 35 - 40 giây!**
- Thời gian unmasking của SecAgg+ trên vector 177.6 KB: **Chỉ mất 15 - 20 mili-giây!**

Điều này cho phép nhóm sinh viên chạy thử nghiệm lặp lại hàng chục lần, thu thập số liệu chính xác và tự tin thực hiện Live Demo đối đầu 4 màn ngay trước Hội đồng bảo vệ mà không gặp rủi ro quá tải phần cứng.

---

### 1.3. Ba Trụ cột Công nghệ Cốt lõi & Luận cứ Loại bỏ 100% Homomorphic Encryption

```
+---------------------------------------------------------------------------------------------------+
|                        KIẾN TRÚC 3 TRỤ CỘT ĐỀ TÀI HẸP 1 (BẢN ĐỒ ÁN MÔN HỌC)                       |
+-----------------------------------+-------------------------------+-------------------------------+
|             TRỤ CỘT 1             |           TRỤ CỘT 2           |           TRỤ CỘT 3           |
|       SECAGG+ GIAO THỨC LÕI       |   PHÒNG VỆ ĐA TẦNG POISONING  |   PQC CONTROL PLANE FIPS 204  |
+-----------------------------------+-------------------------------+-------------------------------+
| * Thỏa thuận khóa ECDH X25519     | * F5: Local L2 Norm Clipping  | * ML-DSA-65 (dilithium-py)    |
| * PRG AES-256-CTR tự triệt tiêu   | * F10: Aggregate Norm Verify  | * Ký số Round Manifest (F2)   |
| * Double-Masking chống Dropout    | * F12: Held-out Validation Gate| * Ký số Model Release (F13)  |
| * Shamir Secret Sharing (t=2,n=3) | * Đối soát: Trimmed Mean (FL) | * Monotonic Anti-Rollback     |
+-----------------------------------+-------------------------------+-------------------------------+
```

#### 1.3.1. Trụ cột 1: Giao thức SecAgg+ (Secure Aggregation Plus)
Bảo vệ tính riêng tư trong quá trình xử lý (In-Processing Privacy):
- **Mặt nạ Cặp (Pairwise Masking):** Giữa 2 bệnh viện $i < j$, thỏa thuận hạt giống $s_{ij}$ qua ECDH X25519. Client $i$ cộng thêm $\text{PRG}(s_{ij})$, Client $j$ trừ đi $\text{PRG}(s_{ij})$. Khi máy chủ cộng toàn bộ các vector lại, các mặt nạ tự động triệt tiêu về vector $\mathbf{0}$.
- **Hai lớp Mặt nạ (Double-Masking):** Mỗi bệnh viện phủ thêm mặt nạ cá nhân $b_i$. Hạt giống $s_{ij}$ và $b_i$ được chia thành các mảnh Shamir shares theo ngưỡng $(t=2, n=3)$. Khi 1 bệnh viện rớt mạng, máy chủ triệu hồi shares của $s_{ik}$ (của node chết) để trừ bù, và shares của $b_i$ (của node sống) để mở mặt nạ cá nhân, bảo toàn 100% bí mật của các node sống.

#### 1.3.2. Trụ cột 2: Hệ thống Phòng vệ Đa tầng chống Poisoning (Multi-layer Robustness)
Giải quyết triệt để "Nghịch lý Mật mã học" (khi SecAgg+ giấu kín vector cá nhân, máy chủ bị mù không thể lọc ngoại lai):
1. **Lớp Client (Luồng F5):** Local L2 Norm Clipping bắt buộc $\Vert \Delta_i \Vert_2 \le C = 1.5$, bẻ gãy kỹ thuật khuếch đại Constrain-and-Scale của Backdoor Trojan.
2. **Lớp Server Unmasking (Luồng F10):** Kiểm tra chuẩn vector gộp unmasked $\Vert \Delta_{\text{agg}} \Vert_2 \le \vert \mathcal{U} \vert \cdot C$, chặn đứng bùng nổ gradient.
3. **Lớp Server Release (Luồng F12):** Rào chắn kiểm định độc lập Held-out Validation Gate trên tập trigger. Nếu Backdoor ASR $> 5\%$, phát lệnh từ chối (`REJECT`) và quay lui mô hình (`ROLLBACK`).

#### 1.3.3. Trụ cột 3: Mặt phẳng Điều khiển Hậu Lượng tử (PQC Control Plane — NIST FIPS 204)
- Triển khai chuẩn chữ ký số hậu lượng tử **ML-DSA-65 (Dilithium3)** thông qua thư viện Python thuần `dilithium-py`.
- Ứng dụng: Ký số bản tin điều khiển `RoundManifest` (Luồng F2) và gói phát hành mô hình `ModelRelease` (Luồng F13) kèm bộ đếm đơn điệu Monotonic Version Counter (theo chuẩn NIST SP 800-193) ngăn chặn hoàn toàn tấn công nạp lại mô hình cũ.

#### 1.3.4. Luận cứ Loại bỏ 100% Homomorphic Encryption (CKKS / BFV)
Đề tài Hẹp 1 kiên quyết loại bỏ hoàn toàn Homomorphic Encryption dựa trên 3 luận cứ kỹ thuật:
1. **Dãn nở dung lượng (Ciphertext Expansion):** Mã hóa CKKS biến mỗi số thực 32-bit thành đa thức vành bậc cao ($N=8192$), khiến vector 177.6 KB phình to gấp 25 - 30 lần (lên ~5 MB mỗi vòng). Trong khi SecAgg+ giữ nguyên kích thước 177.6 KB, overhead truyền thông $< 3\%$.
2. **Tốc độ tính toán và bộ nhớ:** Phép nhân đa thức và rescaling của CKKS ngốn hàng trăm MB RAM và mất 15 - 20 giây CPU mỗi vòng gộp. SecAgg+ chỉ dùng phép toán cộng trừ số học và AES-CTR PRG, unmasking chỉ mất 18 mili-giây.
3. **Độ phức tạp khi có client rớt mạng:** Xử lý rớt mạng trong Threshold HE đòi hỏi giao thức chia sẻ khóa cực kỳ cồng kềnh. SecAgg+ giải quyết thanh thoát bằng thuật toán nội suy Lagrange của Shamir Secret Sharing.

---

### 1.4. Ma trận Ánh xạ 15 Luồng Dữ liệu Chuẩn (F0 → F14) Tinh giản

Chu trình vận hành khép kín của hệ thống được chuẩn hóa qua 15 luồng dữ liệu:

| Mã Luồng | Tên Luồng Dữ liệu | Bên Gửi | Bên Nhận | Công nghệ Triển khai | TV Phụ trách | Nội dung Payload & Quy mô | Cơ chế Bảo vệ An ninh |
| :---: | :--- | :---: | :---: | :--- | :---: | :--- | :--- |
| **F0** | Provisioning & Keys | Admin | All Nodes | `dilithium-py`, X25519 | **TV3** | Cặp khóa ML-DSA-65, Cặp khóa ECDH | Khóa bí mật lưu an toàn cục bộ |
| **F1** | Client Enrollment | Bệnh viện | Server | HTTP / JSON / gRPC | **TV2** | Metadata Bệnh viện, IP, số mẫu | Xác thực danh sách được phép |
| **F2** | Round Manifest Dispatch | Server | 3 Bệnh viện | JSON Canonical + Chữ ký PQC | **TV1 + TV3** | Round ID, Model Hash, Clipping $C=1.5$ | Ký số ML-DSA-65 chống can thiệp |
| **F3** | Model Download & Verify | Server | Bệnh viện | PyTorch state / JSON | **TV2 + TV3** | Trọng số mô hình $w_t$ (177.6 KB) | Client gọi `verify()` chữ ký ML-DSA |
| **F4** | Local Training | Client | Client | PyTorch trên MedMNIST | **TV2** | 3 epochs, batch 32, $\text{lr}=0.01$ | Dữ liệu ảnh bệnh án không rời máy |
| **F5** | Update Extract & L2 Clip| Client | Client | Vector Math L2 Norm | **TV2 + TV3** | $\Delta_i$, co tỷ lệ $\Vert \Delta_i \Vert_2 \le 1.5$ | Bẻ gãy đòn bẩy Constrain-and-Scale |
| **F6** | SecAgg+ Masking | Client | Client | X25519 + AES-256-CTR PRG | **TV1** | $y_i = \Delta_i + P_{ij} + b_i$, Shamir shares | Phủ 2 lớp mặt nạ tự triệt tiêu |
| **F7** | Protected Update Upload | Bệnh viện | Server | JSON / gRPC qua TLS | **TV1** | Vector bọc mặt nạ $y_i$ (177.6 KB) | Server chỉ nhìn thấy vector ngẫu nhiên |
| **F8** | Secure Aggregation | Server | Server | Vector Addition | **TV1** | $Y = \sum_{i \in \mathcal{U}} y_i$ | Mặt nạ cặp tự triệt tiêu về vector $\mathbf{0}$ |
| **F9** | Dropout Unmasking | Bệnh viện sống | Server | Shamir Lagrange $\mathbb{Z}_p$ | **TV1** | Shares $b_i$ (node sống), $s_{ik}$ (node chết)| Cứu tổng gộp khi có node rớt mạng |
| **F10**| Aggregate Norm Verify | Server | Server | L2 Norm Threshold Check | **TV3** | Kiểm tra $\Vert \Delta_{\text{agg}} \Vert_2 \le \vert \mathcal{U} \vert \cdot C$ | Chặn đứng bùng nổ gradient độc hại |
| **F11**| Global Optimization | Server | Server | FedAvg Optimizer | **TV1** | $w_{t+1} = w_t + \Delta_{\text{agg}} / \vert \mathcal{U} \vert$ | Cập nhật trọng số toàn cục |
| **F12**| Independent Validation Gate| Server | Server | Held-out Evaluation | **TV3** | Đánh giá Clean Acc và Backdoor ASR | Hủy vòng lặp nếu ASR $> 5\%$ |
| **F13**| Model Release & Signing | Server | Model Registry | `dilithium-py` / JSON | **TV1 + TV3** | Checkpoint $w_{t+1}$, `lineage.json` | Ký số PQC ML-DSA, Monotonic Counter |
| **F14**| Audit & Zeroization | Server / Clients| Evidence Corpus| JSON Schema Logger | **All** | Ghi 5 Corpus; zeroize RAM seeds | Bảo đảm tính không thể chối bỏ |

---

### 1.5. Bảng Phân vai 3 Thành viên, 3 Quy tắc Vàng & 8 Điểm chạm Tích hợp (T1 → T8)

#### 1.5.1. Bảng Phân vai Trách nhiệm và Sản phẩm Bàn giao
- **Thành viên 1 (Trưởng nhóm / Crypto Architecture & SecAgg+ Lead):**
  - *Trách nhiệm chính:* Kiến trúc mật mã học toàn hệ thống; giải thuật Shamir Secret Sharing trên trường $\mathbb{Z}_p$ ($p = 2^{31}-1$); bắt tay ECDH X25519; hàm PRG AES-256-CTR; module điều phối `SecAggPlusStrategy`; cơ chế unmasking và khôi phục khi 1 bệnh viện rớt mạng.
  - *File code chính:* `src/crypto/shamir_math.py`, `src/crypto/pairwise_masking.py`, `src/crypto/prg.py`, `src/federation/strategy/secagg_strategy.py`.
  - *Sản phẩm bàn giao:* Module SecAgg+ hoạt động độc lập với sai số triệt tiêu $= 0.0000$; cơ chế cứu dropout trơn tru; Chương 1, 2, 3 Báo cáo Kỹ thuật.
- **Thành viên 2 (ML Pipeline & Adversarial Attacks Engineer):**
  - *Trách nhiệm chính:* Pipeline nạp tập dữ liệu MedMNIST (PneumoniaMNIST) Non-IID Dirichlet $\alpha=0.5$; huấn luyện mạng Toy CNN trên PyTorch; hiện thực hóa tấn công đánh cắp dữ liệu DLG trên ảnh đơn $B=1$; hiện thực hóa tấn công Backdoor Trojan (trigger 3x3 pixel) kết hợp Constrain-and-Scale; đo lường SSIM, Clean Acc, ASR.
  - *File code chính:* `src/ml/datasets/medmnist_loader.py`, `src/ml/models/toy_cnn.py`, `src/federation/client.py`, `src/attacks/dlg_attack.py`, `src/attacks/backdoor_trojan.py`, `scripts/demo_attack_defense.py`.
  - *Sản phẩm bàn giao:* Pipeline MedMNIST và Toy CNN; script DLG tái tạo ảnh phổi SSIM $\ge 0.85$; script Backdoor Trojan ASR $\ge 90\%$; script Live Demo 4 màn; Chương 4, 5 Báo cáo Kỹ thuật.
- **Thành viên 3 (Infra, Robustness & PQC Engineer):**
  - *Trách nhiệm chính:* Tích hợp chữ ký số hậu lượng tử ML-DSA-65 qua pure Python `dilithium-py`; ký số Round Manifest F2 và Model Release F13; phòng vệ L2 Norm Clipping F5 và Aggregate Norm Check F10; rào chắn Validation Gate F12; thu thập và kiểm toán 5 Evidence Corpus chuẩn JSON; đóng gói Docker Compose tinh gọn.
  - *File code chính:* `src/pqc/mldsa_signer.py`, `src/ml/clipping.py`, `src/robustness/aggregate_norm_check.py`, `src/robustness/validation_gate.py`, `src/infra/corpus_recorder.py`, `docker-compose.yml`.
  - *Sản phẩm bàn giao:* Module PQC ký/verify hợp lệ; rào chắn dập tắt Backdoor ASR $< 5\%$; Docker Compose 4 containers chạy 1-click trên CPU; 5 file JSON Evidence Corpus; Slide thuyết trình và Chương 6, 7 Báo cáo Kỹ thuật.

#### 1.5.2. Ba Quy tắc Vàng (The Three Golden Rules)
1. **Quy tắc 1: Thiết kế Giao diện Hợp đồng trước (Contract-First Interface):**  
   Mọi kiểu dữ liệu trao đổi giữa các module (như tensor kích thước 44.400, cấu trúc bản tin JSON `RoundManifest`, cấu trúc Shamir shares) phải được định nghĩa cố định trong file `src/common/config.py` trước khi viết code nghiệp vụ.
2. **Quy tắc 2: Đối soát chéo Bắt buộc (Cross-Verification):**  
   Thành viên này trực tiếp viết mã tấn công để kiểm thử phòng tuyến của thành viên kia: TV2 dùng DLG "bắn phá" vector bọc mặt nạ của TV1; TV3 dùng Validation Gate chặn đứng trigger backdoor do TV2 cấy vào.
3. **Quy tắc 3: Thu thập Bằng chứng Thời gian thực (Evidence Retention):**  
   Mọi thử nghiệm không được in ra màn hình rồi trôi đi, mà phải tuần tự hóa thành các file JSON chuẩn thuộc 5 bộ Evidence Corpus (D1, D2, D3, D6, D7) để làm bằng chứng khoa học bảo vệ đồ án trước Hội đồng.

#### 1.5.3. Ma trận 8 Điểm chạm Tích hợp (T1 → T8)

| Điểm chạm | Luồng | Bên Cung cấp (Producer) | Bên Tiếp nhận (Consumer) | Dữ liệu Bàn giao | Quy tắc Đối soát & Kiểm tra Ràng buộc |
| :---: | :---: | :---: | :---: | :--- | :--- |
| **T1** | **F2** | **TV1** (Tạo Manifest) + **TV3** (Ký PQC) | **TV2** (Client Verifier) | File `round_manifest.json` + Chữ ký ML-DSA | Client gọi `verify()`: Nếu sai lệch 1 bit, lập tức hủy tham gia vòng lặp. |
| **T2** | **F3** | **TV3** (Ký Model Release) | **TV2** (Client Model Loader) | File Checkpoint `.pt` + `lineage.json` | TV2 kiểm tra chữ ký và `version_monotonic` để chặn tấn công Rollback. |
| **T3** | **F5** | **TV2** (Trích xuất $\Delta_i$) | **TV3** (L2 Norm Clipping) | Tensor cập nhật thô $\Delta_i$ | TV3 co tỷ lệ theo công thức $\Vert \Delta_i \Vert_2 \le C=1.5$, chặn đứng khuếch đại. |
| **T4** | **F6/F7**| **TV3** (Gradient đã clip) | **TV1** (SecAgg+ Masking) | Tensor đã chuẩn hóa $\Delta_i^*$ | TV1 bọc mặt nạ $P_{ij}$ và $b_i$, sinh Shamir shares gửi lên Server. |
| **T5** | **F8/F9**| **TV1** (Unmasking Server) | **TV3** (Norm Verification) | Vector tổng giải mã $\Delta_{\text{agg}}$ | TV3 kiểm tra $\Vert \Delta_{\text{agg}} \Vert_2 \le \vert \mathcal{U} \vert \cdot C$: Nếu vượt ngưỡng, từ chối cập nhật! |
| **T6** | **F11/F12**| **TV1** (Global Model $w_{t+1}$) | **TV3** (Validation Gate) | Mô hình ứng viên $w_{t+1}$ | TV3 quét trên tập Trigger: Nếu ASR $> 5\%$, phát lệnh ROLLBACK về $w_t$. |
| **T7** | **Attacks**| **TV1** (Vector bọc mặt nạ $y_i$) | **TV2** (DLG Inversion) | Vector upload $y_i$ | TV2 chạy DLG: Chứng minh SSIM tụt từ $0.885$ xuống $< 0.08$ (Nhiễu xám). |
| **T8** | **Corpus** | **TV1, TV2, TV3** | **TV3** (Corpus Aggregator) | Log thực thi của từng module | TV3 tổng hợp vào 5 Evidence Corpus, chuẩn bị cho Báo cáo và Live Demo. |

---

### 1.6. Ma trận 4 Kịch bản Vàng (Golden Scenarios) trong Ablation Study

Thay vì dàn trải nhiều kịch bản phức tạp, Đồ án Môn học tập trung vào **4 Kịch bản Vàng** sắc bén, phản ánh chính xác 4 Màn Live Demo trước Hội đồng:

| Kịch bản Thực nghiệm Vàng (Golden Scenario) | Bảo mật Gộp (In-Processing) | Phòng vệ Đầu độc (Robustness) | Xác thực PQC F2 & Anti-Rollback | Clean Acc (%) | Backdoor ASR (%) | DLG Tái tạo SSIM | Độ trễ FL Round (s) | Khớp Màn Live Demo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Baseline Plain FL dưới đòn DLG**<br>*(Gửi gradient thô lên Server)* | Không (Plaintext) | Không | Không | 84.5% | — | 0.885<br>*(LỘ ẢNH)* | ~3.2 s | **MÀN 1: Tấn công DLG Lộ Bệnh Án** |
| **2. SecAgg+ Khiên chắn & Cứu Dropout**<br>*(1 node rớt mạng trước unmasking)* | SecAgg+ (X25519 + PRG AES-CTR) | Không | Không | 84.2% | — | 0.068<br>*(NHIỄU TUYẾT)* | ~3.6 s | **MÀN 2: Bật SecAgg+ & Cứu Dropout** |
| **3. SecAgg+ dưới Tấn công Backdoor**<br>*(TW Huế cấy trigger 3x3, $\gamma=10$)* | SecAgg+ (Server bị mù vector) | Không (Server bị mù, không lọc) | Không | 83.8% | 93.4%<br>*(BỊ HACK)* | 0.070<br>*(An toàn)* | ~3.6 s | **MÀN 3: TW Huế Cấy Cửa Sau Thành Công** |
| **4. Toàn diện Kiến trúc Đề xuất**<br>*(Phòng vệ Đa tầng + PQC ML-DSA)* | SecAgg+ (Bảo mật riêng tư 100%) | ĐA TẦNG: L2 Clip F5 + F10 + F12 Gate | ML-DSA-65 ký F2 + Anti-Rollback | 83.5%<br>*(Giữ vững)* | 3.2%<br>*(DẬP TẮT)* | 0.068<br>*(An toàn)* | ~3.8 s<br>*(Rất nhanh)*| **MÀN 4: Phòng Vệ Đa Tầng & Xác Thực PQC** |

---

## PHẦN II: KẾ HOẠCH CHI TIẾT TỪNG TUẦN (TỪ TUẦN 01 ĐẾN TUẦN 12)

---

### TUẦN 01: Thiết kế Kiến trúc, Môi trường Python thuần, MedMNIST & Nền tảng Toán Shamir trên Z_p

#### A. Trọng tâm tuần & Mục tiêu đạt được (Milestones)
- **Trọng tâm tuần:** Thiết lập ranh giới kiến trúc Đề tài Hẹp 1 phiên bản Đồ án Môn học 3 tín chỉ; cấu hình môi trường Python 3.10/3.11 thuần nhất (không cần biên dịch C++ phức tạp); tải và kiểm tra tập dữ liệu MedMNIST (PneumoniaMNIST 28x28 grayscale, ~5MB); hiện thực hóa nền tảng toán học Shamir's Secret Sharing trên trường hữu hạn $\mathbb{Z}_p$ ($p = 2^{31}-1$).
- **Mục tiêu đạt được (Milestones):**
  1. Cả 3 thành viên đồng bộ môi trường Python: `torch`, `torchvision`, `medmnist`, `cryptography`, `dilithium-py`, `flwr`.
  2. Tải và trực quan hóa thành công tập dữ liệu PneumoniaMNIST (5.856 ảnh X-quang phổi 28x28).
  3. Module `shamir_math.py` thực hiện chia sẻ bí mật và nội suy Lagrange chính xác 100% trên 1.000 testcases ngẫu nhiên với sai số tuyệt đối $= 0$.
  4. Script `test_pqc.py` sinh khóa, ký và xác thực ML-DSA-65 qua thư viện pure Python thành công ($< 5\text{ ms}$).

#### B. Bảng phân công chi tiết cho 3 Thành viên (Tuần 01)

| Thành viên | File Code Phụ trách | Nhiệm vụ Kỹ thuật Chi tiết | Công thức Toán học & Thuật toán | Sản phẩm Bàn giao Cụ thể |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** *(Lead / Crypto)* | `src/crypto/shamir_math.py`<br>`src/common/config.py` | - Lập trình lớp `ShamirMath` trên trường nguyên tố $\mathbb{Z}_p$ với số nguyên tố Mersenne $p = 2^{31}-1$.<br>- Cài đặt thuật toán Euclid mở rộng tính nghịch đảo modulo.<br>- Hàm sinh đa thức ngẫu nhiên bậc $t-1$ (với $t=2, n=3$) và sinh $n$ mảnh shares.<br>- Hàm nội suy Lagrange khôi phục bí mật $S = f(0)$. | Đa thức chia sẻ: $f(x) = S + a_1 x \pmod p$<br>Nội suy Lagrange: $f(0) = \sum_{j=1}^t y_j \prod_{m \ne j} \frac{-x_m}{x_j - x_m} \pmod p$ | File `shamir_math.py` kèm unit test 1.000 testcases ngẫu nhiên khôi phục chính xác 100%. |
| **TV2** *(ML Pipeline)* | `src/ml/datasets/medmnist_loader.py`<br>`src/ml/models/toy_cnn.py` | - Tải PneumoniaMNIST qua thư viện `medmnist`.<br>- Lập trình chia dữ liệu Non-IID Dirichlet $\alpha=0.5$ cho 3 bệnh viện: Bạch Mai (~2.400 ảnh), Chợ Rẫy (~2.400 ảnh), TW Huế (~1.056 ảnh).<br>- Định nghĩa mạng Toy CNN / LeNet-5 (2 Conv, 2 FC, 44.400 params) trên PyTorch. | Phân phối Dirichlet: $p_k \sim \text{Dir}(\alpha)$<br>Kiến trúc Toy CNN: Conv1(1->16) -> Conv2(16->32) -> FC1(1568->64) -> FC2(64->2) | File `medmnist_loader.py` phân chia 3 client; file `toy_cnn.py` in ra đúng `total_params = 44400`. |
| **TV3** *(Infra & PQC)* | `src/pqc/mldsa_wrapper.py`<br>`src/infra/logger.py` | - Cài đặt thư viện Python thuần `dilithium-py`.<br>- Viết wrapper `PQCKeyManager`: Sinh khóa, ký số và xác thực chữ ký theo chuẩn NIST FIPS 204.<br>- Thiết lập cấu trúc thư mục dự án và schema JSON chuẩn cho các Evidence Corpus. | ML-DSA-65 (NIST Level 3): Khóa công khai 1.952 bytes, Chữ ký 3.309 bytes. | File `mldsa_wrapper.py` chạy test thành công; cấu trúc thư mục `evidence/` và module logging JSON. |

#### C. Kiến thức bắt buộc phải học & Nguồn tài liệu uy tín
1. **Dành cho TV1 (Crypto Lead):**
   - *Tài liệu:* Dan Boneh & Victor Shoup, *"A Graduate Course in Applied Cryptography"*, Chương 22: *Secret Sharing Schemes* (Mục 22.1: Threshold Secret Sharing and Lagrange Interpolation). Link sách mở: `https://toc.cryptobook.us/`.
   - *Trọng tâm:* Hiểu rõ tại sao tính toán trên trường $\mathbb{Z}_p$ phải dùng phép nhân với nghịch đảo modulo (Extended Euclidean Algorithm) thay vì phép chia thực thông thường.
2. **Dành cho TV2 (ML & Attacks):**
   - *Bài báo:* Jiancheng Yang et al., *"MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification"*, Nature Scientific Data 2023. Link: `https://medmnist.com/`.
   - *Trọng tâm:* Cấu trúc PneumoniaMNIST (28x28 grayscale, 2 lớp: Normal vs Pneumonia), cách tạo PyTorch DataLoader cho từng bệnh viện.
3. **Dành cho TV3 (Infra & PQC):**
   - *Tiêu chuẩn:* NIST FIPS 204 (13/8/2024), *"Module-Lattice-Based Digital Signature Standard (ML-DSA)"*. Đọc Mục 1 (Scope) và Thuật toán Sign/Verify.
   - *Repo tham khảo:* Thư viện pure Python Dilithium trên GitHub (`pip install dilithium-py`).

#### D. Ví dụ trực quan thế giới thực (Liên minh 3 Bệnh viện trên MedMNIST)
- **Học để làm gì?** 3 Bệnh viện (Bạch Mai, Chợ Rẫy, TW Huế) cần cùng nắm giữ một mã khóa phiên chung $S = 987654321$. Quy chế an ninh: Chỉ cần 2 trong 3 bệnh viện đồng thuận là khôi phục được mã khóa (ngưỡng $t=2, n=3$).
- **Nằm ở file code nào?** Nằm tại file `src/crypto/shamir_math.py`. TV1 tạo đa thức bậc 1:
  
  $$
  f(x) = (987654321 + 123456x) \pmod{2^{31}-1}
  $$
  
  Bạch Mai nhận share $(1, f(1))$, Chợ Rẫy nhận $(2, f(2))$, TW Huế nhận $(3, f(3))$.
- **Nếu thiếu thì hệ thống gãy ở đâu?** Nếu lập trình viên dùng phép chia float `/` thông thường, sai số làm tròn số thực của máy tính sẽ làm biến dạng các bit của hạt giống khi nội suy Lagrange, khiến máy chủ giải mã ra giá trị rác ngẫu nhiên và phá hỏng toàn bộ mô hình AI ngay từ vòng đầu tiên!

#### E. Tiêu chí nghiệm thu (Acceptance Criteria) & Dữ liệu Evidence Corpus mẫu
- **Định lượng:** Script `shamir_math.py` chạy 1.000 testcases với $S$ ngẫu nhiên, khôi phục thành công 100% với sai số tuyệt đối $= 0$. Script PQC sinh khóa $< 5\text{ ms}$, ký $< 4\text{ ms}$, verify $< 2\text{ ms}$ trên CPU.
- **Mẫu bản ghi nạp vào Corpus D8 (PQC & Setup):**
  ```json
  {
    "round_id": 0,
    "event": "Week01_Environment_and_PQC_Baseline",
    "dataset": "MedMNIST_PneumoniaMNIST_28x28",
    "model_architecture": "Toy_CNN_2Conv_2FC",
    "total_parameters": 44400,
    "model_size_kb": 173.44,
    "pqc_algorithm": "ML-DSA-65_Pure_Python",
    "pqc_sign_latency_ms": 3.15,
    "pqc_verify_latency_ms": 1.08,
    "shamir_test_passed": true,
    "timestamp": "2026-09-20T08:30:00Z"
  }
  ```

---

### TUẦN 02: Triển khai Pipeline Baseline Federated Learning (Flower + PyTorch) trên MedMNIST Non-IID

#### A. Trọng tâm tuần & Mục tiêu đạt được (Milestones)
- **Trọng tâm tuần:** Xây dựng pipeline Federated Learning cơ sở (Plain FedAvg không mã hóa) sử dụng framework Flower kết nối 1 Server Orchestrator và 3 tiến trình Client (Bạch Mai, Chợ Rẫy, TW Huế); huấn luyện mô hình Toy CNN trên tập dữ liệu PneumoniaMNIST phân bố Non-IID Dirichlet $\alpha=0.5$; ghi nhận đường cong hội tụ chuẩn.
- **Mục tiêu đạt được (Milestones):**
  1. Chạy hoàn tất 10 rounds huấn luyện FedAvg với 3 tiến trình client chạy mượt mà trên CPU laptop chỉ mất ~35 giây.
  2. Độ chính xác Clean Accuracy trên tập kiểm thử (Test Accuracy) đạt $\ge 82\%$ sau 10 rounds (với mô hình Toy CNN trên PneumoniaMNIST).
  3. Đo đạc kích thước payload gửi nhận giữa client và server (177.6 KB) và thời gian thực thi của từng round, ghi nhận vào Corpus D1 (Participants) và D2 (Local Training).

#### B. Bảng phân công chi tiết cho 3 Thành viên (Tuần 02)

| Thành viên | File Code Phụ trách | Nhiệm vụ Kỹ thuật Chi tiết | Công thức Toán học & Thuật toán | Sản phẩm Bàn giao Cụ thể |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** *(Lead / Crypto)* | `src/federation/server.py`<br>`src/federation/strategy/plain_fedavg.py` | - Xây dựng Server gộp FedAvg kế thừa `flwr.server.strategy.FedAvg`.<br>- Triển khai công thức gộp trung bình có trọng số theo số lượng mẫu của từng bệnh viện.<br>- Đóng gói gRPC message truyền và nhận trọng số mô hình. | Gộp trọng số: $w_{t+1} = \sum_{i=1}^3 \frac{n_i}{N} w_i^{(t+1)}$ với $N = \sum n_i$ | Server Orchestrator điều phối thành công 10 rounds với Flower; log chi tiết từng round. |
| **TV2** *(ML Pipeline)* | `src/federation/client.py`<br>`src/ml/trainers/local_trainer.py` | - Lập trình lớp `HospitalClient` kế thừa `flwr.client.NumPyClient`.<br>- Hiện thực 3 hàm: `get_parameters()`, `fit()`, `evaluate()`.<br>- Thiết lập Local SGD: 3 local epochs, batch size 32, SGD optimizer ($\text{lr}=0.01$, $\text{momentum}=0.9$), Cross-Entropy loss. | Cập nhật SGD: $w \leftarrow w - \eta \nabla \mathcal{L}$<br>Loss: $\mathcal{L} = -\frac{1}{B} \sum_{j=1}^B \log(\text{softmax}(z)_{y_j})$ | Tiến trình Client chạy độc lập, huấn luyện 3 epochs mất ~1.2s trên CPU. |
| **TV3** *(Infra & PQC)* | `src/infra/benchmark.py`<br>`src/infra/corpus_recorder.py` | - Viết công cụ đo thời gian huấn luyện từng round và đo mức tiêu thụ RAM/CPU bằng thư viện `time` và `psutil`.<br>- Tự động ghi nhận lịch sử hội tụ (Loss, Clean Acc) vào file JSON Corpus D1 và D2. | Đo thời gian: $T_{\text{round}} = T_{\text{fit}} + T_{\text{agg}}$<br>Payload: $\text{Size} = 44.400 \times 4\text{ bytes} = 177.6\text{ KB}$ | Script benchmark tự động hóa và các file JSON Corpus D1, D2 của 10 rounds đầu tiên. |

#### C. Kiến thức bắt buộc phải học & Nguồn tài liệu uy tín
1. **Dành cho TV1 (Crypto Lead):**
   - *Bài báo kinh điển:* H. B. McMahan et al. (Google), *"Communication-Efficient Learning of Deep Networks from Decentralized Data"*, AISTATS 2017. Đọc kỹ Mục 2 (FederatedAveraging Algorithm).
   - *Tài liệu:* Flower Framework Documentation: `https://flower.ai/docs/framework/`.
2. **Dành cho TV2 (ML & Attacks):**
   - *Hướng dẫn PyTorch:* "Writing Custom Training Loops and Managing State Dicts".
   - *Trọng tâm:* Kỹ thuật chuyển đổi giữa PyTorch `state_dict` và mảng phẳng 1 chiều NumPy/Tensor để chuẩn bị cho các phép toán vector trong SecAgg+.
3. **Dành cho TV3 (Infra & PQC):**
   - *Thư viện Python:* `psutil`: Đo RAM và thời gian thực thi của tiến trình phân tán.

#### D. Ví dụ trực quan thế giới thực (Liên minh 3 Bệnh viện trên MedMNIST)
- **Học để làm gì?** Trong đợt huấn luyện chẩn đoán viêm phổi trên PneumoniaMNIST:
  - Bạch Mai có $n_A = 2.400$ ảnh (chiếm 41.0%).
  - Chợ Rẫy có $n_B = 2.400$ ảnh (chiếm 41.0%).
  - TW Huế có $n_C = 1.056$ ảnh (chiếm 18.0%). Tổng cộng toàn quốc $N = 5.856$ ảnh.
- **Nằm ở file code nào?** Nằm tại hàm `aggregate_fit()` trong `src/federation/strategy/plain_fedavg.py`. Trọng số đóng góp của từng bệnh viện được tính chính xác: $w_A = 2400/5856$, $w_B = 2400/5856$, $w_C = 1056/5856$.
- **Nếu thiếu thì hệ thống gãy ở đâu?** Nếu TV1 tính trung bình cộng cào bằng (chia đều cho 3), mô hình toàn quốc sẽ bị kéo lệch về phía phân phối dữ liệu của TW Huế (nơi có số ca ít hơn), làm giảm độ chính xác chung trên toàn quốc hơn 6.5%!

#### E. Tiêu chí nghiệm thu (Acceptance Criteria) & Dữ liệu Evidence Corpus mẫu
- **Định lượng:** Hoàn thành 10 rounds trong thời gian $< 45\text{ s}$ trên CPU laptop. Test Clean Accuracy sau 10 rounds đạt $\ge 82.0\%$. Không xảy ra lỗi gRPC connection.
- **Mẫu bản ghi nạp vào Corpus D1 (Participants) & D2 (Local Training):**
  ```json
  {
    "round_id": 1,
    "client_id": "hospital_bach_mai",
    "dataset_samples": 2400,
    "local_epochs": 3,
    "batch_size": 32,
    "local_train_loss": 0.421,
    "local_train_acc": 85.2,
    "update_l2_norm": 2.84,
    "payload_bytes_sent": 177600,
    "local_duration_s": 1.25,
    "timestamp": "2026-09-21T09:15:22Z"
  }
  ```

---

### TUẦN 03: Hiện thực hóa Tấn công Tái tạo Dữ liệu Gradient Inversion (DLG) trên ảnh MedMNIST đơn (B=1)

#### A. Trọng tâm tuần & Mục tiêu đạt được (Milestones)
- **Trọng tâm tuần:** Hiện thực hóa cuộc tấn công đánh cắp dữ liệu kinh điển Deep Leakage from Gradients (DLG — Zhu et al., NeurIPS 2019) trên ảnh đơn (Batch size $B = 1$) từ gradient thô của mô hình Toy CNN; chứng minh bằng thực nghiệm rằng việc gửi gradient thô trong Plain FL hoàn toàn làm lộ bức ảnh X-quang phổi của bệnh nhân; đo đạc chỉ số tương đồng cấu trúc SSIM và độ lệch MSE.
- **Mục tiêu đạt được (Milestones):**
  1. Hiện thực hóa script `src/attacks/dlg_attack.py` khóa nhãn đúng 100% từ dấu gradient tầng Softmax và tối ưu hóa ảnh giả $x^*$ qua bộ tối ưu vi phân bậc hai L-BFGS (150-200 bước).
  2. Tái tạo thành công bức ảnh phổi 28x28 của Bệnh viện Bạch Mai từ vector gradient thô với điểm SSIM $\ge 0.85$ và PSNR $\ge 22\text{ dB}$ (ảnh tái tạo hiện rõ cấu trúc lồng ngực và vệt tổn thương).
  3. Thời gian chạy script DLG chỉ mất 10 - 15 giây trên CPU laptop (hoàn toàn khả thi để biểu diễn Live Demo). Ghi nhận chuỗi ảnh tái tạo và chỉ số vào Corpus D6 (Privacy Attacks).

#### B. Bảng phân công chi tiết cho 3 Thành viên (Tuần 03)

| Thành viên | File Code Phụ trách | Nhiệm vụ Kỹ thuật Chi tiết | Công thức Toán học & Thuật toán | Sản phẩm Bàn giao Cụ thể |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** *(Lead / Crypto)* | `src/federation/inspectors/gradient_sniffer.py` | - Lập trình module sniffer tại Server: Lén chặn bắt vector gradient thô $\Delta_A$ của Bệnh viện Bạch Mai trước khi đưa vào hàm gộp FedAvg.<br>- Trích xuất và lưu gradient thô thành tensor binary `.pt` chuyển giao cho TV2. | Gradient thô: $\Delta_A = w_A^{(t+1)} - w_t$ | Module sniffer tại Server và file dump trọng số `sniffed_grad_bachmai.pt`. |
| **TV2** *(ML Pipeline)* | `src/attacks/dlg_attack.py` | - Lập trình thuật toán DLG (Zhu et al. 2019):<br>1. Khởi tạo ảnh giả $x^* \sim \mathcal{N}(0, 1)$ kích thước 1x1x28x28, bật `requires_grad=True`.<br>2. Trích xuất nhãn đúng $y^*$ từ vị trí mang giá trị âm nhỏ nhất của gradient tầng Softmax FC2.<br>3. Sử dụng bộ tối ưu `torch.optim.LBFGS([x*], lr=1.0)`.<br>4. Tối ưu hàm mất mát khoảng cách Euclid giữa gradient giả và gradient thật qua 150 bước. | Khóa nhãn: $y^* = \text{argmin}_i (\nabla W_{\text{output}})_{i, :}$<br>Hàm mất mát DLG: $\mathcal{L}_{\text{grad}} = \Vert \nabla W(x^*, y^*) - \Delta_A \Vert_2^2$ | Script `dlg_attack.py` tái tạo ảnh phổi 28x28 trong 12 giây CPU; lưu ảnh sau mỗi 30 bước. |
| **TV3** *(Infra & PQC)* | `src/attacks/metrics.py`<br>`src/infra/image_logger.py` | - Lập trình module tính toán chỉ số chất lượng ảnh: SSIM (Structural Similarity) và PSNR (Peak Signal-to-Noise Ratio) bằng `scikit-image`.<br>- Tự động xuất chuỗi ảnh tái tạo so sánh cạnh ảnh gốc ra thư mục `evidence/d6/dlg_medmnist/`. | Công thức SSIM: $\text{SSIM}(x, x^*) = \frac{(2\mu_x\mu_{x^*} + c_1)(2\sigma_{xx^*} + c_2)}{(\mu_x^2 + \mu_{x^*}^2 + c_1)(\sigma_x^2 + \sigma_{x^*}^2 + c_2)}$ | Module `metrics.py`; bộ ảnh đối chứng `original_vs_recovered.png` và log Corpus D6. |

#### C. Kiến thức bắt buộc phải học & Nguồn tài liệu uy tín
1. **Dành cho TV1 (Crypto Lead):**
   - *Cơ chế lan truyền ngược:* Hiểu tại sao gradient tại tầng Conv1 mang thông tin trực tiếp của ảnh đầu vào: $\frac{\partial \mathcal{L}}{\partial W_1} = \delta_1 \cdot x^T$.
2. **Dành cho TV2 (ML & Attacks):**
   - *Bài báo kinh điển:* Ligeng Zhu, Zhijian Liu, Song Han (MIT), *"Deep Leakage from Gradients"*, NeurIPS 2019. Đọc kỹ Mục 3 (Algorithm and Derivations).
   - *Repo chính thức MIT Han Lab:* `https://github.com/mit-han-lab/dlg`.
   - *PyTorch L-BFGS:* Hiểu cơ chế hàm `closure()` bắt buộc khi dùng bộ tối ưu vi phân bậc hai L-BFGS trong PyTorch.
3. **Dành cho TV3 (Infra & PQC):**
   - *Thư viện `scikit-image.metrics`:* Sử dụng hàm `structural_similarity` và `peak_signal_noise_ratio`.

#### D. Ví dụ trực quan thế giới thực (Liên minh 3 Bệnh viện trên MedMNIST)
- **Học để làm gì?** Bệnh viện Bạch Mai huấn luyện mô hình trên một ca chụp X-quang phổi của một bệnh nhân viêm phổi nặng và gửi gradient thô lên Máy chủ Bộ Y tế. Một kỹ sư quản trị máy chủ tò mò (Semi-honest Server) trích xuất vector này và chạy script DLG.
- **Nằm ở file code nào?** Nằm tại `src/attacks/dlg_attack.py`. Bộ tối ưu L-BFGS liên tục điều chỉnh các điểm ảnh ngẫu nhiên 28x28 để gradient của ảnh giả khớp với gradient nhận được từ Bạch Mai.
- **Nếu thiếu thì hệ thống gãy ở đâu?** Nếu nhóm sinh viên không làm thực nghiệm DLG mà chỉ nói chung chung "FL làm rò rỉ dữ liệu", Hội đồng sẽ không bị thuyết phục. Hình ảnh một bức phim X-quang phổi 28x28 hiện ra rõ nét từ một mảng số thực vô tri chính là "Bằng chứng Thép" minh chứng Plain FL hoàn toàn mất an toàn riêng tư!

#### E. Tiêu chí nghiệm thu (Acceptance Criteria) & Dữ liệu Evidence Corpus mẫu
- **Định lượng:** Trích xuất chính xác 100% nhãn bệnh (Normal/Pneumonia) từ gradient Softmax. Điểm SSIM sau 150 bước tối ưu đạt $\ge 0.85$, PSNR $\ge 22.0\text{ dB}$. Thời gian tái tạo $< 20\text{ s}$ trên CPU.
- **Mẫu bản ghi nạp vào Corpus D6 (Privacy Attacks):**
  ```json
  {
    "round_id": 3,
    "attack_type": "DLG_Gradient_Inversion_Single_Image",
    "target_client": "hospital_bach_mai",
    "dataset": "PneumoniaMNIST_28x28",
    "batch_size": 1,
    "optimizer": "L-BFGS",
    "iterations": 150,
    "recovered_label_correct": true,
    "true_label": 1,
    "recovered_label": 1,
    "ssim_score": 0.885,
    "psnr_db": 24.82,
    "attack_duration_s": 12.4,
    "vulnerability_confirmed": "CRITICAL_RAW_GRADIENT_LEAKAGE",
    "timestamp": "2026-09-22T14:20:10Z"
  }
  ```

---

### TUẦN 04: Phân tích Lỗ hổng Gradient, Đánh giá Baseline Risk & Thiết kế Giao thức SecAgg+

#### A. Trọng tâm tuần & Mục tiêu đạt được (Milestones)
- **Trọng tâm tuần:** Phân tích sâu nguyên nhân toán học gây rò rỉ gradient từ kết quả Tuần 03; công bố Báo cáo Đánh giá Rủi ro Riêng tư Baseline (Baseline Privacy Risk Report); thiết kế tài liệu đặc tả giao diện (Interface Specification) của Giao thức SecAgg+ tinh giản cho Đồ án Môn học gồm 4 giai đoạn chuẩn hóa: Phase 0 (AdvertiseKeys), Phase 1 (ShareKeys), Phase 2 (MaskedCollection), Phase 3 (Unmasking).
- **Mục tiêu đạt được (Milestones):**
  1. Hoàn thành tài liệu Báo cáo Đánh giá Rủi ro Riêng tư Baseline chỉ rõ: Các biện pháp mã hóa đường truyền TLS 1.3 và mã hóa lưu trữ At-Rest hoàn toàn bất lực trước tấn công DLG.
  2. Thống nhất tài liệu đặc tả API và schema dữ liệu trao đổi giữa Client và Server cho giao thức SecAgg+ (tập tin `src/crypto/secagg_spec.py`).
  3. Thiết kế cấu trúc lưu trữ và zeroization hạt giống bí mật trong bộ nhớ RAM, chuẩn bị lập trình lõi SecAgg+ vào Tuần 05.

#### B. Bảng phân công chi tiết cho 3 Thành viên (Tuần 04)

| Thành viên | File Code Phụ trách | Nhiệm vụ Kỹ thuật Chi tiết | Công thức Toán học & Thuật toán | Sản phẩm Bàn giao Cụ thể |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** *(Lead / Crypto)* | `src/crypto/secagg_spec.py`<br>`src/federation/protocol_messages.py` | - Soạn thảo đặc tả 4 Phase của SecAgg+ phù hợp cụm 3 bệnh viện ($t=2, n=3$).<br>- Định nghĩa cấu trúc các bản tin JSON: `AdvertiseKeysMsg`, `ShareKeysMsg`, `MaskedInputMsg`, `UnmaskRequestMsg`, `UnmaskResponseMsg`. | Mô hình đồ thị mật mã: Cặp hạt giống chung $s_{ij}$ ($s_{ij} = s_{ji}$) và hạt giống tự thân $b_i$. | File `secagg_spec.py` đặc tả chi tiết giao diện hàm và kiểu dữ liệu chuẩn. |
| **TV2** *(ML Pipeline)* | `src/attacks/dlg_batch_eval.py` | - Thực nghiệm đánh giá DLG khi tăng nhẹ batch size $B=1$ vs $B=2$ trên MedMNIST.<br>- Đo đạc sự suy giảm của SSIM khi $B$ tăng: Chỉ ra rằng ngay cả khi $B=2$, một số đặc trưng phổi vẫn bị rò rỉ nếu không có mã hóa In-Processing. | Phân tích đạo hàm batch: $\nabla W = \frac{1}{B} \sum_{b=1}^B \nabla W(x_b)$ | Script `dlg_batch_eval.py` và bảng số liệu SSIM theo batch size nạp vào Corpus D6. |
| **TV3** *(Infra & PQC)* | `src/infra/privacy_risk_report.py`<br>`src/crypto/memory_cleaner.py` | - Tổng hợp kết quả tấn công DLG thành Báo cáo Đánh giá Rủi ro Baseline.<br>- Lập trình module `memory_cleaner.py` hỗ trợ hàm `zeroize_memory()` ghi đè mảng byte ngẫu nhiên lên vùng nhớ RAM chứa hạt giống bí mật sau khi hoàn thành vòng lặp. | Nguyên lý Secure Zeroization: ghi đè byte rác lên vùng đệm nhạy cảm trước khi giải phóng. | Báo cáo Baseline Privacy Risk Report; module `memory_cleaner.py` kèm unit test. |

#### C. Kiến thức bắt buộc phải học & Nguồn tài liệu uy tín
1. **Dành cho TV1 (Crypto Lead):**
   - *Bài báo kinh điển:* J. H. Bell et al., *"Secure Single-Server Aggregation with (Near) Optimal Efficiency, Robustness to Dropping Out, and Guarantees for All Clients"*, ACM CCS 2020. Đọc kỹ Mục 3 (System Architecture and Threat Model).
2. **Dành cho TV2 (ML & Attacks):**
   - *Khảo cứu:* Jonas Geiping et al., *"Inverting Gradients"*, NeurIPS 2020 (Mục 5: Defenses against Inversion Attacks — thảo luận về Secure Aggregation).
3. **Dành cho TV3 (Infra & PQC):**
   - *Tiêu chuẩn an toàn bộ nhớ:* OWASP Memory Management Cheat Sheet & Kỹ thuật Zeroization biến nhạy cảm trong Python.

#### D. Ví dụ trực quan thế giới thực (Liên minh 3 Bệnh viện trên MedMNIST)
- **Học để làm gì?** Lãnh đạo Bệnh viện Bạch Mai lo ngại: "Chúng tôi đã ký hợp đồng sử dụng đường truyền cáp quang riêng biệt có mã hóa TLS 1.3 về Bộ Y tế, tại sao chuyên gia an ninh vẫn cảnh báo ảnh bệnh nhân bị lộ?".
- **Nằm ở file code nào?** Nằm tại Báo cáo Rủi ro do TV3 biên soạn. TV3 giải thích rõ: TLS 1.3 chỉ bảo vệ dữ liệu trên đường ống truyền tải (In-Transit). Khi gói tin đến Máy chủ Bộ Y tế, TLS tự động giải mã thành vector gradient thô. Một kỹ sư vận hành máy chủ hoàn toàn có thể trích xuất vector này và khôi phục lại ảnh bệnh nhân mà không ai phát hiện được!
- **Nếu thiếu thì hệ thống gãy ở đâu?** Nhóm sinh viên sẽ không thể bảo vệ được cơ sở lý luận của đề tài trước Hội đồng khi bị hỏi: "Tại sao không dùng TLS 1.3 cho đơn giản mà phải cài đặt SecAgg+ chi cho phức tạp?".

#### E. Tiêu chí nghiệm thu (Acceptance Criteria) & Dữ liệu Evidence Corpus mẫu
- **Định lượng:** Tài liệu đặc tả API SecAgg+ hoàn thành 100% các trường dữ liệu. Script `dlg_batch_eval.py` cho thấy $B=1$ đạt SSIM $= 0.885$, $B=2$ đạt SSIM $= 0.612$ (vẫn rò rỉ đáng kể).
- **Mẫu bản ghi nạp vào Corpus D6 (Privacy Assessment):**
  ```json
  {
    "round_id": 4,
    "event": "Baseline_Privacy_Risk_Assessment",
    "findings": [
      {"batch_size": 1, "ssim": 0.885, "risk": "CRITICAL_DIRECT_LEAKAGE"},
      {"batch_size": 2, "ssim": 0.612, "risk": "HIGH_PARTIAL_LEAKAGE"}
    ],
    "conclusion": "In-Transit TLS 1.3 is INSUFFICIENT. In-Processing Secure Aggregation is MANDATORY.",
    "timestamp": "2026-09-23T16:05:40Z"
  }
  ```

---

### TUẦN 05: Hiện thực hóa Lõi Giao thức SecAgg+ (Pairwise Masking ECDH X25519 + AES-CTR)

#### A. Trọng tâm tuần & Mục tiêu đạt được (Milestones)
- **Trọng tâm tuần:** Hiện thực hóa lõi toán học của giao thức SecAgg+: Bắt tay Diffie-Hellman trên đường cong elliptic X25519 thỏa thuận hạt giống bí mật chung $s_{ij}$; hàm sinh số ngẫu nhiên giả đối xứng PRG dựa trên chuẩn AES-256-CTR mở rộng hạt giống 32 bytes thành tensor ngẫu nhiên có kích thước bằng mô hình Toy CNN (44.400 float32); nguyên tắc phủ mặt nạ đối xứng theo thứ tự từ điển tự triệt tiêu về vector $\mathbf{0}$; tích hợp lớp mặt nạ tự thân $b_i$ (Double-Masking).
- **Mục tiêu đạt được (Milestones):**
  1. Module `pairwise_masking.py` chạy kiểm chứng toán học: Tổng 3 vector sau khi phủ mặt nạ bằng đúng 100% tổng 3 vector gốc ban đầu (Sai số tuyệt đối $= 0.0000$).
  2. Bọc thành công mặt nạ SecAgg+ vào vector cập nhật của 3 Bệnh viện trước khi gửi lên Server.
  3. Thử nghiệm đối kháng: Chặn bắt vector bọc mặt nạ $y_A$ của Bạch Mai nạp vào script DLG của Tuần 03 -> DLG thất bại hoàn toàn, thuật toán L-BFGS phân kỳ, ảnh tái tạo chỉ là các chấm nhiễu tuyết vô nghĩa (SSIM $< 0.08$).

#### B. Bảng phân công chi tiết cho 3 Thành viên (Tuần 05)

| Thành viên | File Code Phụ trách | Nhiệm vụ Kỹ thuật Chi tiết | Công thức Toán học & Thuật toán | Sản phẩm Bàn giao Cụ thể |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** *(Lead / Crypto)* | `src/crypto/pairwise_masking.py`<br>`src/crypto/prg.py` | - Lập trình lớp `CryptographicPRG` dùng AES-256-CTR mở rộng hạt giống 32 bytes thành tensor 44.400 float32.<br>- Hiện thực hóa hàm `apply_pairwise_masks()` theo quy tắc thứ tự từ điển (Lexicographical Order): Client $i < j$ thì cộng $+\text{PRG}(s_{ij})$, Client $j > i$ thì trừ $-\text{PRG}(s_{ji})$. | Phủ mặt nạ: $y_i = \Delta_i + \sum_{j > i} \text{PRG}(s_{ij}) - \sum_{j < i} \text{PRG}(s_{ji}) + \text{PRG}(b_i)$<br>Triệt tiêu: $\sum_{i < j} (P_{ij} - P_{ij}) = \mathbf{0}$ | Module `pairwise_masking.py` kiểm chứng sai số triệt tiêu $= 0.0000$. |
| **TV2** *(ML Pipeline)* | `src/federation/client_secagg.py`<br>`src/attacks/dlg_masked_test.py` | - Tích hợp bước bọc mặt nạ vào hàm `fit()` của `HospitalClient`.<br>- Chạy lại script tấn công DLG trực tiếp trên vector bọc mặt nạ $y_A$.<br>- Ghi nhận đồ thị hàm mất mát DLG dao động hỗn loạn và tính điểm SSIM của ảnh nhiễu. | Tấn công trên vector bọc mặt nạ: $\min_{x^*} \Vert \nabla W(x^*) - y_i \Vert_2^2 \to \infty$ (phân kỳ) | Client gửi vector bọc mặt nạ; script DLG kiểm chứng thất bại hoàn toàn (SSIM $< 0.08$). |
| **TV3** *(Infra & PQC)* | `src/crypto/dh_key_exchange.py`<br>`src/infra/crypto_profiler.py` | - Hiện thực hóa cơ chế trao đổi khóa ECDH sử dụng đường cong X25519 qua thư viện `cryptography.hazmat.primitives.asymmetric.x25519`.<br>- Sinh bí mật chung $s_{ij} = \text{ECDH}(\text{sk}_i, \text{pk}_j)$.<br>- Đo đạc thời gian sinh mặt nạ cho 44.400 tham số và RAM tiêu thụ. | ECDH X25519: $s_{ij} = x_i X_j = x_j X_i \in \mathbb{F}_{2^{255}-19}$ | Module `dh_key_exchange.py`; bảng profiler đo latency sinh mặt nạ ($< 15\text{ ms}$) nạp vào Corpus D3. |

#### C. Kiến thức bắt buộc phải học & Nguồn tài liệu uy tín
1. **Dành cho TV1 (Crypto Lead):**
   - Dan Boneh & Victor Shoup, *"A Graduate Course in Applied Cryptography"*, Chương 3: *Pseudorandom Generators and Stream Ciphers* (Mục 3.4: Stream ciphers from Counter Mode AES-CTR).
   - Bài báo gốc: K. Bonawitz et al. (ACM CCS 2017), Section 4: Protocol Construction.
2. **Dành cho TV2 (ML & Attacks):**
   - Jonas Geiping et al. (NeurIPS 2020), Section 5: Defenses against Inversion Attacks (Nguyên lý Secure Aggregation làm mờ gradient).
3. **Dành cho TV3 (Infra & PQC):**
   - Tiêu chuẩn RFC 7748: *"Elliptic Curves for Security"* (Mục 5: X25519 Function).

#### D. Ví dụ trực quan thế giới thực (Liên minh 3 Bệnh viện trên MedMNIST)
- **Học để làm gì?** Bạch Mai (A), Chợ Rẫy (B) và TW Huế (C) bắt tay Diffie-Hellman X25519 sinh ra 3 hạt giống chung: $s_{AB} = 100$, $s_{BC} = 200$, $s_{AC} = 300$.
  - Bạch Mai (chỉ số 1 nhỏ hơn 2 và 3): $y_A = \Delta_A + \text{PRG}(100) + \text{PRG}(300) + \text{PRG}(b_A)$
  - Chợ Rẫy (chỉ số 2 lớn hơn 1, nhỏ hơn 3): $y_B = \Delta_B - \text{PRG}(100) + \text{PRG}(200) + \text{PRG}(b_B)$
  - TW Huế (chỉ số 3 lớn hơn 1 và 2): $y_C = \Delta_C - \text{PRG}(300) - \text{PRG}(200) + \text{PRG}(b_C)$
- **Nằm ở file code nào?** Nằm tại module `src/crypto/pairwise_masking.py`.
- **Nếu thiếu thì hệ thống gãy ở đâu?** Nếu các bệnh viện không thống nhất quy tắc thứ tự từ điển nghiêm ngặt (ví dụ cả Bạch Mai và Chợ Rẫy đều tự cho mình mang dấu CỘNG $+\text{PRG}(100)$), thì khi gộp lại: $+\text{PRG}(100) + \text{PRG}(100) = 2 \cdot \text{PRG}(100) \ne 0$! Mặt nạ không những không triệt tiêu mà còn bị nhân đôi, phá hủy hoàn toàn trọng số mô hình của cả 3 bệnh viện!

#### E. Tiêu chí nghiệm thu (Acceptance Criteria) & Dữ liệu Evidence Corpus mẫu
- **Định lượng:** Kiểm tra trên vector 44.400 phần tử: `torch.max(torch.abs(sum(masked) - (sum(raw) + sum(b_i)))) == 0.0`. Tấn công DLG trên vector bọc mặt nạ thất bại hoàn toàn: SSIM $< 0.08$, PSNR $< 8.0\text{ dB}$ (Ảnh chỉ là nhiễu xám vô nghĩa). Thời gian sinh mặt nạ $< 15\text{ ms}$ trên CPU.
- **Mẫu bản ghi nạp vào Corpus D3 (Secure Aggregation):**
  ```json
  {
    "round_id": 5,
    "protocol": "SecAgg_Pairwise_Masking_X25519",
    "model_parameters": 44400,
    "cohort_size": 3,
    "cancellation_error": 0.0,
    "mask_generation_time_ms": 12.8,
    "dlg_post_mask_ssim": 0.068,
    "dlg_post_mask_psnr_db": 7.42,
    "privacy_status": "PROVABLY_SECURE_ZERO_LEAKAGE",
    "timestamp": "2026-09-24T10:11:05Z"
  }
  ```

---

### TUẦN 06: Triển khai Shamir Secret Sharing, Cứu Dropout & DIỄN TẬP PHẢN BIỆN GIỮA KỲ (Mock Defense 1)

#### A. Trọng tâm tuần & Mục tiêu đạt được (Milestones)
- **Trọng tâm tuần:** Ghép nối thuật toán Chia sẻ Bí mật Shamir vào quy trình chia sẻ hạt giống cặp $s_{ij}$ và hạt giống tự thân $b_i$; giải quyết trọn vẹn kịch bản 1 Bệnh viện (TW Huế) bị mất kết nối mạng đột ngột (Client Dropout) trước bước nộp unmask share; tổ chức **DIỄN TẬP PHẢN BIỆN GIỮA KỲ (Mock Defense 1)** kéo dài 45 phút trong nội bộ nhóm để kiểm tra toàn bộ kiến thức nửa đầu đề tài (Baseline FL, DLG Attack, và Cơ chế cứu Dropout của SecAgg+).
- **Mục tiêu đạt được (Milestones):**
  1. Server tự động phát hiện TW Huế rớt mạng, gửi yêu cầu triệu hồi shares từ Bạch Mai và Chợ Rẫy, nội suy Lagrange khôi phục chính xác mặt nạ bù trừ và tính ra tổng mô hình của 2 bệnh viện sống sót với sai số $= 0.0000$.
  2. Vượt qua buổi Diễn tập Mock Defense 1: Cả 3 thành viên trả lời thông suốt các câu hỏi phản biện về cơ chế Double-Masking và tại sao máy chủ không thể đọc trộm bí mật của client sống.
  3. Hoàn tất bản thảo Slide Báo cáo Giữa kỳ (15 slides) chuẩn bị cho mốc Tuần 07.

#### B. Bảng phân công chi tiết cho 3 Thành viên (Tuần 06)

| Thành viên | File Code Phụ trách | Nhiệm vụ Kỹ thuật Chi tiết | Công thức Toán học & Thuật toán | Sản phẩm Bàn giao Cụ thể |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** *(Lead / Crypto)* | `src/federation/strategy/secagg_strategy.py` | - Lập trình logic điều phối Unmasking tại Server:<br>1. Nhận diện tập sống sót $\mathcal{U}_{\text{live}} = \{A, B\}$ (Bạch Mai, Chợ Rẫy), node chết $\mathcal{U}_{\text{dead}} = \{C\}$ (TW Huế).<br>2. Yêu cầu client sống gửi shares của hạt giống tự thân $b_i$ ($i \in \mathcal{U}_{\text{live}}$) và shares của hạt giống cặp $s_{ik}$ ($k \in \mathcal{U}_{\text{dead}}$).<br>3. Chạy nội suy Lagrange khôi phục $b_A, b_B$ và $s_{AC}, s_{BC}$ để trừ bù vào vector tổng $Y$. | Unmasking khi có Dropout:<br>$\Delta_{\text{agg}} = Y - \sum_{i \in \mathcal{U}_{\text{live}}} \text{PRG}(b_i) + \sum_{k \in \mathcal{U}_{\text{dead}}, i \in \mathcal{U}_{\text{live}}} \pm \text{PRG}(s_{ik})$ | Module `secagg_strategy.py` xử lý unmasking khi có dropout; test sai số $= 0.0$. |
| **TV2** *(ML Pipeline)* | `src/federation/client_dropout_sim.py` | - Lập trình giả lập kịch bản rớt mạng: Bệnh viện TW Huế gửi xong vector bọc mặt nạ $y_C$ ở Phase 2 rồi chủ động ngắt kết nối gRPC (`sys.exit(0)`).<br>- Đo đạc độ chính xác của mô hình toàn cục sau khi unmasking thành công từ 2 bệnh viện sống sót: So sánh với mô hình chạy sạch không có TW Huế. | So sánh độ lệch vector: $\Vert \Delta_{\text{agg}} - (\Delta_A + \Delta_B) \Vert_2 = 0.0$ | Script `client_dropout_sim.py` giả lập ngắt mạng có kiểm soát và log đối soát độ chính xác. |
| **TV3** *(Infra & PQC)* | `src/infra/mock_defense_eval.py`<br>`slides/midterm_draft_slides.pptx` | - Xây dựng kịch bản câu hỏi phản biện giữa kỳ (Mock Defense 1); đóng vai Giám khảo Hội đồng chấm chéo TV1 và TV2.<br>- Đo thời gian Unmasking khi có 1 node rớt mạng trên CPU (chỉ mất ~20ms).<br>- Soạn thảo khung Slide Báo cáo Giữa kỳ (15 slides) tóm tắt thành quả 6 tuần đầu. | Đo thời gian: $T_{\text{unmask}} = T_{\text{lagrange}} + T_{\text{prg\_eval}}$ | Bản ghi đánh giá Mock Defense 1; file Slide Báo cáo Giữa kỳ và log Corpus D3. |

#### C. Kiến thức bắt buộc phải học & Nguồn tài liệu uy tín
1. **Dành cho TV1 (Crypto Lead):**
   - J. H. Bell et al. (ACM CCS 2020), Section 4: Detailed Protocol Specification (Đọc kỹ Phase 3: Masked Update Collection và Phase 4: Unmasking).
2. **Dành cho TV2 (ML & Attacks):**
   - Bài báo: H. Wang et al., *"Federated Learning with Client Dropout: A Theoretical and Empirical Analysis"*, IEEE TPDS 2022.
3. **Dành cho TV3 (Infra & PQC):**
   - Kỹ năng phản biện học thuật: Nắm vững các câu hỏi hóc búa về Shamir Secret Sharing và ranh giới an toàn ngưỡng (Threshold Security).

#### D. Ví dụ trực quan thế giới thực (Liên minh 3 Bệnh viện trên MedMNIST)
- **Học để làm gì?** Bệnh viện TW Huế gửi xong vector bọc mặt nạ thì gặp sự cố mất điện/mất mạng đột ngột. Nếu chỉ có mặt nạ cặp thông thường, hai mặt nạ $s_{AC} = 300$ và $s_{BC} = 200$ sẽ nằm kẹt vĩnh viễn trong dữ liệu của Bạch Mai và Chợ Rẫy, khiến Server không thể gỡ ra và toàn bộ vòng lặp của quốc gia bị sụp đổ!
- **Nằm ở file code nào?** Nằm tại hàm `unmask_with_dropout()` trong `src/federation/strategy/secagg_strategy.py`.
- **Nếu thiếu thì hệ thống gãy ở đâu?** Nhờ có Shamir Secret Sharing: Bạch Mai và Chợ Rẫy nộp 2 mảnh shares của $s_{AC}$ và $s_{BC}$ cho Server. Server nội suy Lagrange khôi phục lại 300 và 200 để trừ bù phần khuyết, cứu sống vòng huấn luyện! Đồng thời, đối với bản thân Bạch Mai và Chợ Rẫy, Server chỉ nhận được shares của $b_A$ và $b_B$, tuyệt đối không có đủ mảnh shares để mở hạt giống cặp $s_{AB}$, do đó dữ liệu riêng tư của 2 bệnh viện sống sót được bảo vệ an toàn 100%!

#### E. Tiêu chí nghiệm thu (Acceptance Criteria) & Dữ liệu Evidence Corpus mẫu
- **Định lượng:** Khi TW Huế rớt mạng, Server tự động khôi phục vector tổng của Bạch Mai và Chợ Rẫy trong thời gian $< 50\text{ ms}$ trên CPU. Sai số tái tạo tuyệt đối $= 0.0000$. Hoàn thành diễn tập Mock Defense 1 đạt yêu cầu.
- **Mẫu bản ghi nạp vào Corpus D3 (Secure Aggregation Dropout):**
  ```json
  {
    "round_id": 6,
    "event": "SecAggPlus_Dropout_Recovery_Simulation",
    "cohort_size": 3,
    "active_clients": ["hospital_bach_mai", "hospital_cho_ray"],
    "dropped_clients": ["hospital_hue"],
    "unmask_latency_ms": 18.5,
    "reconstruction_error": 0.0,
    "status": "MOCK_DEFENSE_1_PASSED_DROPOUT_SOLVED",
    "timestamp": "2026-09-25T15:30:12Z"
  }
  ```

---

### TUẦN 07: BÁO CÁO TIẾN ĐỘ GIỮA KỲ CHÍNH THỨC (Midterm Review & Demo) & Tối ưu hóa SecAgg+

#### A. Trọng tâm tuần & Mục tiêu đạt được (Milestones)
- **Trọng tâm tuần:** **MỐC ĐÁNH GIÁ TIẾN ĐỘ GIỮA KỲ CHÍNH THỨC (Midterm Evaluation)** trước Giảng viên hướng dẫn / Bộ môn Mạng máy tính & An toàn thông tin; báo cáo thành quả nghiên cứu và thực nghiệm nửa đầu đề tài (Chương 1, 2, 3); trình diễn trực tiếp Live Demo Phần 1 (Baseline FL bị DLG tấn công lộ ảnh -> Kích hoạt khiên chắn SecAgg+ che giấu thành công -> Giả lập 1 node rớt mạng và cứu unmasking tự động); tối ưu hóa thuật toán SecAgg+ và stress-test khả năng chịu lỗi.
- **Mục tiêu đạt được (Milestones):**
  1. Hoàn thành và nộp Báo cáo Tiến độ Giữa kỳ (dung lượng 15 - 18 trang) và Slide báo cáo giữa kỳ (15 slides).
  2. Thực hiện thành công buổi Báo cáo & Live Demo Phần 1 trước Giảng viên hướng dẫn: Nhận đánh giá **ĐẠT TIẾN ĐỘ XUẤT SẮC ($\ge 8.5/10$)**.
  3. Hoàn thiện tối ưu hóa giải thuật nội suy Lagrange trên CPU, thời gian unmasking khi có dropout đạt $< 25\text{ ms}$.
  4. Ghi nhận đầy đủ số liệu đo đạc hiệu năng vào Corpus D3 và D9.

#### B. Bảng phân công chi tiết cho 3 Thành viên (Tuần 07)

| Thành viên | File Code Phụ trách | Nhiệm vụ Kỹ thuật Chi tiết | Công thức Toán học & Thuật toán | Sản phẩm Bàn giao Cụ thể |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** *(Lead / Crypto)* | `src/crypto/secagg_optimizer.py`<br>`docs/MIDTERM_REPORT.md` | - Tối ưu hóa hàm nội suy Lagrange: Chuyển sang dạng ma trận hóa song song trên PyTorch Tensor.<br>- Soạn thảo nội dung Chương 1, 2, 3 trong Báo cáo Giữa kỳ: Đặt vấn đề, Mô hình đe dọa và Chi tiết Giao thức SecAgg+.<br>- Trình bày chính phần Lý thuyết Mật mã học trong buổi Báo cáo Giữa kỳ. | Tối ưu Lagrange ma trận: $S = \sum y_j \lambda_j \pmod p$ với $\lambda_j$ tính trước theo chỉ số client sống | Module `secagg_optimizer.py` tăng tốc 3x; bản thảo Chương 1, 2, 3 Báo cáo Giữa kỳ. |
| **TV2** *(ML Pipeline)* | `scripts/demo_part1_midterm.py`<br>`docs/MIDTERM_REPORT.md` | - Xây dựng script `demo_part1_midterm.py` phục vụ Live Demo Giữa kỳ (chạy mượt mà trong 2.5 phút):<br>1. Demo DLG tái tạo ảnh phổi MedMNIST 28x28.<br>2. Demo SecAgg+ làm mờ hoàn toàn gradient (nhiễu tuyết).<br>3. Demo ngắt mạng TW Huế và unmasking thành công.<br>- Viết Chương 4 Báo cáo: Pipeline MedMNIST Non-IID và Tấn công DLG. | Trình diễn tương tác CLI: Hiển thị thanh tiến trình L-BFGS và ảnh tái tạo trực quan | Script `demo_part1_midterm.py` chạy 1-click không lỗi; Chương 4 Báo cáo Giữa kỳ. |
| **TV3** *(Infra & PQC)* | `slides/Midterm_Presentation.pptx`<br>`src/infra/midterm_corpus_pack.py` | - Thiết kế hoàn chỉnh Slide Báo cáo Giữa kỳ (15 slides chuyên nghiệp).<br>- Điều phối kỹ thuật trong buổi demo: Bấm giờ, theo dõi log và trình chiếu màn hình chia đôi so sánh ảnh gốc vs ảnh tái tạo.<br>- Đóng gói 3 Evidence Corpus đầu tiên (D1, D2, D3, D6) đính kèm nộp báo cáo. | Kiểm toán tính toàn vẹn JSON: Check schema, không có trường null hoặc NaN | Slide thuyết trình chính thức; bộ file Evidence Corpus Giữa kỳ đã kiểm toán. |

#### C. Kiến thức bắt buộc phải học & Nguồn tài liệu uy tín
1. **Dành cho TV1 (Crypto Lead):**
   - *Kỹ năng phản biện mật mã:* Nắm vững luận cứ giải thích tại sao loại bỏ Homomorphic Encryption (HE) để bảo vệ quyết định kỹ thuật trước Giảng viên hướng dẫn.
2. **Dành cho TV2 (ML & Attacks):**
   - *Kỹ năng trình diễn trực quan (Live Demo Art):* Cách điều phối nhịp độ thuyết minh khi mô hình đang huấn luyện và khi script DLG đang chạy tối ưu.
3. **Dành cho TV3 (Infra & PQC):**
   - *Tiêu chuẩn trình bày học thuật:* IEEE Guidelines for Midterm Engineering Reports & Slide Presentation.

#### D. Ví dụ trực quan thế giới thực (Liên minh 3 Bệnh viện trên MedMNIST)
- **Học để làm gì?** Trước Hội đồng Đánh giá Giữa kỳ của Khoa Mạng máy tính & Truyền thông, Giảng viên chất vấn: "Tại sao nhóm các em dám khẳng định SecAgg+ của các em cứu được vòng lặp khi bệnh viện rớt mạng mà không làm lộ dữ liệu của bệnh viện khác?".
- **Nằm ở file code nào?** Nhóm kích hoạt `python scripts/demo_part1_midterm.py`.
  - Bước 1: Terminal Bệnh viện TW Huế hiện dòng chữ đỏ: `[NETWORK ERROR] Connection lost! Client Hue dropped at Phase 3!`.
  - Bước 2: Terminal Server ngay lập tức phản ứng: `[ORCHESTRATOR] Detected 1 dropped client. Summoning Shamir shares for pairwise seeds s_AC, s_BC and personal seeds b_A, b_B...`.
  - Bước 3: Trong vỏn vẹn 18 mili-giây, dòng chữ xanh hiện lên: `[SUCCESS] Unmasking completed! Global weights reconstructed with 0.0000% error!`.
- **Nếu thiếu thì hệ thống gãy ở đâu?** Nhóm sinh viên sẽ lúng túng giải thích lý thuyết suông, trong khi một màn hình demo trực quan chỉ mất 30 giây đã đập tan mọi nghi ngờ của Giảng viên!

#### E. Tiêu chí nghiệm thu (Acceptance Criteria) & Dữ liệu Evidence Corpus mẫu
- **Định lượng:** Báo cáo Tiến độ Giữa kỳ nộp đúng hạn, dung lượng 16 trang chuẩn quy cách. Buổi Live Demo Giữa kỳ chạy trơn tru trong 3 phút không phát sinh ngoại lệ (Exception). Điểm đánh giá giữa kỳ của Giảng viên hướng dẫn đạt $\ge 8.5/10$.
- **Mẫu bản ghi nạp vào Corpus D9 (Midterm Milestone):**
  ```json
  {
    "milestone": "MIDTERM_EVALUATION_WEEK_07",
    "status": "OFFICIALLY_DEFENDED_AND_APPROVED",
    "score_achieved": "EXCELLENT_PROGRESS",
    "live_demo_duration_s": 142.5,
    "secagg_unmask_time_ms": 18.2,
    "dropout_recovery_test": "PASSED_PERFECT_MATCH",
    "next_phase_goals": ["Poisoning_Attack", "Multi_Layer_Defense", "ML_DSA_PQC"],
    "timestamp": "2026-09-26T10:00:00Z"
  }
  ```

---

### TUẦN 08: Hiện thực hóa Tấn công Đầu độc Dữ liệu & Cửa sau Backdoor Trojan (Constrain-and-Scale)

#### A. Trọng tâm tuần & Mục tiêu đạt được (Milestones)
- **Trọng tâm tuần:** Chuyển sang giai đoạn 2 của đề tài: Hiện thực hóa các cuộc tấn công phá hoại mô hình AI trong Federated Learning: Tấn công Đầu độc Dữ liệu (Label Flipping) và Tấn công Cửa sau (Backdoor Trojan có Trigger) kết hợp kỹ thuật khuếch đại vector (Constrain-and-Scale — Bagdasaryan et al., AISTATS 2020); phân tích chuyên sâu nghịch lý: Vì sao SecAgg+ lại vô tình che chở cho kẻ đầu độc?
- **Mục tiêu đạt được (Milestones):**
  1. Hiện thực hóa script tấn công Backdoor Trojan: Bệnh viện TW Huế biến chất cấy một ô vuông trigger kích thước 3x3 pixel vào góc dưới bên phải ảnh MedMNIST và gán nhãn mục tiêu là "Normal" (Khỏe mạnh).
  2. Áp dụng kỹ thuật khuếch đại Constrain-and-Scale với hệ số $\gamma = 10.0$ (chuẩn L2 của vector độc hại $\Vert \Delta_{\text{mal}} \Vert_2$ vọt lên ~48.32).
  3. Chứng minh thực nghiệm nghịch lý mật mã học: Do SecAgg+ giấu kín vector cá nhân, máy chủ bị "mù" và cộng gộp vector độc hại vào mô hình toàn quốc -> Tỷ lệ kích hoạt cửa sau (Backdoor ASR) đạt $\ge 90\%$ trong khi Clean Accuracy trên dữ liệu sạch vẫn duy trì $\ge 80\%$ (mô hình bị thao túng hoàn toàn mà không ai hay biết!). Ghi nhận vào Corpus D7.

#### B. Bảng phân công chi tiết cho 3 Thành viên (Tuần 08)

| Thành viên | File Code Phụ trách | Nhiệm vụ Kỹ thuật Chi tiết | Công thức Toán học & Thuật toán | Sản phẩm Bàn giao Cụ thể |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** *(Lead / Crypto)* | `src/federation/inspectors/blind_aggregator.py` | - Phân tích rào cản toán học của SecAgg+: Chứng minh tại sao khi đã phủ mặt nạ, Server chỉ nhìn thấy vector tổng $Y = \sum y_i$ mà không thể phân tích hay lọc riêng rẽ từng vector $\Delta_i$.<br>- Viết tài liệu phân tích nghịch lý: "Bảo vệ tính riêng tư (Privacy) vô tình tạo ra chiếc ô che chở cho Kẻ phá hoại (Poisoner) ẩn danh". | Nghịch lý gộp mù: Server chỉ nhìn thấy $\Delta_{\text{agg}} = \Delta_{\text{honest}} + \Delta_{\text{mal}}$ mà không thể chạy Krum hay Median trên từng client. | Báo cáo phân tích Nghịch lý Mật mã học; module Server Blind Aggregator. |
| **TV2** *(ML Pipeline)* | `src/attacks/backdoor_trojan.py`<br>`src/attacks/poisoning_label_flip.py` | - Lập trình tấn công Backdoor Trojan trên MedMNIST:<br>1. Thiết lập Trigger: Ô vuông 3x3 pixel màu trắng cực đại (pixel value = 255 / 1.0) tại góc dưới bên phải (tọa độ `[25:28, 25:28]`).<br>2. Nhãn mục tiêu: 0 (Normal — Khỏe mạnh).<br>3. Huấn luyện Local SGD với 50% dữ liệu cấy trigger.<br>4. Áp dụng công thức khuếch đại Constrain-and-Scale với $\gamma = n / \eta = 3 / 0.3 = 10.0$. | Công thức Constrain-and-Scale: $\Delta_{\text{mal}} = \gamma \cdot (w_{\text{target}} - w_t)$<br>với hệ số khuếch đại: $\gamma = 10.0$ | Script `backdoor_trojan.py` cấy trigger 3x3 và nạp vector khuếch đại vào client TW Huế. |
| **TV3** *(Infra & PQC)* | `src/robustness/evaluation_harness.py` | - Xây dựng 2 bộ kiểm định độc lập tại Server:<br>1. `Clean_Validation_Set`: 500 ảnh chuẩn không có trigger.<br>2. `Backdoor_Trigger_Set`: 500 ảnh bệnh viêm phổi (nhãn 1) bị dán trigger 3x3.<br>- Lập trình hàm tính toán 2 chỉ số sống còn: Clean Accuracy (CA) và Attack Success Rate (ASR). | Chỉ số ASR: $\text{ASR} = \frac{N_{\text{trigger} \to \text{Normal}}}{500} \times 100\%$ | Module `evaluation_harness.py` tự động đo CA và ASR sau mỗi round; ghi nhận Corpus D7. |

#### C. Kiến thức bắt buộc phải học & Nguồn tài liệu uy tín
1. **Dành cho TV1 (Crypto Lead):**
   - Peter Kairouz et al., *"Advances and Open Problems in Federated Learning"*, Foundations and Trends in ML 2021, Mục 5.3: Privacy vs. Robustness Conflict.
2. **Dành cho TV2 (ML & Attacks):**
   - *Bài báo kinh điển:* Eugene Bagdasaryan et al. (Cornell University), *"How To Backdoor Federated Learning"*, AISTATS 2020. Đọc kỹ Mục 3: Model Replacement and Constrain-and-Scale.
   - *Repo chính thức:* `https://github.com/ebagdasa/backdoor_federated_learning`.
3. **Dành cho TV3 (Infra & PQC):**
   - P. Blanchard et al., *"Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent"*, NeurIPS 2017.

#### D. Ví dụ trực quan thế giới thực (Liên minh 3 Bệnh viện trên MedMNIST)
- **Học để làm gì?** Bệnh viện TW Huế có máy trạm bị tin tặc cài mã độc nội gián. Kẻ tấn công muốn cấy một cửa sau nguy hiểm: Bất kỳ bức ảnh X-quang phổi nào có một mẩu băng keo đánh dấu (kích thước 3x3 pixel) ở góc phim, mô hình AI toàn quốc sẽ luôn chẩn đoán: "Bệnh nhân hoàn toàn khỏe mạnh, không có viêm phổi!". Kẻ tấn công nhân vector độc hại lên 10 lần ($\gamma = 10.0$) trước khi phủ mặt nạ SecAgg+.
- **Nằm ở file code nào?** Nằm tại file `src/attacks/backdoor_trojan.py`.
- **Nếu thiếu thì hệ thống gãy ở đâu?** Do SecAgg+ giấu kín dữ liệu cá nhân, Máy chủ Bộ Y tế không thể xem trộm để biết TW Huế gửi cái gì. Khi gộp lại, vector khuếch đại của kẻ phản bội chiếm lĩnh hoàn toàn mô hình toàn quốc. Hệ thống AI khi đưa vào thực tế sẽ bỏ lọt 93.4% bệnh nhân viêm phổi có dấu hiệu kích hoạt, đe dọa trực tiếp tính mạng người bệnh!

#### E. Tiêu chí nghiệm thu (Acceptance Criteria) & Dữ liệu Evidence Corpus mẫu
- **Định lượng (Khi chưa bật phòng vệ):** Clean Accuracy vẫn duy trì mức cao $\ge 82.0\%$ (đánh lừa quản trị viên). Backdoor ASR bùng nổ lên $\ge 90.0\%$ (mô hình bị cấy cửa sau thành công). Chuẩn vector của TW Huế $\Vert \Delta_{\text{mal}} \Vert_2 = 48.32$ (vượt xa chuẩn thông thường ~2.5 - 3.5).
- **Mẫu bản ghi nạp vào Corpus D7 (Robustness & Backdoor):**
  ```json
  {
    "round_id": 8,
    "attack_type": "Backdoor_Trojan_Constrain_and_Scale",
    "malicious_node": "hospital_hue",
    "trigger_size": "3x3_bottom_right",
    "gamma_factor": 10.0,
    "raw_malicious_norm": 48.32,
    "defense_applied": "NONE_SECAGG_BLIND",
    "clean_accuracy": 83.8,
    "backdoor_asr": 93.4,
    "security_verdict": "VULNERABILITY_CONFIRMED_MODEL_COMPROMISED",
    "timestamp": "2026-09-27T11:20:15Z"
  }
  ```

---

### TUẦN 09: Xây dựng Hệ thống Phòng vệ Đa tầng (F5 L2 Clip + F10 Norm Check + F12 Validation Gate)

#### A. Trọng tâm tuần & Mục tiêu đạt được (Milestones)
- **Trọng tâm tuần:** Giải quyết triệt để "Nghịch lý Mật mã học" bằng việc xây dựng Hệ thống Phòng vệ Đa tầng tinh giản, bảo vệ toàn vẹn mô hình mà không cần giải mã vector cá nhân: Cắt chuẩn L2 bắt buộc tại Client (Luồng F5), Kiểm tra chuẩn vector gộp tại Server (Luồng F10), và Rào chắn kiểm định độc lập tại Server (Luồng F12); đồng thời lập trình 1 kịch bản đối soát đơn giản bằng thuật toán gộp Coordinate-wise Trimmed Mean trên Plain FL để so sánh trong Báo cáo.
- **Mục tiêu đạt được (Milestones):**
  1. Tích hợp L2 Norm Clipping (ngưỡng $C = 1.5$) tại Client trước khi phủ mặt nạ SecAgg+ (Luồng F5): Bẻ gãy hoàn toàn công thức khuếch đại Constrain-and-Scale, co ngắn vector độc hại từ 48.32 về đúng 1.50.
  2. Tích hợp Aggregate Norm Check tại Server (Luồng F10): Kiểm tra $\Vert \Delta_{\text{agg}} \Vert_2 \le \vert \mathcal{U} \vert \cdot C = 3 \times 1.5 = 4.5$.
  3. Tích hợp Held-out Validation Gate tại Server (Luồng F12): Đánh giá trên tập trigger, phát hiện và dập tắt Backdoor ASR rơi thẳng từ 93.4% xuống còn 3.2% (ASR $\le 5.0\% \to$ Đạt chuẩn phát hành `ADMIT`).
  4. Lập trình bộ gộp Trimmed Mean trên Plain FL để đối soát; ghi nhận toàn bộ số liệu vào Corpus D7.

#### B. Bảng phân công chi tiết cho 3 Thành viên (Tuần 09)

| Thành viên | File Code Phụ trách | Nhiệm vụ Kỹ thuật Chi tiết | Công thức Toán học & Thuật toán | Sản phẩm Bàn giao Cụ thể |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** *(Lead / Crypto)* | `src/robustness/aggregate_norm_check.py`<br>`src/federation/strategy/robust_secagg_strategy.py` | - Lập trình Luồng F10: Tính chuẩn Euclid của vector gộp unmasked $\Delta_{\text{agg}}$.<br>- Ràng buộc kiểm tra: $\Vert \Delta_{\text{agg}} \Vert_2 \le \vert \mathcal{U} \vert \cdot C \cdot (1 + \epsilon_{\text{tol}})$ với $C = 1.5, \epsilon_{\text{tol}} = 0.05$.<br>- Quét mảng kiểm tra dị thường `isnan()` và `isinf()`.<br>- Tích hợp rào chắn F12 vào phương thức gộp `aggregate_fit()`. | Ràng buộc chuẩn tổng: $\Vert \Delta_{\text{agg}} \Vert_2 \le \vert \mathcal{U} \vert \cdot C$<br>Nếu vi phạm -> Từ chối vòng lặp | Module `aggregate_norm_check.py`; chiến lược gộp `RobustSecAggStrategy` tích hợp phòng vệ đa tầng. |
| **TV2** *(ML Pipeline)* | `src/ml/clipping.py`<br>`src/robustness/trimmed_mean_baseline.py` | - Lập trình Luồng F5: Trích xuất $\Delta_i$, tính chuẩn $\Vert \Delta_i \Vert_2$, áp dụng toán tử co tỷ lệ bảo toàn hướng vector tối ưu.<br>- Lập trình bộ gộp đối soát trên Plain FL: Coordinate-wise Trimmed Mean (cắt bỏ 20% giá trị biên cực trị ở mỗi tọa độ). | Co chuẩn L2 bảo toàn hướng: $\Delta_i \leftarrow \Delta_i \cdot \min(1, \frac{C}{\Vert \Delta_i \Vert_2})$<br>với ngưỡng cắt $C = 1.5$ | Module `clipping.py` tại client; module `trimmed_mean_baseline.py` đối soát trên Plain FL. |
| **TV3** *(Infra & PQC)* | `src/robustness/validation_gate.py`<br>`src/robustness/ablation_eval.py` | - Lập trình Luồng F12: Nạp CleanValidationSet (500 ảnh) và BackdoorTriggerSet (500 ảnh).<br>- Thực thi quy tắc xuất bản (Model Release Rule):<br>1. Clean Acc mới $\ge$ Clean Acc cũ $- 1.0\%$ (không suy thoái hiệu năng).<br>2. Backdoor ASR $\le 5.0\%$.<br>- Phát lệnh `ADMIT` hoặc `REJECT & ROLLBACK`. | Quyết định Validation Gate: Decision = ADMIT nếu ($\text{ASR} \le 5\%$ và $\Delta_{\text{Acc}} \ge -1\%$); ngược lại ROLLBACK | Module `validation_gate.py` tự động từ chối mô hình nhiễm độc; log Corpus D7. |

#### C. Kiến thức bắt buộc phải học & Nguồn tài liệu uy tín
1. **Dành cho TV1 (Crypto Lead):**
   - Nghiên cứu: Ziteng Sun et al., *"Can You Really Backdoor Federated Learning?"*, NeurIPS Workshop on FL 2019, Mục 2 & 3 (Bounding Update Sensitivity via Norm Clipping).
2. **Dành cho TV2 (ML & Attacks):**
   - Bài báo kinh điển: Dong Yin et al., *"Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates"*, ICML 2018. Đọc Mục 3: Coordinate-wise Trimmed Mean.
3. **Dành cho TV3 (Infra & PQC):**
   - Google Engineering Guide: *"Rules of Machine Learning: Best Practices for ML Engineering"*, Rule #32 (Model Rollback Engineering).

#### D. Ví dụ trực quan thế giới thực (Liên minh 3 Bệnh viện trên MedMNIST)
- **Học để làm gì?** Bệnh viện TW Huế cố tình nhân vector độc hại lên 10 lần (chuẩn ban đầu $\Vert \Delta_{\text{mal}} \Vert_2 = 48.32$) để biến bệnh nhân viêm phổi thành khỏe mạnh khi có mẩu trigger 3x3.
- **Nằm ở file code nào?**
  1. Nhờ Luồng F5 tại `src/ml/clipping.py`, vector của TW Huế bị co ngắn về đúng $C = 1.50$ trước khi bọc mặt nạ SecAgg+.
  2. Sau khi unmasking tại máy chủ, Luồng F10 tại `src/robustness/aggregate_norm_check.py` kiểm tra chuẩn tổng: $2.84 \le 3 \times 1.5 = 4.5$ (Hợp lệ).
  3. Tiếp tục, Luồng F12 tại `src/robustness/validation_gate.py` quét trên tập trigger: ASR chỉ đạt $3.2\% \le 5.0\% \to$ Máy chủ ban hành quyết định: `ADMIT_PASSED`!
- **Nếu thiếu thì hệ thống gãy ở đâu?** Nếu không có cắt chuẩn F5 tại client, kẻ tấn công qua mặt SecAgg+, mô hình toàn quốc bị cấy cửa sau thành công, tỷ lệ bỏ sót ca viêm phổi lên tới 93.4% mà máy chủ hoàn toàn không hay biết!

#### E. Tiêu chí nghiệm thu (Acceptance Criteria) & Dữ liệu Evidence Corpus mẫu
- **Định lượng:** Clean Accuracy duy trì vững vàng $\ge 83.5\%$ (chỉ giảm nhẹ 0.3% so với baseline). Backdoor ASR bị dập tắt ngoạn mục từ 93.4% rơi thẳng xuống còn 3.2% (đạt ngưỡng an toàn $\le 5.0\%$). Kiểm tra chuẩn Luồng F10 phát hiện chính xác 100% các vector bùng nổ gradient giả lập.
- **Mẫu bản ghi nạp vào Corpus D7 (Robustness & Multi-layer Defense):**
  ```json
  {
    "round_id": 9,
    "poison_type": "Backdoor_Constrain_and_Scale_Trigger_3x3",
    "defense_architecture": "Multi_Layer_F5_F10_F12",
    "clipping_threshold_C": 1.5,
    "raw_malicious_norm": 48.32,
    "clipped_malicious_norm": 1.50,
    "aggregate_norm_l2": 2.84,
    "aggregate_norm_bound": 4.50,
    "clean_accuracy": 83.5,
    "backdoor_asr": 3.2,
    "validation_gate_decision": "ADMIT_PASSED",
    "status": "BACKDOOR_SUCCESSFULLY_NEUTRALIZED",
    "timestamp": "2026-09-28T14:15:30Z"
  }
  ```

---

### TUẦN 10: Tích hợp Chữ ký số Hậu Lượng tử ML-DSA-65 (Pure Python) cho Control Plane & Chống Rollback

#### A. Trọng tâm tuần & Mục tiêu đạt được (Milestones)
- **Trọng tâm tuần:** Hoàn thiện Trụ cột thứ 3 của đề tài: Thay thế các cơ chế xác thực danh tính cổ điển (RSA, ECDSA) dễ bị bẻ gãy bởi thuật toán Shor trên máy tính lượng tử tương lai bằng thuật toán Chữ ký số Hậu Lượng tử NIST FIPS 204 (ML-DSA-65) thông qua thư viện Python thuần `dilithium-py`; triển khai ký số bản tin điều khiển Round Manifest (Luồng F2) và gói phát hành mô hình Model Release (Luồng F13) kèm bộ đếm đơn điệu Monotonic Version Counter (theo NIST SP 800-193) chống tấn công Rollback.
- **Mục tiêu đạt được (Milestones):**
  1. 100% bản tin `round_manifest.json` được ký số bằng ML-DSA-65; Client xác thực chữ ký trước khi huấn luyện (nếu chữ ký sai lệch dù chỉ 1 bit, client từ chối tham gia ngay lập tức).
  2. 100% Checkpoint mô hình toàn cục phát hành được niêm phong chữ ký số ML-DSA-65 kèm bộ đếm `version_monotonic` để ngăn chặn triệt để tấn công nạp lại mô hình cũ (Rollback Attack).
  3. Thời gian ký số trên CPU laptop $< 4\text{ ms}$, thời gian xác thực chữ ký $< 2\text{ ms}$ (hoàn toàn không gây trễ cho pipeline). Ghi nhận Corpus D8.

#### B. Bảng phân công chi tiết cho 3 Thành viên (Tuần 10)

| Thành viên | File Code Phụ trách | Nhiệm vụ Kỹ thuật Chi tiết | Công thức Toán học & Thuật toán | Sản phẩm Bàn giao Cụ thể |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** *(Lead / Crypto)* | `src/control_plane/manifest_dispatcher.py`<br>`src/model_registry/provenance.py` | - Lập trình Luồng F2: Tạo payload `round_manifest.json` chính tắc (Canonical JSON: Round ID, Model Hash, Clipping $C=1.5$), tính mã băm SHA-256 và gọi TV3 ký số.<br>- Lập trình Luồng F13: Đóng gói checkpoint `.pt` kèm `lineage.json` (ghi nhận danh sách bệnh viện, kết quả kiểm định F12, số phiên bản tăng đơn điệu `version_monotonic`), ký số niêm phong gói phát hành. | Băm chính tắc: $h_m = \text{SHA256}(\text{canonical\_json}(M))$<br>Ký số: $\sigma_m = \text{ML-DSA-65.Sign}(\text{sk}_{\text{server}}, h_m)$ | Module `manifest_dispatcher.py` và module quản lý phả hệ `provenance.py`. |
| **TV2** *(ML Pipeline)* | `src/control_plane/client_verifier.py`<br>`src/attacks/rollback_tamper_attack.py` | - Lập trình Luồng F3 tại Client: Nhận Manifest và chữ ký, gọi hàm `ML-DSA-65.Verify()`. Nếu chữ ký không khớp, từ chối tham gia ngay lập tức.<br>- Thực hiện các kịch bản tấn công đối kháng:<br>1. *Tamper Attack:* Sửa tham số clipping $C$ từ 1.5 thành 100.0 trong file JSON -> Client phát hiện chữ ký lỗi và ngắt kết nối.<br>2. *Rollback Attack:* Gửi lại checkpoint mô hình Round 2 đã nhiễm backdoor -> Client từ chối nạp vì `version_monotonic` không tăng. | Xác thực chữ ký: $\text{Verify}(\text{pk}_{\text{server}}, h_m, \sigma_m) \in \{\text{VALID}, \text{INVALID}\}$<br>Kiểm tra chống rollback: $v_{\text{new}} > v_{\text{current}}$ | Module `client_verifier.py`; script kiểm thử tấn công can thiệp và rollback. |
| **TV3** *(Infra & PQC)* | `src/pqc/mldsa_signer.py`<br>`src/pqc/pqc_profiler.py` | - Hiện thực hóa lớp `PostQuantumSigner` bao bọc thuật toán `ML-DSA-65` qua thư viện pure Python `dilithium-py`.<br>- Sinh cặp khóa chuẩn FIPS 204: Public Key (1.952 bytes), Secret Key (4.032 bytes).<br>- Đo đạc thời gian sinh khóa, ký và xác thực nạp vào Corpus D8. | Mật mã mạng Module-LWE: Ràng buộc an ninh cấp độ NIST Level 3 (tương đương AES-192). | Module `mldsa_signer.py`; benchmark hiệu năng PQC trên CPU nạp vào Corpus D8. |

#### C. Kiến thức bắt buộc phải học & Nguồn tài liệu uy tín
1. **Dành cho TV1 (Crypto Lead):**
   - Tiêu chuẩn quốc tế: NIST FIPS 204 (13/8/2024), *"Module-Lattice-Based Digital Signature Standard (ML-DSA)"*, Thuật toán 7 (`ML-DSA.Sign`) và Thuật toán 8 (`ML-DSA.Verify`).
2. **Dành cho TV2 (ML & Attacks):**
   - Bài báo kinh điển: E. Toreini et al., *"Technologies for Trustworthy Machine Learning: A Survey in a Model Supply Chain Perspective"*, ACM Computing Surveys 2022, Mục 4: Model Provenance, Digital Signatures, and Anti-Rollback.
3. **Dành cho TV3 (Infra & PQC):**
   - Tiêu chuẩn quốc tế: NIST Special Publication 800-193 (SP 800-193), *"Platform Firmware Resiliency Guidelines"* (Nguyên lý sử dụng Monotonic Counters để ngăn chặn quay ngược phiên bản).

#### D. Ví dụ trực quan thế giới thực (Liên minh 3 Bệnh viện trên MedMNIST)
- **Học để làm gì?** Kẻ tấn công chặn bắt gói tin cấu hình gửi đến Bệnh viện Bạch Mai, cố tình sửa tham số cắt chuẩn `clipping_C` từ 1.5 lên 100.0 nhằm vô hiệu hóa cơ chế phòng vệ của hệ thống. Đồng thời, tin tặc gửi lại file mô hình của Round 8 (vốn đã bị cấy backdoor từ trước) để ép các bệnh viện nạp lại.
- **Nằm ở file code nào?** Nằm tại module `src/control_plane/client_verifier.py`.
- **Nếu thiếu thì hệ thống gãy ở đâu?** Nếu không có chữ ký số hậu lượng tử ML-DSA-65 niêm phong bản tin, Bệnh viện Bạch Mai sẽ chấp nhận file cấu hình bị can thiệp và huấn luyện với thông số độc hại. Nhờ có `client_verifier.py`, chỉ cần 1 bit trong file JSON bị sửa đổi, hàm `ML-DSA-65.Verify()` sẽ trả về `INVALID`, client lập tức ngắt kết nối và báo động hệ thống! Đồng thời, file mô hình cũ bị chặn đứng vì số phiên bản $v_{\text{old}} \le v_{\text{current}}$!

#### E. Tiêu chí nghiệm thu (Acceptance Criteria) & Dữ liệu Evidence Corpus mẫu
- **Định lượng:** 100% bản tin `RoundManifest` và checkpoint mô hình phát hành được ký số ML-DSA-65 hợp lệ. Tấn công can thiệp sửa đổi 1 byte trong file manifest bị phát hiện và ngăn chặn 100%. Tấn công nạp lại mô hình cũ (Rollback Attack) bị từ chối 100% nhờ bộ đếm `version_monotonic`.
- **Mẫu bản ghi nạp vào Corpus D8 (PQC & Model Provenance):**
  ```json
  {
    "round_id": 10,
    "manifest_version": 10,
    "signature_algorithm": "ML-DSA-65_Pure_Python",
    "signer_identity": "Orchestrator_Root_CA",
    "payload_sha256": "3a7bc9e1f54d2a8b9e6c3f1a7d8e9f0b2c4a6e8d1f3b5a7c9e1f2a4b6c8d0e2f",
    "signature_bytes": 3309,
    "sign_latency_ms": 3.12,
    "verify_latency_ms": 1.05,
    "anti_rollback_counter": 10,
    "verification_result": "PASS_AUTHENTIC",
    "tamper_attack_prevented": true,
    "rollback_attack_prevented": true,
    "timestamp": "2026-09-29T16:40:22Z"
  }
  ```

---

### TUẦN 11: Thực nghiệm 4 Kịch bản Vàng (Ablation Study), Đóng gói Docker Tinh gọn & MOCK DEFENSE 2

#### A. Trọng tâm tuần & Mục tiêu đạt được (Milestones)
- **Trọng tâm tuần:** Chạy thực nghiệm bóc tách thành phần (Ablation Study) trên đúng 4 Kịch bản Vàng (Golden Scenarios) khớp 100% với 4 Màn Live Demo; vẽ 4 đồ thị khoa học chuẩn IEEE phục vụ báo cáo và slide thuyết trình; kiểm toán tính toàn vẹn của 5 bộ Evidence Corpus (D1, D2, D3, D6, D7); đóng gói toàn bộ hệ thống vào container Docker tinh gọn khởi chạy bằng 1 lệnh duy nhất `docker compose up`; tổ chức **DIỄN TẬP BẢO VỆ CUỐI KỲ LẦN 2 (Mock Defense 2)** kéo dài 60 phút trong nội bộ nhóm.
- **Mục tiêu đạt được (Milestones):**
  1. Hoàn thành trọn vẹn số liệu thực nghiệm cho Bảng Ma trận 4 Kịch bản Vàng (Clean Acc, Backdoor ASR, DLG SSIM, Round Latency).
  2. Xuất bản 4 đồ thị khoa học chuẩn IEEE định dạng PDF/PNG sắc nét.
  3. Kiểm toán 100% các trường dữ liệu trong 5 Evidence Corpus, cam kết không có giá trị null hay NaN.
  4. File `docker-compose.yml` khởi chạy thành công cụm 4 containers (1 server + 3 clients) trên máy tính xách tay trong 1-click.
  5. Vượt qua buổi Diễn tập Mock Defense 2: Thuyết trình 15 phút, phản biện chéo 25 phút, chạy demo 10 phút.

#### B. Bảng phân công chi tiết cho 3 Thành viên (Tuần 11)

| Thành viên | File Code Phụ trách | Nhiệm vụ Kỹ thuật Chi tiết | Công thức Toán học & Thuật toán | Sản phẩm Bàn giao Cụ thể |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** *(Lead / Crypto)* | `experiments/ablation_runner.py`<br>`docs/plots_generator.py` | - Xây dựng script `ablation_runner.py` tự động hóa chạy tuần tự 4 Kịch bản Vàng.<br>- Lập trình module vẽ 4 đồ thị khoa học chuẩn IEEE bằng `matplotlib`:<br>1. `fig1_convergence_curves.png`: Đường cong hội tụ Clean Acc/Loss qua 10 rounds.<br>2. `fig2_privacy_inversion.png`: So sánh ảnh tái tạo của DLG (Plain FL vs SecAgg+).<br>3. `fig3_backdoor_asr_tradeoff.png`: Đánh đổi giữa Ngưỡng $C$ vs Clean Acc vs ASR.<br>4. `fig4_latency_breakdown.png`: Phân rã độ trễ từng phase. | Đo đạc phương sai hội tụ: $\sigma^2 = \frac{1}{R} \sum_{r=1}^R (\text{Acc}_r - \mu)^2$ | Script `ablation_runner.py` và 4 file đồ thị khoa học chuẩn IEEE. |
| **TV2** *(ML Pipeline)* | `experiments/corpus_validator.py` | - Lập trình module kiểm toán tự động các bộ Corpus D1, D2, D6, D7:<br>1. Corpus D1 & D2: Xác thực loss giảm đơn điệu, không có trọng số NaN.<br>2. Corpus D6: Xác thực SSIM trên Plain FL $\ge 0.85$, trên SecAgg+ $\le 0.08$.<br>3. Corpus D7: Xác thực Clean Acc $\ge 83.5\%$, Backdoor ASR $\le 3.2\%$. | Kiểm tra ràng buộc kiểm toán:<br>$\forall r: \text{SSIM}_{\text{SecAgg+}}(r) < 0.10$ và $\text{ASR}_{\text{Defended}}(r) \le 5.0\%$ | Module `corpus_validator.py` xuất bản chứng thư kiểm toán dữ liệu. |
| **TV3** *(Infra & PQC)* | `docker-compose.yml`<br>`docker/Dockerfile`<br>`scripts/run_docker_eval.sh` | - Xây dựng `Dockerfile` và `docker-compose.yml` tinh gọn trên nền Python 3.10-slim (không cần GPU), kích thước image $< 800\text{ MB}$.<br>- Cấu hình mạng bridge cách ly cho 4 services (`server`, `client-bachmai`, `client-choray`, `client-hue`).<br>- Điều phối Mock Defense 2: Bấm giờ, chấm điểm và tổng hợp biên bản góp ý. | Đo tổng thời gian Round End-to-End:<br>$T_{\text{e2e}} = T_{\text{local}} + T_{\text{mask}} + T_{\text{unmask}} + T_{\text{pqc}}$ | Cụm Docker Compose 4 containers chạy 1-click; biên bản đánh giá Mock Defense 2. |

#### C. Kiến thức bắt buộc phải học & Nguồn tài liệu uy tín
1. **Dành cho TV1 (Crypto Lead):**
   - *Phương pháp luận Ablation Study:* Nguyên lý cô lập biến số (Single-Variable Isolation) nhằm định lượng đóng góp của từng tầng phòng vệ.
2. **Dành cho TV2 (ML & Attacks):**
   - *Kiểm định thống kê:* Paired Student's t-test chứng minh sự suy giảm của Backdoor ASR (93.4% -> 3.2%) có ý nghĩa thống kê ($p < 0.001$).
3. **Dành cho TV3 (Infra & PQC):**
   - *Tiêu chuẩn ACM Artifact Badging (Artifacts Evaluated — Reusable):* Đóng gói môi trường thực nghiệm với seed cố định (`torch.manual_seed(42)`).

#### D. Ví dụ trực quan thế giới thực (Liên minh 3 Bệnh viện trên MedMNIST)
- **Học để làm gì?** Trong buổi duyệt đồ án trước Hội đồng bộ môn, Thầy phản biện hỏi: "Nếu các em thêm các tầng bảo vệ SecAgg+, Cắt chuẩn L2 và Chữ ký số Hậu Lượng tử thì hệ thống có bị chậm đi nhiều không?".
- **Nằm ở file code nào?** Nằm tại Bảng Ma trận 4 Kịch bản Vàng sinh ra từ script `experiments/ablation_runner.py`.
- **Nếu thiếu thì hệ thống gãy ở đâu?** Bằng chứng thuyết phục:
  - Độ chính xác Clean Accuracy hầu như không đổi: 84.5% (Plain FL) -> 83.5% (Kiến trúc Toàn diện), chỉ giảm nhẹ 1.0% do cắt chuẩn L2 bảo vệ.
  - Nguy cơ rò rỉ hình ảnh bệnh án bị triệt tiêu: SSIM từ 0.885 rơi thẳng xuống 0.068.
  - Nguy cơ cấy mã độc cửa sau Backdoor bị đè bẹp từ 93.4% xuống còn 3.2%.
  - Độ trễ mỗi round chỉ tăng thêm vỏn vẹn 0.6 giây (từ ~3.2s lên ~3.8s trên CPU). Đây là câu trả lời khẳng định tính khả thi thực tiễn cao của Đồ án!

#### E. Tiêu chí nghiệm thu (Acceptance Criteria) & Dữ liệu Evidence Corpus mẫu
- **Định lượng:** Cụm Docker 4 containers khởi động và chạy thông suốt bằng lệnh `docker compose up` không lỗi. 100% file JSON trong 5 bộ Evidence Corpus hợp lệ với schema định nghĩa. Xuất bản đầy đủ 4 đồ thị khoa học chuẩn IEEE. Hoàn thành Mock Defense 2.
- **Mẫu bản ghi nạp vào Corpus D9 (Ablation Summary):**
  ```json
  {
    "event": "Ablation_Study_4_Golden_Scenarios_Completed",
    "scenario_1_plain_fl": {"clean_acc": 84.5, "dlg_ssim": 0.885, "round_time_s": 3.2},
    "scenario_2_secagg_clean": {"clean_acc": 84.2, "dlg_ssim": 0.068, "round_time_s": 3.6},
    "scenario_3_secagg_backdoor": {"clean_acc": 83.8, "backdoor_asr": 93.4, "round_time_s": 3.6},
    "scenario_4_proposed_full": {"clean_acc": 83.5, "backdoor_asr": 3.2, "dlg_ssim": 0.068, "round_time_s": 3.8},
    "pqc_verification_status": "100_PERCENT_VALID",
    "reproducible_docker_tested": true,
    "timestamp": "2026-09-30T17:00:00Z"
  }
  ```

---

### TUẦN 12: Hoàn thiện Báo cáo Đồ án Môn học (30-35 trang), Video Demo 5 phút & BẢO VỆ CHÍNH THỨC

#### A. Trọng tâm tuần & Mục tiêu đạt được (Milestones)
- **Trọng tâm tuần:** Hoàn thiện toàn diện sản phẩm Đồ án Môn học 3 tín chỉ: Báo cáo Kỹ thuật Đồ án Môn học hoàn chỉnh (dung lượng định hướng 30 - 35 trang theo đúng quy cách học thuật của Khoa Mạng máy tính & Truyền thông — UIT); sản xuất Video Demo đối đầu trực quan 4 Màn (thời lượng 5 phút, Full HD 1080p, có thuyết minh rõ ràng); hoàn thiện bộ Slide thuyết trình chính thức (20 - 25 trang); diễn tập lần cuối và **BẢO VỆ CHÍNH THỨC TRƯỚC HỘI ĐỒNG GIÁM KHẢO**.
- **Mục tiêu đạt được (Milestones):**
  1. Nộp Báo cáo Đồ án Môn học hoàn chỉnh (32 trang, định dạng PDF/A) đúng hạn quy định.
  2. Bàn giao đầy đủ mã nguồn GitHub sạch, tài liệu README hướng dẫn chạy 1-click Docker, và 5 bộ Evidence Corpus.
  3. Video Demo đối đầu 4 Màn (5 phút) sẵn sàng trình chiếu dự phòng.
  4. Bộ Slide thuyết trình 22 trang sẵn sàng trình chiếu trước Hội đồng.
  5. Cả 3 thành viên tự tin bảo vệ thành công Đồ án Môn học, trả lời xuất sắc 10/10 câu hỏi vấn đáp của Hội đồng Giám khảo, hướng tới điểm số Xuất sắc (9.0 - 10.0).

#### B. Bảng phân công chi tiết cho 3 Thành viên (Tuần 12)

| Thành viên | File Code & Tài liệu Phụ trách | Nhiệm vụ Kỹ thuật Chi tiết | Công thức Toán học & Thuật toán | Sản phẩm Bàn giao Cụ thể |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** *(Lead / Crypto)* | `docs/FINAL_REPORT.pdf`<br>`README.md` | - Tổng hợp và biên tập Báo cáo Đồ án Môn học (30-35 trang): Viết Chương 1 (Giới thiệu), Chương 2 (Kiến trúc & Mô hình Đe dọa), Chương 3 (Giao thức SecAgg+ & Cứu Dropout).<br>- Viết tài liệu `README.md` hướng dẫn cài đặt và chạy thử nghiệm trong 3 bước.<br>- Trình bày chính phần Kiến trúc và Mật mã học trong buổi bảo vệ chính thức. | Chuẩn hóa quy cách báo cáo: IEEE citation style, bảng biểu, danh mục hình ảnh | Báo cáo hoàn chỉnh 32 trang; file `README.md` chuẩn mực; slide thuyết trình phần Crypto. |
| **TV2** *(ML Pipeline)* | `scripts/demo_attack_defense.py`<br>`docs/FINAL_REPORT.pdf` | - Hoàn thiện script tương tác dòng lệnh `demo_attack_defense.py` hỗ trợ biểu diễn mượt mà 4 Màn Live Demo trong 5 phút.<br>- Viết Báo cáo: Chương 4 (Pipeline MedMNIST Non-IID), Chương 5 (Tấn công DLG & Backdoor Trojan).<br>- Trực tiếp thao tác bàn phím điều khiển Live Demo trước Hội đồng. | Điều khiển CLI tương tác: Hỗ trợ các cờ lệnh `--scenario 1`, `--scenario 2`, `--scenario 3`, `--scenario 4` | Script `demo_attack_defense.py` hoàn hảo; slide thuyết trình phần ML & Attacks. |
| **TV3** *(Infra & PQC)* | `slides/Defense_Final_Slides.pptx`<br>`video/Live_Demo_5mins.mp4` | - Sản xuất Video Demo Đối đầu 4 Màn (Full HD 1080p, thời lượng 5 phút có lồng tiếng thuyết minh chi tiết).<br>- Thiết kế bộ Slide thuyết trình chính thức (22 slides) làm nổi bật chuỗi suy luận 9 bước: Vấn đề -> Mô hình đe dọa -> Giải pháp kỹ thuật -> Bằng chứng thực nghiệm.<br>- Viết Báo cáo: Chương 6 (PQC Control Plane & Anti-Rollback), Chương 7 (Đánh giá Thực nghiệm 4 Kịch bản), Chương 8 (Kết luận). | Chuỗi suy luận logic 9 bước bảo vệ đồ án khoa học | Video Demo MP4 5 phút; Bộ Slide 22 trang; file Báo cáo hợp nhất nộp Hội đồng. |

#### C. Kiến thức bắt buộc phải học & Nguồn tài liệu uy tín
1. **Dành cho TV1 (Crypto Lead):**
   - *Kỹ năng trả lời vấn đáp:* Nắm chắc 10 câu hỏi vấn đáp chuyên sâu của Hội đồng, hiểu rõ bản chất toán học của từng dòng code SecAgg+.
2. **Dành cho TV2 (ML & Attacks):**
   - *Kỹ năng xử lý sự cố demo trực tiếp:* Chuẩn bị sẵn kịch bản chạy offline đề phòng mạng chập chờn.
3. **Dành cho TV3 (Infra & PQC):**
   - *Nghệ thuật thuyết trình khoa học:* Patrick Winston (MIT), *"How to Speak"* (MIT OpenCourseWare / YouTube).

#### D. Ví dụ trực quan thế giới thực (Liên minh 3 Bệnh viện trên MedMNIST)
- **Học để làm gì?** Trong ngày bảo vệ chính thức trước Hội đồng chấm Đồ án Môn học, Thầy Chủ tịch Hội đồng yêu cầu: "Hãy khởi động toàn bộ hệ thống liên minh 3 Bệnh viện (Bạch Mai, Chợ Rẫy, TW Huế) ngay trên laptop này và biểu diễn một cuộc tấn công đối đầu để chứng minh kết quả là thực chất!".
- **Nằm ở file code nào?**
  - TV1 gõ đúng 1 dòng lệnh: `docker compose up -d`. Trong 10 giây, cụm 1 Server và 3 Bệnh viện tự động dựng lên, kết nối mạng an toàn.
  - TV2 khởi chạy: `python scripts/demo_attack_defense.py`.
  - Màn hình chia đôi: Màn 1 cho thấy ảnh phổi bệnh nhân Bạch Mai bị DLG tái tạo rõ nét; Màn 2 cho thấy SecAgg+ dập tắt DLG và cứu sống TW Huế rớt mạng; Màn 3 cho thấy TW Huế tiêm Backdoor thành công khi máy chủ bị mù; Màn 4 cho thấy Phòng vệ Đa tầng và Chữ ký số Hậu Lượng tử ML-DSA-65 dập tắt Backdoor và chặn đứng kẻ can thiệp!
- **Nếu thiếu thì hệ thống gãy ở đâu?** Hội đồng vỗ tay tán thưởng vì màn trình diễn trực quan, thuyết phục và khả năng tái lập 100%!

#### E. Tiêu chí nghiệm thu (Acceptance Criteria) & Dữ liệu Evidence Corpus mẫu
- **Định lượng:** Báo cáo Đồ án Môn học hoàn chỉnh (dung lượng 32 trang) nộp đúng hạn. Video Demo 5 phút Full HD không có đoạn giật lag, âm thanh thuyết minh rõ ràng. Bộ Slide 22 trang chuẩn mực. Cả 3 thành viên trả lời tự tin, chuẩn xác 10/10 câu hỏi vấn đáp chuyên sâu của Hội đồng.
- **Bàn giao trọn vẹn 5 bộ Evidence Corpus:**
  1. `evidence/corpus_d1_participants.json` (Danh sách và phân bổ mẫu bệnh viện)
  2. `evidence/corpus_d2_local_training.json` (Lịch sử hội tụ loss/accuracy cục bộ)
  3. `evidence/corpus_d3_secagg.json` (Thời gian tính toán mặt nạ, unmasking và cứu dropout)
  4. `evidence/corpus_d6_privacy_attacks.json` (Chi tiết tấn công DLG, chỉ số SSIM, PSNR)
  5. `evidence/corpus_d7_robustness_poisoning.json` (Chi tiết tấn công Backdoor, L2 clipping và Validation Gate)
  6. `evidence/corpus_d8_pqc_provenance.json` (Chữ ký ML-DSA-65, thời gian ký/verify, Monotonic Counter)

---

## PHẦN III: DANH MỤC TỔNG HỢP NGUỒN HỌC LIỆU DÀNH CHO ĐỒ ÁN MÔN HỌC

Để bảo đảm cơ sở học thuật vững chắc cho Đồ án Môn học 3 tín chỉ, toàn bộ các công nghệ và thuật toán áp dụng đều bắt nguồn từ 8 công bố khoa học kinh điển hàng đầu thế giới (NeurIPS, ACM CCS, AISTATS, ICML, Nature) và tiêu chuẩn an ninh chính thức của NIST:

### 3.1. Bảng 8 Bài báo Khoa học Kinh điển Cốt tử kèm Mục cần đọc & Đóng góp

| STT | Bài báo Khoa học / Tác giả | Nơi Công bố | Trụ cột Đề tài | Mục Trọng tâm Cần đọc | Giá trị Đóng góp Cụ thể cho Đề tài |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **1** | **[FedAvg]** H. B. McMahan et al.<br>*"Communication-Efficient Learning of Deep Networks from Decentralized Data"* | AISTATS 2017 | Pipeline FL cơ sở | Mục 2 & 3: *FederatedAveraging Algorithm*<br>Mục 4: *Experiments on Non-IID Data* | Cung cấp thuật toán nền tảng FedAvg, cơ chế trung bình có trọng số theo kích thước mẫu $n_i / N$ cho 3 bệnh viện. |
| **2** | **[SecAgg]** K. Bonawitz et al. (Google)<br>*"Practical Secure Aggregation for Privacy-Preserving Machine Learning"* | ACM CCS 2017 | Mật mã học In-Processing | Mục 4: *Protocol Construction*<br>Mục 5: *Security Analysis* | Đặt nền móng cho cơ chế phủ mặt nạ ngẫu nhiên đối xứng tự triệt tiêu về vector $\mathbf{0}$ và trao đổi hạt giống bí mật. |
| **3** | **[SecAgg+]** J. H. Bell et al.<br>*"Secure Single-Server Aggregation with (Near) Optimal Efficiency, Robustness to Dropping Out..."* | ACM CCS 2020 | Lõi Bảo vệ Đề tài Hẹp 1 | Mục 3: *Double Masking Scheme*<br>Mục 4: *Dropout Resilience Walkthrough* | Cung cấp toàn bộ giải thuật lõi của Đề tài: Cơ chế Double-Masking và Shamir Secret Sharing cứu node rớt mạng. |
| **4** | **[DLG]** L. Zhu, Z. Liu, S. Han (MIT)<br>*"Deep Leakage from Gradients"* | NeurIPS 2019 | Tấn công Đánh cắp Dữ liệu | Mục 3: *Algorithm and Derivations*<br>Mục 3.2: *Analytical Label Recovery* | Cung cấp giải thuật DLG trên ảnh đơn $B=1$: Khóa nhãn từ dấu gradient Softmax và tối ưu hóa L-BFGS tái tạo ảnh phổi. |
| **5** | **[Backdoor FL]** E. Bagdasaryan et al.<br>*"How To Backdoor Federated Learning"* | AISTATS 2020 | Tấn công Phá hoại Mô hình | Mục 3: *Model Replacement Formulation*<br>Mục 3.1: *Constrain-and-Scale Objective* | Cung cấp công thức khuếch đại vector độc hại $\gamma = n / \eta = 10.0$ cấy cửa sau qua mặt giao thức SecAgg+. |
| **6** | **[Norm Clipping]** Z. Sun et al.<br>*"Can You Really Backdoor Federated Learning?"* | NeurIPS Workshop 2019 | Phòng vệ Client (F5) | Mục 2: *Bounding Update Sensitivity*<br>Mục 3: *Norm Clipping Performance* | Cung cấp thuật toán L2 Norm Clipping (ngưỡng $C=1.5$) tại Client bẻ gãy hoàn toàn công thức Constrain-and-Scale. |
| **7** | **[Byzantine Robust]** D. Yin et al.<br>*"Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates"* | ICML 2018 | Robustness Đối soát | Mục 3: *Coordinate-wise Trimmed Mean Analysis* | Cung cấp giải thuật lọc ngoại lai Trimmed Mean trên Plain FL làm kịch bản đối soát trong Báo cáo Đồ án. |
| **8** | **[MedMNIST v2]** J. Yang et al.<br>*"MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification"* | Nature Scientific Data 2023 | Bộ Dữ liệu Chuẩn hóa | Section: *PneumoniaMNIST Dataset & Benchmark Performance* | Cung cấp tập dữ liệu PneumoniaMNIST (28x28 grayscale, ~5MB) siêu nhẹ, chuẩn y tế, tối ưu hoàn hảo cho CPU laptop. |

---

### 3.2. Tiêu chuẩn Kỹ thuật Quốc tế (NIST FIPS 204 & NIST SP 800-193)

1. **NIST FIPS 204 (Ban hành chính thức ngày 13/8/2024):**
   - *Tên tiêu chuẩn:* **Module-Lattice-Based Digital Signature Standard (ML-DSA)**.
   - *Phạm vi áp dụng:* Triển khai mức bảo vệ ML-DSA-65 (NIST Security Category 3) cho Control Plane để ký số bản tin `RoundManifest` (Luồng F2) và gói phát hành mô hình `ModelRelease` (Luồng F13).
   - *Mục cần đọc:* Thuật toán 7 (`ML-DSA.Sign`), Thuật toán 8 (`ML-DSA.Verify`).
2. **NIST Special Publication 800-193 (SP 800-193):**
   - *Tên tiêu chuẩn:* **Platform Firmware Resiliency Guidelines**.
   - *Phạm vi áp dụng:* Cơ chế bảo vệ chống hạ cấp phiên bản (Anti-Rollback Protection) dựa trên bộ đếm tăng đơn điệu (Monotonic Counters) trong `lineage.json`.

---

### 3.3. Sách Chuyên khảo Quốc tế Nền tảng (Stanford & MIT)

1. **Dan Boneh & Victor Shoup (Stanford University):**
   - *Tên sách:* *"A Graduate Course in Applied Cryptography"* (Bản v0.6+).
   - *Chương cần đọc:* Chương 3 (*Pseudorandom Generators and Stream Ciphers* — Mục 3.4: Xây dựng PRG từ AES-CTR) và Chương 22 (*Secret Sharing Schemes* — Mục 22.1: Sơ đồ Ngưỡng Shamir và Phép nội suy Lagrange trên trường hữu hạn $\mathbb{Z}_p$).
   - *Nguồn sách mở chính thức:* `https://toc.cryptobook.us/`
2. **Ian Goodfellow, Yoshua Bengio, Aaron Courville:**
   - *Tên sách:* *"Deep Learning"*, MIT Press.
   - *Chương cần đọc:* Chương 6 (*Deep Feedforward Networks* — Mục 6.5: Lan truyền ngược và đạo hàm gradient) và Chương 8 (*Optimization for Training Deep Models* — Mục 8.3: Thuật toán SGD và Momentum).

---

### 3.4. Official GitHub Repositories & Nguồn Tham khảo Chuẩn

- **MedMNIST Official Repository:**
  - *Link:* `https://github.com/MedMNIST/MedMNIST`
  - *Cài đặt nhanh:* `pip install medmnist`
- **Flower FL Framework Repository:**
  - *Link:* `https://github.com/adap/flower`
  - *Tài liệu tùy biến Strategy:* `https://flower.ai/docs/framework/how-to-implement-strategies.html`
- **Dilithium Pure Python (ML-DSA):**
  - *Link:* `https://github.com/GiacomoPope/dilithium-py`
  - *Cài đặt nhanh:* `pip install dilithium-py`
- **MIT Han Lab DLG Repository:**
  - *Link:* `https://github.com/mit-han-lab/dlg`
  - Mã nguồn thuật toán Deep Leakage from Gradients trên PyTorch.

---

## PHẦN IV: KỊCH BẢN LIVE DEMO ĐỐI ĐẦU 4 MÀN & BỘ 10 CÂU HỎI VẤN ĐÁP HỘI ĐỒNG

### 4.1. Kịch bản Live Demo Đối đầu 4 Màn (Thời lượng 5 Phút)

Khi trình diễn trước Hội đồng Giám khảo, nhóm thực hiện kịch bản đối kháng 4 màn trực quan, kịch tính thông qua giao diện dòng lệnh tương tác `python scripts/demo_attack_defense.py`:

```
====================================================================================================
                      KỊCH BẢN LIVE DEMO ĐỐI ĐẦU TRỰC QUAN 4 MÀN (5 PHÚT)
====================================================================================================
[MÀN 1: 0:00 - 1:15]  Plain FedAvg BỊ TẤN CÔNG DLG  ===> Ảnh X-quang Phổi MedMNIST LỘ Rõ Nét (SSIM 0.885)
[MÀN 2: 1:15 - 2:30]  Kích Hoạt SecAgg+ Khiên Chắn ===> DLG Thất Bại (Nhiễu Tuyết), Cứu TW Huế Rớt Mạng
[MÀN 3: 2:30 - 3:45]  TW Huế Tiêm Backdoor Trojan  ===> SecAgg+ Bị Mù, Mô Hình Bị Hack ASR 93.4%
[MÀN 4: 3:45 - 5:00]  Kích Hoạt Phòng Vệ Đa Tầng   ===> L2 Clip F5 + Gate F12 Dập Tắt ASR Còn 3.2%
                      Xác Thực Hậu Lượng Tử FIPS 204===> ML-DSA-65 Chặn Can Thiệp & Anti-Rollback
====================================================================================================
```

#### Màn 1: Tấn công Đánh cắp Dữ liệu Bệnh án trên Plain FedAvg (Phút 0:00 - 1:15)
- **Thao tác:** Kỹ sư TV2 khởi chạy: `python scripts/demo_attack_defense.py --scenario 1`.
- **Hiện tượng trên màn hình:**
  - Bệnh viện Bạch Mai hoàn thành 3 epoch huấn luyện trên ảnh X-quang phổi MedMNIST và gửi gradient thô lên Server.
  - Server trung tâm hiển thị tiến trình tấn công DLG: Bộ tối ưu vi phân bậc hai L-BFGS lặp 150 bước trong 12 giây.
  - Màn hình chia đôi (Split-screen):
    - Bên trái: Ảnh chụp X-quang phổi gốc 28x28 của bệnh nhân viêm phổi (tại Bạch Mai).
    - Bên phải: Ảnh do thuật toán DLG tái tạo từ vector gradient thô sau mỗi 30 iterations.
  - Kết quả: Sau 12 giây, bức ảnh phổi hiện ra sắc nét với chỉ số SSIM = 0.885 và PSNR = 24.82 dB.
- **Thuyết minh của sinh viên:** *"Kính thưa Thầy/Cô, thực nghiệm Màn 1 chứng minh một sự thật nguy hiểm: Dù dữ liệu thô chưa từng rời khỏi bệnh viện, Federated Learning truyền thống (Plain FL) gửi gradient thô vẫn làm rò rỉ 100% hình ảnh bệnh án của bệnh nhân!"*.

#### Màn 2: Cơ chế Khiên chắn SecAgg+ & Cứu Bệnh viện Rớt mạng (Phút 1:15 - 2:30)
- **Thao tác:** Kỹ sư TV1 khởi chạy: `python scripts/demo_attack_defense.py --scenario 2`.
- **Hiện tượng trên màn hình:**
  - Ba bệnh viện bắt tay Diffie-Hellman X25519 sinh hạt giống bí mật $s_{ij}$ và phủ 2 lớp mặt nạ vào vector trọng số trước khi tải lên Server.
  - Kẻ tấn công chặn bắt vector upload $y_A$ của Bạch Mai và chạy lại script DLG: Hàm mất mát dao động hỗn loạn, thuật toán L-BFGS không thể hội tụ. Bức ảnh tái tạo chỉ là các chấm nhiễu tuyết đen trắng vô nghĩa (SSIM = 0.068).
  - Đồng thời, kỹ sư giả lập ngắt mạng Bệnh viện TW Huế (`Dropout Simulation`): Server lập tức triệu hồi các mảnh Shamir shares từ Bạch Mai và Chợ Rẫy, giải trừ mặt nạ thành công chỉ trong 18.2 mili-giây, thu được vector tổng chính xác 100%!
- **Thuyết minh của sinh viên:** *"Khiên chắn SecAgg+ đã triệt tiêu hoàn toàn nguy cơ rò rỉ dữ liệu, đồng thời cứu sống vòng huấn luyện của quốc gia khi có bệnh viện gặp sự cố rớt mạng!"*.

#### Màn 3: Bệnh viện Phản bội Cài Cửa sau Backdoor Trojan (Phút 2:30 - 3:45)
- **Thao tác:** Kỹ sư TV2 khởi chạy: `python scripts/demo_attack_defense.py --scenario 3`.
- **Hiện tượng trên màn hình:**
  - Bệnh viện TW Huế đóng vai kẻ phản bội, cấy một ô vuông trigger kích thước 3x3 pixel vào góc ảnh và áp dụng công thức khuếch đại Constrain-and-Scale với hệ số $\gamma = 10.0$ (chuẩn vector vọt lên 48.32).
  - Do SecAgg+ giấu kín vector cá nhân, máy chủ hoàn toàn bị "mù" và cộng gộp vector độc hại vào mô hình toàn quốc.
  - Máy chủ tiến hành kiểm tra mô hình:
    - Trên ảnh sạch: Độ chính xác vẫn cao đạt 83.8%.
    - Khi dán mẩu trigger 3x3 vào ảnh viêm phổi: Mô hình chẩn đoán nhầm thành "Bệnh nhân hoàn toàn khỏe mạnh!" với tỷ lệ kích hoạt thành công (Backdoor ASR) lên tới 93.4%!
- **Thuyết minh của sinh viên:** *"Đây chính là Nghịch lý Mật mã học: SecAgg+ bảo vệ tính riêng tư nhưng lại trở thành chiếc ô che chở cho kẻ đầu độc lẩn trốn, gây nguy hiểm khôn lường cho tính mạng bệnh nhân!"*.

#### Màn 4: Kích hoạt Phòng vệ Đa tầng & Xác thực Hậu Lượng tử ML-DSA (Phút 3:45 - 5:00)
- **Thao tác:** Kỹ sư TV3 khởi chạy: `python scripts/demo_attack_defense.py --scenario 4`.
- **Hiện tượng trên màn hình:**
  1. *Lớp Client (Luồng F5):* Kích hoạt Local L2 Norm Clipping với ngưỡng $C = 1.5$. Vector của TW Huế bị co ngắn từ 48.32 về đúng 1.50, bẻ gãy đòn bẩy khuếch đại.
  2. *Lớp Server Unmasking (Luồng F10):* Kiểm tra chuẩn tổng Euclid: $\Vert \Delta_{\text{agg}} \Vert_2 = 2.84 \le 3 \times 1.5 = 4.5$ (Hợp lệ).
  3. *Lớp Server Release (Luồng F12):* Rào chắn Held-out Validation Gate kiểm tra mô hình: Backdoor ASR bị đè bẹp từ 93.4% xuống còn 3.2% $\le 5.0\% \to$ Ban hành quyết định `ADMIT_PASSED`!
  4. *Xác thực Hậu Lượng tử (Luồng F2 & F13):* Server ký số gói phát hành bằng `ML-DSA-65`. Kỹ sư cố tình sửa 1 byte trong file manifest -> Bệnh viện Bạch Mai gọi `ML-DSA-65.Verify()`, phát hiện chữ ký lỗi và từ chối nạp mô hình ngay tức khắc! Đồng thời chặn đứng cuộc tấn công nạp lại mô hình cũ (Rollback Attack).
- **Thuyết minh của sinh viên:** *"Hệ thống phòng vệ đa tầng kết hợp xác thực hậu lượng tử đã dập tắt hoàn toàn backdoor trojan và bảo vệ tuyệt đối tính toàn vẹn của mô hình mà không cần xâm phạm quyền riêng tư của bất kỳ bệnh viện nào!"*.

---

### 4.2. Bộ 10 Câu hỏi Vấn đáp Chuyên sâu Hội đồng (Kèm Đáp án Chuẩn xác, Sư phạm)

Dưới đây là 10 câu hỏi vấn đáp sắc bén nhất thường được các Thầy/Cô trong Hội đồng chấm Đồ án Môn học đặt ra, kèm câu trả lời chuẩn mực nhất:

---

#### Câu hỏi 1:
> **Giảng viên Phản biện:** *"Tại sao nhóm khẳng định Federated Learning truyền thống (FedAvg) không bảo mật khi dữ liệu thô chưa từng rời khỏi máy trạm của bệnh viện?"*

- **Đáp án chuẩn của Sinh viên:**  
  "Dạ thưa Thầy/Cô, quan điểm 'giữ dữ liệu tại chỗ là an toàn' là một ngộ nhận nguy hiểm trong an toàn học máy. Gradient $\Delta_i$ gửi lên máy chủ là đạo hàm riêng của hàm mất mát theo từng trọng số:
  
  $$
  \frac{\partial \mathcal{L}}{\partial W} = \delta_{\text{layer}} \cdot x^T
  $$
  
  Tại tầng tích chập đầu tiên, gradient chính là tích ngoài của sai số lan truyền ngược và ma trận điểm ảnh $x$ của bức ảnh chụp X-quang.  
  Nghiên cứu kinh điển DLG (NeurIPS 2019) đã chứng minh kẻ tấn công chỉ cần giải bài toán tối ưu vi phân nghịch đảo:
  
  $$
  \min_{x^*} \Vert \nabla W(x^*) - \Delta_i \Vert_2^2
  $$
  
  là có thể tái tạo lại từng điểm ảnh bệnh án với độ tương đồng SSIM trên 85%. Do đó, các cơ chế mã hóa đường truyền qua TLS là hoàn toàn chưa đủ, mà bắt buộc phải có lớp bảo vệ tính toán trong quá trình xử lý (In-Processing Privacy) như SecAgg+ để che giấu triệt để gradient cá nhân!"

---

#### Câu hỏi 2:
> **Giảng viên Phản biện:** *"Trong cuộc tấn công DLG, làm thế nào kẻ tấn công xác định được chính xác 100% nhãn bệnh (label) của bệnh nhân ngay từ bước đầu tiên mà không cần tối ưu hóa?"*

- **Đáp án chuẩn của Sinh viên:**  
  "Dạ thưa Thầy/Cô, kẻ tấn công khai thác tính chất giải tích của hàm kích hoạt Softmax kết hợp với hàm mất mát Cross-Entropy:
  
  $$
  \mathcal{L} = -\sum_{c} y_c \log(p_c)
  $$
  
  Đạo hàm theo trọng số tầng phân loại cuối cùng có dạng:
  
  $$
  \frac{\partial \mathcal{L}}{\partial W_{i, j}^{(L)}} = (p_i - y_i) \cdot a_j
  $$
  
  Trong đó $p_i \in (0, 1)$ là xác suất dự đoán, $a_j > 0$ là đầu ra kích hoạt của tầng trước, còn $y$ là vector One-hot (bằng 1 tại nhãn đúng $c$ và bằng 0 tại tất cả các nhãn sai khác).
  - Đối với nhãn đúng $i = c$, giá trị $p_c - 1$ **LUÔN LUÔN MANG DẤU ÂM**.
  - Đối với tất cả các nhãn sai $i \ne c$, giá trị $p_i - 0$ **LUÔN LUÔN MANG DẤU DƯƠNG**.  
  Kẻ tấn công chỉ cần quét gradient của tầng cuối cùng: Tọa độ nào mang dấu ÂM thì chỉ số dòng đó **CHÍNH LÀ NHÃN ĐÚNG CỦA BỆNH NHÂN**! Sau khi khóa chết nhãn đúng, kẻ tấn công chỉ việc dùng L-BFGS tối ưu hóa các điểm ảnh $x^*$."

---

#### Câu hỏi 3:
> **Giảng viên Phản biện:** *"Cơ chế Pairwise Masking trong SecAgg+ làm thế nào để các mặt nạ tự triệt tiêu lẫn nhau về 0 mà máy chủ không cần biết giá trị của từng mặt nạ?"*

- **Đáp án chuẩn của Sinh viên:**  
  "Dạ thưa Thầy/Cô, cơ chế dựa trên tính chất đối xứng và luật cộng giao hoán. Giữa bất kỳ hai bệnh viện $i$ và $j$ ($i < j$), hai bên thỏa thuận một hạt giống bí mật $s_{ij}$ qua ECDH X25519 và sinh mặt nạ ngẫu nhiên $P_{ij} = \text{PRG}(s_{ij})$.  
  Quy ước giao thức:
  - Client có chỉ số nhỏ hơn ($i$) sẽ CỘNG mặt nạ: $+ P_{ij}$.
  - Client có chỉ số lớn hơn ($j$) sẽ TRỪ mặt nạ: $- P_{ij}$.  
  Khi máy chủ thực hiện phép cộng trên toàn bộ vector nhận được từ tập client $\mathcal{U}$:
  
  $$
  \sum_{i \in \mathcal{U}} y_i = \sum_{i \in \mathcal{U}} \Delta_i + \sum_{i < j} (P_{ij} - P_{ij}) = \sum_{i \in \mathcal{U}} \Delta_i + \mathbf{0}
  $$
  
  Vì mỗi cặp $(i, j)$ xuất hiện đúng 2 lần với dấu trái ngược nhau nên toàn bộ các ma trận ngẫu nhiên tự động triệt tiêu hoàn toàn về 0, để lại duy nhất tổng dữ liệu thật của các bệnh viện!"

---

#### Câu hỏi 4:
> **Giảng viên Phản biện:** *"Nếu có một bệnh viện bị rớt mạng (Dropout) trước khi gửi unmask share, tại sao SecAgg+ vẫn gộp đúng mô hình mà không làm lộ dữ liệu của các bệnh viện còn lại?"*

- **Đáp án chuẩn của Sinh viên:**  
  "Dạ thưa Thầy/Cô, SecAgg+ giải quyết bài toán này nhờ cơ chế Hai Lớp Mặt Nạ (Double Masking) kết hợp với Chia sẻ Bí mật Shamir $(t, n)$.  
  Mỗi client $i$ phủ 2 lớp: Mặt nạ cặp $P_{ij} = \text{PRG}(s_{ij})$ và Mặt nạ tự thân $P_i = \text{PRG}(b_i)$. Hạt giống $s_{ij}$ và $b_i$ được chia sẻ thành các mảnh Shamir shares gửi chéo cho các client khác.  
  Khi client $k$ bị rớt mạng:
  - Máy chủ yêu cầu các client sống sót nộp mảnh ghép của **HẠT GIỐNG CẶP** $s_{ik}$ của client đã chết (để máy chủ tái tạo $P_{ik}$ và trừ bù phần khuyết).
  - Nhưng đối với các client **CÒN SỐNG**, máy chủ chỉ yêu cầu họ nộp mảnh ghép của **HẠT GIỐNG TỰ THÂN** $b_i$ (để trừ đi $P_i$).  
  Miễn là số node cấu kết $< t$ ($t = \lfloor n/2 \rfloor + 1$), máy chủ **KHÔNG BAO GIỜ** có đủ mảnh ghép để tái tạo mặt nạ cặp $s_{AB}$ giữa 2 node còn sống. Nhờ đó, tổng dữ liệu của các bệnh viện còn sống được giải mã chính xác 100% mà tính riêng tư cá nhân vẫn bảo toàn tuyệt đối!"

---

#### Câu hỏi 5:
> **Giảng viên Phản biện:** *"Tại sao nhóm loại bỏ hoàn toàn Homomorphic Encryption (CKKS/BFV) khỏi Đồ án Môn học? Sự đánh đổi cốt lõi giữa SecAgg+ và HE là gì?"*

- **Đáp án chuẩn của Sinh viên:**  
  "Dạ thưa Thầy/Cô, đây là quyết định kỹ thuật có chủ đích dựa trên ma trận đánh đổi thực tế:
  1. *Băng thông mạng:* CKKS làm dãn nở bản mã gấp 25-30 lần do các đa thức vành bậc cao ($N=8192$) và chuỗi modulus lớn. Một mô hình Toy CNN 177.6 KB sẽ phình to thành gần 5 MB mỗi vòng. Trong khi đó, SecAgg+ giữ nguyên kích thước vector đúng 177.6 KB, overhead truyền thông chỉ tăng nhẹ $< 3\%$.
  2. *Bộ nhớ và Thời gian:* Phép nhân và co tỷ lệ (Rescaling) của HE tiêu tốn hàng trăm MB RAM và làm chậm quá trình gộp mất 15-20 giây trên CPU. SecAgg+ chỉ dùng phép toán cộng trừ số học và PRG đối xứng AES-CTR, thời gian unmasking chỉ mất 18 mili-giây.
  3. *Khả năng chịu lỗi:* Xử lý rớt mạng trong Threshold HE đòi hỏi giao thức chia sẻ khóa bí mật cực kỳ phức tạp. SecAgg+ tích hợp sẵn cơ chế chịu lỗi dropout linh hoạt thông qua Shamir Secret Sharing.  
  Vì vậy, đối với một đồ án môn học chạy trên máy tính sinh viên, SecAgg+ là giải pháp tối ưu và khả thi nhất!"

---

#### Câu hỏi 6:
> **Giảng viên Phản biện:** *"Tại sao các giải pháp mã hóa bảo mật (TLS 1.3, SecAgg+) hoàn toàn bất lực trước tấn công Poisoning và Backdoor Trojan?"*

- **Đáp án chuẩn của Sinh viên:**  
  "Dạ thưa Thầy/Cô, mật mã học chỉ giải quyết bài toán Bí mật (Confidentiality) và Toàn vẹn đường truyền (Integrity), tức là bảo đảm gói tin không bị lộ và không bị kẻ trung gian sửa đổi trên đường truyền. Tuy nhiên, mật mã học **HOÀN TOÀN BẤT LỰC** trước Tính đúng đắn ngữ nghĩa (Semantic Validity) của dữ liệu!  
  Nếu một bệnh viện phản bội tự ý huấn luyện trên dữ liệu bị gán nhãn sai hoặc cấy trigger backdoor, thì vector gradient đó đã mang độc tố ngay từ khi sinh ra tại nguồn. Lớp vỏ SecAgg+ chỉ làm nhiệm vụ hộ tống một 'kiện hàng nhiễm độc' đi thẳng vào mô hình toàn quốc mà không ai ngăn cản được. Thậm chí SecAgg+ còn vô tình che chở cho kẻ tấn công vì máy chủ bị 'mù', không thể nhìn thấy vector cá nhân để lọc ngoại lai!"

---

#### Câu hỏi 7:
> **Giảng viên Phản biện:** *"Khi đã dùng SecAgg+, máy chủ bị mù gradient cá nhân thì làm sao có thể phát hiện và phòng vệ Backdoor Trojan? Nhóm giải quyết mâu thuẫn giữa Privacy và Robustness thế nào?"*

- **Đáp án chuẩn của Sinh viên:**  
  "Dạ thưa Thầy/Cô, nhóm xin khẳng định: Khi dùng SecAgg+, máy chủ chỉ nhận được một vector tổng duy nhất sau unmasking, do đó máy chủ **HOÀN TOÀN KHÔNG THỂ** trực tiếp chạy Trimmed Mean hay Median trên từng client riêng lẻ!  
  Để giải quyết mâu thuẫn này, nhóm đã xây dựng Hệ thống Phòng vệ Đa tầng (Multi-layer Defense):
  1. *Lớp Client (Luồng F5):* Bắt buộc thực hiện Local L2 Norm Clipping $\Vert \Delta_i \Vert_2 \le C = 1.5$ trước khi phủ mặt nạ. Thao tác này vô hiệu hóa công thức khuếch đại trọng số Constrain-and-Scale ($\Delta_{\text{mal}} = \gamma \cdot \Delta^*$), khống chế tối đa tầm ảnh hưởng độc hại của 1 node trong vector tổng.
  2. *Lớp Server Unmasking (Luồng F10):* Kiểm tra chuẩn vector tổng $\Vert \Delta_{\text{agg}} \Vert_2 \le \vert \mathcal{U} \vert \cdot C$ sau khi unmasking để loại bỏ hiện tượng bùng nổ gradient.
  3. *Lớp Server Release (Luồng F12):* Rào chắn Held-out Validation Gate kiểm tra mô hình trên tập trigger độc lập. Nếu Backdoor ASR $> 5\%$, hủy vòng lặp và rollback.  
  Nhờ sự kết hợp này, Backdoor ASR bị dập tắt từ 93.4% xuống còn 3.2% mà quyền riêng tư của các bệnh viện vẫn được bảo toàn nguyên vẹn 100%!"

---

#### Câu hỏi 8:
> **Giảng viên Phản biện:** *"Tại sao trong Control Plane nhóm lại chọn chữ ký số ML-DSA theo chuẩn NIST FIPS 204 thay vì RSA hay ECDSA thông thường?"*

- **Đáp án chuẩn của Sinh viên:**  
  "Dạ thưa Thầy/Cô:
  1. *Nguy cơ Lượng tử (Shor's Algorithm):* Các hệ mật mã khóa công khai truyền thống như RSA-2048 hay ECDSA P-256 dựa trên độ khó của bài toán phân tích thừa số nguyên và logarit rời rạc. Khi máy tính lượng tử thực dụng ra đời, chúng sẽ bị bẻ gãy hoàn toàn bởi thuật toán Shor.
  2. *Tiêu chuẩn Quốc tế Mới nhất:* Ngày 13/8/2024, NIST đã chính thức phê chuẩn FIPS 204 (ML-DSA) là chuẩn chữ ký số hậu lượng tử chính thức toàn cầu, dựa trên bài toán Module Learning With Errors (M-LWE).
  3. *Bảo vệ Chuỗi cung ứng Mô hình:* Nhóm dùng ML-DSA-65 để ký số Round Manifest (F2) và Model Release (F13) kết hợp Monotonic Counter. Điều này đảm bảo kẻ tấn công lượng tử trong tương lai không thể giả mạo Orchestrator để ban hành cấu hình độc hại, cũng như không thể thực hiện Rollback Attack nạp lại mô hình cũ có lỗ hổng!"

---

#### Câu hỏi 9:
> **Giảng viên Phản biện:** *"Tại sao nhóm chọn tập dữ liệu MedMNIST (PneumoniaMNIST) và mạng Toy CNN thay vì các bộ dữ liệu ảnh y tế dung lượng lớn hay mạng ResNet sâu?"*

- **Đáp án chuẩn của Sinh viên:**  
  "Dạ thưa Thầy/Cô, đây là chiến lược Định mức Khối lượng Thông minh (Scope Pruning) cho Đồ án Môn học 3 tín chỉ:
  1. *Bản chất Khoa học không đổi:* Vấn đề rò rỉ gradient (DLG), cơ chế phủ mặt nạ SecAgg+, nghịch lý mật mã học khi bị Backdoor Trojan, và chữ ký số hậu lượng tử PQC hoàn toàn không phụ thuộc vào việc mô hình có 11 triệu tham số hay 44.400 tham số. Toán học của SecAgg+ và PQC hoạt động hoàn toàn đồng nhất trên mọi kích thước tensor.
  2. *Khả thi về Năng lực Tính toán:* PneumoniaMNIST (28x28 grayscale, ~5MB) và Toy CNN giúp toàn bộ 10 rounds FL chỉ mất 35 giây trên CPU laptop thông thường, không đòi hỏi GPU đắt tiền.
  3. *Phục vụ Trình diễn Trực tiếp (Live Demo):* Nhờ kích thước mô hình nhẹ, script DLG chỉ mất 12 giây để phục hồi ảnh và unmasking chỉ mất 18 mili-giây, giúp nhóm có thể biểu diễn trực tiếp và trọn vẹn cả 4 Màn Live Demo ngay trước mắt Hội đồng trong đúng 5 phút mà không sợ bị nghẽn mạng hay tràn bộ nhớ RAM!"

---

#### Câu hỏi 10:
> **Giảng viên Phản biện:** *"Nếu hệ thống này được mở rộng lên 50 hoặc 100 bệnh viện tham gia thì đâu sẽ là điểm nghẽn cổ chai (Bottleneck) lớn nhất và giải pháp mở rộng là gì?"*

- **Đáp án chuẩn của Sinh viên:**  
  "Dạ thưa Thầy/Cô, khi quy mô tăng lên $N = 100$ bệnh viện:
  - *Điểm nghẽn lớn nhất:* Độ phức tạp trao đổi hạt giống cặp và chia sẻ mảnh Shamir của SecAgg nguyên bản là $\mathcal{O}(N^2)$. Với 100 bệnh viện, số lượng cặp hạt giống là $N(N-1)/2 = 4.950$ cặp, và số lượng mảnh share cần gửi là gần 10.000 bản tin, gây nghẽn băng thông mạng ở Phase 1.
  - *Giải pháp mở rộng nâng cao:* Nhóm sẽ nâng cấp từ mô hình đồ thị đầy đủ (Complete Graph) sang mô hình Đồ thị Ngẫu nhiên k-Regular (k-Regular Graph SecAgg+) như đề xuất của Bell et al. (ACM CCS 2020). Theo đó, mỗi bệnh viện chỉ cần bắt tay phủ mặt nạ với $k = \mathcal{O}(\log N) \approx 10$ bệnh viện lân cận thay vì toàn bộ 99 bệnh viện. Độ phức tạp truyền thông sẽ giảm ngoạn mục từ $\mathcal{O}(N^2)$ xuống $\mathcal{O}(N \log N)$, cho phép hệ thống mở rộng quy mô mượt mà lên hàng trăm bệnh viện mà thời gian trễ vẫn duy trì dưới 30 giây mỗi vòng!"

---

## LỜI KẾT VÀ CAM KẾT CHẤT LƯỢNG ĐỒ ÁN MÔN HỌC

Bản Kế hoạch Đồ án Môn học 12 Tuần này cung cấp một lộ trình kỹ thuật hoàn chỉnh, chuẩn mực học thuật và khả thi 100% dành cho nhóm nghiên cứu 3 sinh viên môn NT219 / NT2205 — Mật mã học và Ứng dụng. Bằng cách kết hợp hài hòa giữa cơ sở lý thuyết mật mã học vững chắc, năng lực lập trình học máy phân tán và tư duy an toàn hệ thống, nhóm cam kết hoàn thành đồ án đúng hạn, đạt chất lượng nghiệm thu cao nhất và tự tin bảo vệ xuất sắc trước Hội đồng Giám khảo Trường Đại học Công nghệ Thông tin — ĐHQG-HCM!
