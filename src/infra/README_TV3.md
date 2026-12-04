# Vận hành phần TV3 của đồ án NT219

Chạy từ thư mục gốc. Môi trường đã đo là Python 3.12 trên Windows, PyTorch CPU và dilithium-py. Cài phụ thuộc của dự án từ requirements.txt. Bộ ghi JSON dùng filelock để các tiến trình ghi lần lượt.

## Kiểm tra nhanh bằng dữ liệu tổng hợp

```powershell
$env:PYTHONUTF8 = '1'
$py = '.\.venv\Scripts\python.exe'
$id = Get-Date -Format yyyyMMdd-HHmmss
& $py -m pytest -q tests/test_tv3_controls.py tests/test_l2_clipping.py tests/test_pqc_mldsa.py tests/test_tv3_infra_tools.py
& $py -m src.infra.demo_tv3_all --run "checkpoint/tv3-live-$id"
& $py -m src.infra.corpus_audit --strict
& $py -m src.infra.package_submission --dry-run
$env:TV3_RUN = (Resolve-Path "checkpoint/tv3-live-$id/admit").Path
docker compose config --services
docker compose up --build -d
docker compose ps -a
docker compose logs client-bachmai client-choray client-hue
docker compose down
```

D3 ghi cả tổng tham chiếu và sai số khi đủ ba nút hoặc một nút rời trước khi gửi. Lượt chạy gate tạo hai thư mục admit/reject với D7 ở cả hai, gói phát hành và D8 chỉ ở admit. SQLite lưu checkpoint đã chấp nhận. Các lệnh demo yêu cầu thư mục lần chạy mới để giữ lại số đo cũ.

Bốn dịch vụ trong Compose kiểm tra riêng **bước phân phối F13**. Server phục vụ hai tệp đã ký trên mạng riêng. Mỗi client đọc khóa công khai đã cấp riêng, kiểm chữ ký, hash và phiên bản rồi lưu mô hình. Kết quả thành công là ba client kết thúc với mã 0 và cùng phiên bản. Dùng `docker compose down` để giữ volume. Chạy lại đúng bản cũ trên cùng volume sẽ bị từ chối. Để thử một buổi demo độc lập với khóa và volume mới, đặt `$env:COMPOSE_PROJECT_NAME = "tv3-$id"` trước lượt chạy đó.

## Đưa checkpoint thật qua cổng kiểm định

TV2 bàn giao hai tệp .npy chứa vector float32 một chiều đúng 44.400 phần tử, theo thứ tự tham số của ToyCNN. Tệp heldout.npz chứa bốn mảng clean_images, clean_labels, trigger_images, trigger_labels. Ảnh xám uint8 kích thước (N,28,28); nhãn là nhãn gốc 0/1. TV3 chuẩn hóa ảnh giống client, giữ cùng loader cho hai mô hình và loại mẫu vốn thuộc lớp đích khỏi mẫu số ASR. TV2 cần cung cấp danh sách ID và chứng minh ảnh kiểm định được giữ ngoài huấn luyện. Đối chiếu số mẫu thực ghi trong D7 với mục tiêu 500 mẫu mỗi tập của đề cương.

```powershell
# Chỉ tạo danh tính một lần cho máy chủ. Bảo vệ thư mục bằng quyền truy cập hệ điều hành.
& $py -m src.pqc.provision checkpoint/tv3-keys
# Các tệp weights và heldout dưới đây là đầu vào do nhóm cung cấp.
& $py -m src.infra.tv3_evaluation --reference reference.npy --candidate candidate.npy --heldout heldout.npz --source val-split-v1 --round 1 --version 1 --cohort 1 2 3 --registry checkpoint/registry.sqlite --key-dir checkpoint/tv3-keys --run "checkpoint/real-$id"
```

Với lượt tiếp theo, truyền checkpoint đang phát hành làm reference, tăng phiên bản một đơn vị và cấp đúng các ID góp dữ liệu. Khi F12 từ chối, chương trình lưu D7 rồi kết thúc trước khi ký hoặc thay đổi kho. Khi F12 chấp thuận, máy chủ kiểm tra bản tham chiếu lần nữa trong giao dịch SQLite. Cấp trusted.pub qua kênh tin cậy; signing.key chỉ thuộc máy chủ. Nếu đã ghi SQLite nhưng tiến trình dừng lúc xuất tệp, có thể phục hồi vào thư mục mới.

```powershell
& $py -m src.infra.export_release checkpoint/registry.sqlite checkpoint/restored-release checkpoint/tv3-keys/trusted.pub
& $py -m src.robustness.ablation_eval --reference reference.npy --candidates scenario1.npy scenario2.npy scenario3.npy scenario4.npy --heldout heldout.npz --run "checkpoint/ablation-$id"
```

Công cụ so sánh chỉ đánh giá các checkpoint nhóm cung cấp và ghi CA/ASR vào D7. Chỉ số DLG đọc từ D6 của đúng lần đo.

## Điểm nối đã bàn giao cho TV1 và TV2

| Bước | Giao diện | Nơi cần nối |
|---|---|---|
| F2/F3 | sign_manifest và verify_manifest trong src/pqc/provenance.py | Server ký RoundManifest. Client xác minh khóa tin cậy, đúng vòng, phiên bản và hash trọng số trước khi huấn luyện. |
| F5 | clip_l2(delta) | Client gọi trước khi tạo mặt nạ. |
| F10 | check_aggregate(total, contributors) | Server truyền **tổng trước khi chia trung bình** và số nút thực góp. Chỉ dùng trả về True để tiếp tục. |
| F12 | ValidationGate(reference, clean_loader, trigger_loader) | Đối tượng gọi được với candidate và trả (passed, metrics). Tạo lại cổng khi bản tham chiếu thay đổi. |
| F13 | sign_release, accept_release | TV1 cần tách ứng viên khỏi bản phát hành trước F12 và dùng kiểu ModelRelease khi ký F13. Hai loại thông điệp có chữ ký riêng. |
| D3/D7/D8 | CorpusRecorder(...).record_event | Truyền vào evidence_recorder_fn. Nội dung dùng khóa corpus của strategy hiện tại. |

Minh chứng đã lưu nằm trong evidence/d3_secagg/tv3_cpu_reference.json, evidence/d7_robustness_poisoning/tv3_gate_admit.json, tv3_gate_reject.json và evidence/d8_pqc_provenance/tv3_signed_release.json. Các lượt này dùng dữ liệu tổng hợp. Bản cũ của TV1 vẫn áp dụng cập nhật trước F12 và kiểm cận 4,5 khi chỉ còn hai nút. Bản chia hiện tại của TV2 còn gộp train, val và test. Cần xử lý hai điểm giao này trước khi báo cáo một vòng Flower đầu cuối hoặc kết quả y khoa.
