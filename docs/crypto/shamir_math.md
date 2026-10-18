# ShamirMath – Chia sẻ bí mật Shamir trên trường nguyên tố Z_p

Cài đặt thuần Python (không cần thư viện ngoài) của sơ đồ **chia sẻ bí mật Shamir (t, n)**
trên trường hữu hạn **Z_p** với **p = 2³¹ − 1 = 2147483647** (số nguyên tố Mersenne M31).

Cấu hình mặc định: **t = 2, n = 3** – bí mật được chia thành 3 mảnh, chỉ cần **bất kỳ 2 mảnh**
là khôi phục được; **1 mảnh** thì không thu được thông tin gì về bí mật.

## 1. Cấu trúc thư mục

```
shamir_math.py        # Lớp ShamirMath + demo (chạy trực tiếp được)
test_shamir_math.py   # Bộ unit test (22 test)
README.md             # Tài liệu này
```

Yêu cầu: Python 3.8+ (đã thử với Python 3.14). Lưu file ở encoding **UTF-8**.

## 2. Nguyên lý hoạt động

### 2.1. Trường Z_p

Mọi phép toán (cộng, trừ, nhân) được thực hiện **modulo p**. Vì p là số nguyên tố nên mọi phần tử
khác 0 đều có nghịch đảo, tức là phép **chia** được định nghĩa. Đây là điều kiện bắt buộc để
nội suy Lagrange hoạt động.

Chọn p = 2³¹ − 1 vì: là số nguyên tố, vừa đủ lớn cho bí mật 31 bit, và dạng Mersenne
nên phép lấy modulo hiệu quả.

### 2.2. Nghịch đảo modulo bằng thuật toán Euclid mở rộng

Thuật toán Euclid mở rộng tìm (g, x, y) sao cho:

```
a·x + b·y = g = gcd(a, b)
```

Với b = p nguyên tố và a ≠ 0 (mod p) thì g = 1, nên `a·x + p·y = 1`, suy ra
`a·x ≡ 1 (mod p)`, tức **a⁻¹ ≡ x (mod p)**.

Cài đặt trong `ShamirMath.extended_gcd` bằng vòng lặp (không đệ quy):

```
old_r, r = a, b ;  old_x, x = 1, 0 ;  old_y, y = 0, 1
while r != 0:
    q = old_r // r
    (old_r, r) = (r, old_r − q·r)
    (old_x, x) = (x, old_x − q·x)
    (old_y, y) = (y, old_y − q·y)
return old_r, old_x, old_y        # g, x, y
```

`mod_inverse(a)` gọi hàm này và trả về `x mod p`. Nếu a ≡ 0 sẽ báo `ZeroDivisionError`.

### 2.3. Sinh đa thức ngẫu nhiên và tạo shares

Để chia bí mật **S** (0 ≤ S < p) với ngưỡng **t**, chọn đa thức bậc **t − 1**:

```
f(x) = S + a₁·x + a₂·x² + … + a_{t−1}·x^{t−1}   (mod p)
```

- Hệ số tự do chính là bí mật: **f(0) = S**.
- Các hệ số a₁ … a_{t−1} được chọn **ngẫu nhiên** trong [1, p − 1] bằng module `secrets`
  (nguồn ngẫu nhiên an toàn mật mã, khác với `random`).
- Với t = 2: `f(x) = S + a₁·x` – là một **đường thẳng** đi qua điểm (0, S).

**n shares** là n điểm trên đa thức:

```
share_i = (i, f(i)),   i = 1, 2, …, n
```

(Không dùng x = 0 làm share vì f(0) chính là bí mật.) Giá trị f(i) được tính bằng
sơ đồ **Horner** để giảm số phép nhân.

Ví dụ t = 2, n = 3, S = 10, a₁ = 5: f(x) = 10 + 5x → shares (1, 15), (2, 20), (3, 25).

### 2.4. Khôi phục bí mật bằng nội suy Lagrange

Một đa thức bậc t − 1 được xác định duy nhất bởi **t điểm**. Với t điểm (xᵢ, yᵢ) bất kỳ:

```
f(x) = Σᵢ yᵢ · Lᵢ(x),     Lᵢ(x) = Π_{j≠i} (x − xⱼ) / (xᵢ − xⱼ)
```

Ta chỉ cần f(0), nên:

```
S = f(0) = Σᵢ yᵢ · Π_{j≠i} ( −xⱼ / (xᵢ − xⱼ) )   (mod p)
```

Phép chia được thay bằng nhân với nghịch đảo modulo (Euclid mở rộng ở mục 2.2).

Ví dụ t = 2 với hai share (1, 15) và (2, 20):

```
L₁(0) = (0 − 2)/(1 − 2) = 2        L₂(0) = (0 − 1)/(2 − 1) = −1
S = 15·2 + 20·(−1) = 10   ✔
```

### 2.5. Tính bảo mật

- **Đủ ngưỡng (≥ t shares):** khôi phục chính xác S.
- **Thiếu ngưỡng (< t shares):** với t = 2 và chỉ 1 share (x, y), mọi giá trị S ∈ Z_p đều khả dĩ
  như nhau, vì với mỗi S đều có đúng một a₁ = (y − S)/x cho ra share đó. Do đó mảnh đơn lẻ
  **không tiết lộ thông tin** (bảo mật theo lý thuyết thông tin).
- **Giới hạn:** sơ đồ này không phát hiện share bị sửa/giả. Share sai sẽ cho ra bí mật sai
  mà không báo lỗi (nếu cần, hãy dùng thêm xác thực/commitment như Feldman VSS).

## 3. Cách sử dụng

```python
from shamir_math import ShamirMath

sm = ShamirMath(t=2, n=3)                 # ngưỡng 2, tổng 3 mảnh
shares, coeffs = sm.make_shares(123456789)
print(shares)                             # [(1, ...), (2, ...), (3, ...)]

secret = sm.reconstruct([shares[0], shares[2]])   # dùng bất kỳ 2 mảnh
print(secret)                             # 123456789
```

### API chính

| Hàm | Mô tả |
|---|---|
| `ShamirMath(t=2, n=3, p=2**31-1)` | Khởi tạo; yêu cầu 2 ≤ t ≤ n < p |
| `extended_gcd(a, b)` | Trả về `(g, x, y)` với `a·x + b·y = g` |
| `mod_inverse(a)` | Nghịch đảo của a modulo p |
| `generate_polynomial(secret)` | Trả về hệ số `[S, a₁, …, a_{t−1}]` |
| `evaluate(coeffs, x)` | Tính f(x) mod p (Horner) |
| `make_shares(secret)` | Trả về `(shares, coeffs)` |
| `reconstruct(shares)` | Nội suy Lagrange tại 0, trả về S |

Các lỗi có thể gặp: `ValueError` (bí mật ngoài [0, p−1], thiếu share, trùng hoành độ x,
tham số t/n sai) và `ZeroDivisionError` (nghịch đảo của 0).

## 4. Chạy và kiểm thử

Chạy lệnh trong thư mục chứa hai file `.py`.

**Chạy demo** (in nghịch đảo, đa thức, shares, kết quả khôi phục, kiểm thử ngẫu nhiên):

```bash
python shamir_math.py
```

**Chạy toàn bộ unit test:**

```bash
python -m unittest test_shamir_math -v
```

**Chạy một nhóm test hoặc một test riêng:**

```bash
python -m unittest test_shamir_math.TestShamirMath -v
python -m unittest test_shamir_math.TestShamirMathExtra -v
python -m unittest test_shamir_math.TestShamirMath.test_mod_inverse -v
```

**Tự động tìm và chạy mọi file `test_*.py` trong thư mục:**

```bash
python -m unittest discover -v
```

**Dùng pytest** (nếu đã cài `pip install pytest`):

```bash
python -m pytest -v
```

Kết quả mong đợi: `Ran 22 tests ... OK`.

### Các test hiện có

| Nhóm | Nội dung kiểm tra |
|---|---|
| Số học | p = 2³¹ − 1; `extended_gcd`; `mod_inverse` (kể cả nghịch đảo của 0 báo lỗi) |
| Tạo shares | Đủ 3 shares, đa thức bậc 1, f(0) = S, mỗi share khớp f(x) |
| Khôi phục | Mọi cặp 2 share và cả 3 share đều ra đúng S; 500 bí mật ngẫu nhiên |
| Lỗi đầu vào | Thiếu share, trùng x, bí mật ngoài trường, tham số t/n không hợp lệ |
| Biên | Bí mật 0, 1, p − 1 |
| Tổng quát | t = 3, n = 5 |
| Vector cố định | f(x) = 10 + 5x và f(x) = 7 + 3x + 2x² (kết quả tính tay) |
| Bảo mật | Share bị sửa → ra bí mật sai; 1 share không loại trừ bí mật nào; mọi share nằm trong [0, p) |

## 5. Xử lý sự cố

**`SyntaxError: source code string cannot contain null bytes`**
File `.py` đang được lưu ở UTF-16 (thường do tạo/lưu bằng PowerShell `>`, `Out-File` hoặc Notepad
chọn "Unicode"). Mở file bằng VS Code → bấm encoding ở thanh trạng thái → *Save with Encoding* →
**UTF-8**. Kiểm tra nhanh trong PowerShell:

```powershell
Get-Content .\shamir_math.py -Encoding Byte -TotalCount 4
```

Nếu thấy `255 254` ở đầu thì file là UTF-16.

**`ModuleNotFoundError: No module named 'shamir_math'`**
Chạy lệnh từ đúng thư mục chứa `shamir_math.py` và `test_shamir_math.py`.

## 6. Lưu ý

Đây là bản cài đặt phục vụ học tập/đồ án. Với p = 2³¹ − 1, bí mật chỉ tối đa 31 bit. Để chia sẻ
dữ liệu lớn hơn (ví dụ khóa 128/256 bit) cần chọn p lớn hơn hoặc chia dữ liệu thành nhiều khối
rồi chia sẻ từng khối.