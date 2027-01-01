# CryptographicPRG — AES-256-CTR Based Pseudo-Random Generator

Bộ sinh số giả ngẫu nhiên dựa trên mật mã (**Cryptographic Pseudo-Random Number Generator — PRG**), sử dụng AES-256 ở chế độ CTR để tạo luồng byte xác định, sau đó chuyển đổi thành các giá trị `float32` theo phân phối Uniform hoặc Normal.

Dự án hỗ trợ seed có độ dài linh hoạt, nhiều hình dạng dữ liệu, cơ chế sinh dữ liệu có trạng thái, tái lập kết quả bằng `reset()` và tùy chọn tích hợp với PyTorch.

---

## Table of Contents

- [1. Overview](#1-overview)
- [2. Features](#2-features)
- [3. Architecture](#3-architecture)
- [4. Installation](#4-installation)
- [5. Quick Start](#5-quick-start)
- [6. Seed Processing and Key Derivation](#6-seed-processing-and-key-derivation)
- [7. AES-256-CTR Keystream Generation](#7-aes-256-ctr-keystream-generation)
- [8. Converting Bytes to Floating-Point Values](#8-converting-bytes-to-floating-point-values)
- [9. Supported Distributions](#9-supported-distributions)
- [10. Stateful Generation and Reset](#10-stateful-generation-and-reset)
- [11. PyTorch Integration](#11-pytorch-integration)
- [12. API Reference](#12-api-reference)
- [13. Testing and Validation](#13-testing-and-validation)
- [14. Security Considerations](#14-security-considerations)
- [15. Limitations](#15-limitations)

---

## 1. Overview

> **SecAgg+ không dùng đầu ra số thực mô tả dưới đây.** Mặt nạ lấy từ `generate_uint64_array()`: số nguyên phân bố đều trên `[0, 2^64)`, 8 byte keystream mỗi phần tử, cộng theo modulo 2^64.

CryptographicPRG sử dụng AES-256-CTR làm nền tảng tạo keystream. Luồng byte được chuyển đổi thành số thực để phục vụ các tác vụ tính toán số học và machine learning.

Thay vì sử dụng trực tiếp bộ sinh số ngẫu nhiên thông thường, hệ thống thực hiện các bước:

1. Chuẩn hóa seed thành dữ liệu byte.
2. Dẫn xuất khóa AES-256 và nonce bằng HKDF-SHA256, scrypt hoặc chế độ raw.
3. Sử dụng AES-256-CTR để tạo luồng byte.
4. Chuyển đổi luồng byte thành các số thực `float32`.
5. Ánh xạ dữ liệu sang phân phối Uniform hoặc Normal.
6. Trả về NumPy array hoặc PyTorch Tensor.

### Default Configuration

| Parameter | Value |
|---|---|
| Algorithm | AES-256-CTR |
| Key size | 256 bits (32 bytes) |
| Nonce / initial counter block | 128 bits (16 bytes) |
| Default KDF | HKDF-SHA256 |
| Default output size | 44,400 values |
| Default data type | `float32` |
| Default distribution | Uniform |
| Default Uniform range | `[-1.0, 1.0)` |
| Default Normal mean | `0.0` |
| Default Normal standard deviation | `1.0` |
| Output backend | NumPy |
| Optional backend | PyTorch |

> **Note:** Kích thước khối AES là 128 bit, độc lập với kích thước khóa 256 bit. Trong triển khai này, giá trị nonce 16 byte được truyền vào CTR như khối bộ đếm ban đầu.

## 2. Features

- **Flexible seeds:** Hỗ trợ `bytes`, `bytearray`, `str` và `int` không âm.
- **Configurable KDF:** Hỗ trợ HKDF-SHA256, scrypt và raw key mode.
- **Deterministic output:** Cùng seed, context, KDF và trạng thái ban đầu tạo ra cùng chuỗi dữ liệu trên cùng môi trường triển khai.
- **Stateful generation:** Nhiều lần gọi `generate()` tiếp tục đọc từ cùng một keystream.
- **Reset support:** Đưa bộ sinh về đầu luồng để tái tạo dữ liệu.
- **Domain separation:** Dùng `context` để dẫn xuất các luồng riêng biệt cho từng mục đích.
- **Flexible shapes:** Hỗ trợ vector, ma trận và tensor nhiều chiều.
- **Multiple distributions:** Hỗ trợ Uniform và Normal.
- **Memory-conscious byte reading:** Đọc keystream theo từng chunk tối đa 16 MiB.
- **PyTorch integration:** Chuyển trực tiếp kết quả NumPy thành Tensor trên CPU.

## 3. Architecture

### 3.1. Processing Pipeline

<!-- FIGURE: Thêm sơ đồ kiến trúc tổng thể tại đây nếu dự án có hình minh họa. -->

```text
                 Seed Input
             bytes / str / int
                      |
                      v
              Seed Normalization
                      |
                      v
                Key Derivation
            HKDF-SHA256 / scrypt / raw
                      |
                      v
             +-------------------+
             |   AES-256-CTR     |
             |  Keystream Engine |
             +-------------------+
                      |
                      v
                Raw Byte Stream
                      |
                      v
            Byte-to-Number Mapping
                      |
                      v
            +--------------------+
            |  Distribution      |
            |  Uniform / Normal  |
            +--------------------+
                      |
                      v
              float32 Output
                      |
             +--------+--------+
             |                 |
             v                 v
         NumPy Array      PyTorch Tensor
```

### 3.2. Main Components

| Component | Responsibility |
|---|---|
| `_seed_to_bytes()` | Chuẩn hóa seed thành bytes |
| `_derive()` | Dẫn xuất khóa AES và nonce |
| `reset()` | Khởi tạo lại trạng thái AES-CTR |
| `_read()` | Đọc số byte cần thiết từ keystream |
| `_uniform()` | Chuyển byte thành giá trị Uniform |
| `generate()` | Sinh dữ liệu theo shape và phân phối yêu cầu |

## 4. Installation

### 4.1. Requirements

- Python 3.9 trở lên được khuyến nghị.
- NumPy.
- Cryptography.
- PyTorch là tùy chọn.

### 4.2. Install Dependencies

Cài đặt các thư viện cần thiết:

```bash
pip install cryptography numpy
```

Nếu cần xuất dữ liệu dưới dạng PyTorch Tensor:

```bash
pip install torch
```

### 4.3. Import the Class

Lưu mã nguồn trong file `cryptographic_prg.py`, sau đó:

```python
import numpy as np
from cryptographic_prg import CryptographicPRG
```

## 5. Quick Start

### 5.1. Generate Uniform Values

```python
from cryptographic_prg import CryptographicPRG

prg = CryptographicPRG(seed="hello")

values = prg.generate()

print(values.shape)
print(values.dtype)
print(values.min())
print(values.max())
```

Kết quả có các đặc điểm:

```text
shape: (44400,)
dtype: float32
```

Với cấu hình mặc định, dữ liệu được ánh xạ vào khoảng Uniform `[-1.0, 1.0)` theo công thức trong phần phân phối.

### 5.2. Generate a Custom Shape

```python
prg = CryptographicPRG(seed=12345)

weights = prg.generate(shape=(200, 222))

print(weights.shape)
```

Output:

```text
(200, 222)
```

Tổng số phần tử:

```python
200 * 222 == 44400
```

### 5.3. Generate Normal Values

```python
prg = CryptographicPRG(seed="normal-example")

values = prg.generate(
    shape=100_000,
    distribution="normal",
    mean=0.0,
    std=1.0
)

print("Mean:", values.mean())
print("Std:", values.std())
```

Trung bình và độ lệch chuẩn của mẫu lớn thường gần các tham số mục tiêu, nhưng không nhất thiết bằng chính xác.

### 5.4. Use a Custom Context

```python
weights_1 = CryptographicPRG(
    seed="model-seed",
    context=b"layer1.weights"
).generate((128, 256))

weights_2 = CryptographicPRG(
    seed="model-seed",
    context=b"layer2.weights"
).generate((256, 64))
```

Context khác nhau tạo ra vật liệu khóa và nonce dẫn xuất khác nhau, giúp phân tách các luồng dữ liệu theo mục đích.

## 6. Seed Processing and Key Derivation

### 6.1. Seed Normalization

Hàm `_seed_to_bytes()` chuyển các loại seed được hỗ trợ thành bytes.

| Input type | Conversion |
|---|---|
| `bytes` | Giữ nguyên dữ liệu |
| `bytearray` | Chuyển thành `bytes` |
| `str` | Mã hóa bằng UTF-8 |
| `int` | Chuyển thành biểu diễn byte big-endian tối thiểu |

Ví dụ:

```python
_seed_to_bytes(b"abc")
_seed_to_bytes("hello")
_seed_to_bytes(12345)
```

Seed rỗng bị từ chối. Số nguyên âm và các kiểu dữ liệu không được hỗ trợ sẽ gây lỗi.

Việc chuẩn hóa cho phép hệ thống xử lý các kiểu seed khác nhau bằng cùng một cơ chế dẫn xuất khóa.

### 6.2. HKDF-SHA256

HKDF là Key Derivation Function dựa trên HMAC, sử dụng một hàm băm như SHA-256.

Trong triển khai này:

```python
HKDF(
    algorithm=hashes.SHA256(),
    length=48,
    salt=None,
    info=b"CryptographicPRG|" + context
).derive(seed)
```

Tổng đầu ra cần thiết:

\[
32 + 16 = 48\text{ bytes}
\]

Kết quả được chia thành:

- 32 byte đầu: AES-256 key.
- 16 byte cuối: nonce.

HKDF phù hợp khi seed đầu vào đã có entropy tốt, chẳng hạn dữ liệu khóa được tạo bởi một nguồn mật mã đáng tin cậy.

HKDF không phải password hashing function và không tự động chống việc đoán mật khẩu.

### 6.3. scrypt

Chế độ scrypt sử dụng:

```python
Scrypt(
    salt=b"CryptographicPRG|" + context,
    length=48,
    n=2**15,
    r=8,
    p=1
).derive(seed)
```

Scrypt được thiết kế để tăng chi phí tính toán và bộ nhớ của việc thử đoán mật khẩu.

Với cấu hình trên, vùng bộ nhớ làm việc chính có quy mô xấp xỉ 32 MiB, chưa bao gồm chi phí phụ.

Chế độ này phù hợp hơn HKDF khi seed là mật khẩu hoặc chuỗi do người dùng lựa chọn, mặc dù chất lượng của mật khẩu vẫn rất quan trọng.

### 6.4. Raw Key Mode

```python
prg = CryptographicPRG(
    seed=key_bytes,
    kdf="raw"
)
```

Chế độ này yêu cầu seed có đúng 32 byte.

Khóa AES được sử dụng trực tiếp từ seed; nonce vẫn được dẫn xuất bằng HKDF-SHA256.

Raw mode phù hợp khi đầu vào đã là khóa AES-256 có chất lượng phù hợp.

### 6.5. Domain Separation

Tham số `context` phân biệt mục đích sử dụng của cùng một seed.

Ví dụ:

```python
prg_a = CryptographicPRG(
    seed="shared-seed",
    context=b"weights"
)

prg_b = CryptographicPRG(
    seed="shared-seed",
    context=b"biases"
)
```

Đây là cơ chế domain separation. Nó giúp tạo các luồng xác định khác nhau cho từng nhóm dữ liệu.

Context nên được quy ước rõ ràng, ổn định và không bị sử dụng trùng lặp giữa các mục đích cần phân tách.

## 7. AES-256-CTR Keystream Generation

### 7.1. Initialization

Bộ mã hóa được khởi tạo bằng:

```python
Cipher(
    algorithms.AES(self._key),
    modes.CTR(self._nonce)
).encryptor()
```

AES-256 sử dụng khóa 32 byte và xử lý các khối dữ liệu 16 byte.

Ở chế độ CTR, các giá trị counter được mã hóa để tạo keystream:

\[
S_i = AES_K(C_i)
\]

Trong đó:

- \(K\): khóa AES-256.
- \(C_i\): khối counter thứ \(i\).
- \(S_i\): khối keystream 16 byte.

### 7.2. Reading the Keystream

Hàm `_read()` yêu cầu một lượng byte cụ thể:

```python
raw = self._read(1024)
```

Nó đưa các byte `0` vào encryptor. Vì XOR với `0` giữ nguyên giá trị của byte còn lại, đầu ra CTR chính là keystream.

\[
0 \oplus S_i = S_i
\]

### 7.3. Chunk-Based Processing

Kích thước chunk được đặt tại:

```python
_CHUNK = 1 << 24
```

Tương đương 16 MiB.

Việc chia chunk giới hạn kích thước dữ liệu đầu vào của mỗi lần gọi `update()`. Tuy nhiên, phiên bản hiện tại vẫn tích lũy các phần byte trước khi ghép thành một chuỗi hoàn chỉnh, nên chưa phải cơ chế streaming không tích lũy bộ nhớ.

## 8. Converting Bytes to Floating-Point Values

Hàm `_uniform()` thực hiện chuyển đổi từ keystream thành số thực.

### 8.1. Bytes to Unsigned Integers

```python
u32 = np.frombuffer(
    self._read(n * 4),
    dtype="<u4"
)
```

Mỗi số nguyên sử dụng 4 byte, theo thứ tự little-endian.

### 8.2. Extract 24 High Bits

```python
m = (u32 >> 8).astype(np.float64)
```

Phép dịch phải 8 bit giữ lại 24 bit cao của số nguyên 32 bit.

Giá trị nhận được nằm trong khoảng:

\[
0 \le m \le 2^{24}-1
\]

### 8.3. Normalize to Uniform Values

```python
u = m * 2.0**-24
```

Tương đương:

\[
U = \frac{m}{2^{24}}
\]

Do đó, trước các hiệu ứng làm tròn của kiểu số thực, giá trị thuộc khoảng:

\[
U \in [0,1)
\]

### 8.4. Avoiding Zero for Box–Muller

Khi `open_zero=True`, code cộng thêm `1` trước bước chuẩn hóa:

```python
m += 1.0
```

Điều này tạo ra giá trị Uniform trên lưới thuộc `(0, 1]`, tránh đầu vào bằng 0 trong phép tính logarithm của Box–Muller.

## 9. Supported Distributions

### 9.1. Uniform Distribution

Công thức ánh xạ:

\[
X = a + (b-a)U
\]

Trong đó:

- \(U\): giá trị Uniform được tạo từ keystream.
- \(a\): `low`.
- \(b\): `high`.

Ví dụ:

```python
values = prg.generate(
    shape=1000,
    distribution="uniform",
    low=-1.0,
    high=1.0
)
```

Đầu ra được thiết kế để nằm trên lưới giá trị tương ứng với khoảng mục tiêu `[-1.0, 1.0)`.

### 9.2. Normal Distribution

Code sử dụng thuật toán Box–Muller để chuyển các cặp Uniform thành các cặp Normal.

Với \(U_1,U_2\) độc lập trên `(0, 1)`:

\[
R = \sqrt{-2\ln(U_1)}
\]

\[
Z_1 = R\cos(2\pi U_2)
\]

\[
Z_2 = R\sin(2\pi U_2)
\]

Hai biến thu được có phân phối chuẩn tắc theo lý thuyết:

\[
Z_1,Z_2 \sim \mathcal{N}(0,1)
\]

Để điều chỉnh trung bình và độ lệch chuẩn:

\[
X = \mu + \sigma Z
\]

Do đó:

\[
X \sim \mathcal{N}(\mu,\sigma^2)
\]

Ví dụ:

```python
values = prg.generate(
    shape=100_000,
    distribution="normal",
    mean=0.0,
    std=0.02
)
```

Với `mean=0.0` và `std=0.02`, phân phối mục tiêu có trung bình 0 và độ lệch chuẩn 0.02.

## 10. Stateful Generation and Reset

### 10.1. Stateful Generation

Đối tượng giữ trạng thái của encryptor giữa các lần gọi.

```python
prg = CryptographicPRG("hello")

x = prg.generate(100)
y = prg.generate(100)
```

`x` lấy dữ liệu ở đầu luồng, còn `y` lấy đoạn tiếp theo.

Do đó, trong cùng một đối tượng, hai lần gọi liên tiếp không bắt đầu từ cùng vị trí.

### 10.2. Resetting the Stream

```python
prg.reset()

z = prg.generate(100)
```

Sau khi reset, luồng được khởi tạo lại từ đầu.

```python
import numpy as np

prg = CryptographicPRG("hello")

x = prg.generate(100)
prg.reset()
y = prg.generate(100)

assert np.array_equal(x, y)
```

Reset hữu ích khi cần tái tạo dữ liệu, kiểm thử hoặc chạy lại một thí nghiệm.

### 10.3. Consumption of Keystream Bytes

| Operation | Bytes consumed |
|---|---:|
| `generate(10)` — Uniform | 40 |
| `generate(100)` — Uniform | 400 |
| `generate(10)` — Normal | 40 |
| `generate(11)` — Normal | 48 |

Với Normal, số lượng giá trị Uniform phải đủ để tạo các cặp Box–Muller. Nếu số phần tử đầu ra là số lẻ, một giá trị Normal bổ sung sẽ được tạo rồi bỏ đi, nhưng các byte tương ứng vẫn được tiêu thụ.

## 11. PyTorch Integration

PyTorch là tùy chọn.

```python
prg = CryptographicPRG("model-seed")

tensor = prg.generate(
    shape=(200, 222),
    distribution="normal",
    mean=0.0,
    std=0.02,
    as_torch=True
)
```

Kết quả là PyTorch Tensor có:

```python
tensor.shape
tensor.dtype
tensor.device
```

Các thuộc tính tương ứng là:

- Shape: `(200, 222)`.
- Dtype: `torch.float32`.
- Device: CPU.

`torch.from_numpy()` tạo Tensor chia sẻ bộ nhớ với mảng NumPy nguồn. Việc bật `as_torch=True` không tự động chuyển dữ liệu sang GPU.

## 12. API Reference

### Constructor

```python
CryptographicPRG(
    seed,
    context=b"",
    kdf="hkdf"
)
```

| Parameter | Description |
|---|---|
| `seed` | `bytes`, `bytearray`, `str` hoặc `int` không âm |
| `context` | Nhãn phân tách miền, dạng bytes |
| `kdf` | `"hkdf"`, `"scrypt"` hoặc `"raw"` |

### `generate()`

```python
generate(
    shape=44400,
    distribution="uniform",
    low=-1.0,
    high=1.0,
    mean=0.0,
    std=1.0,
    as_torch=False
)
```

| Parameter | Description |
|---|---|
| `shape` | Số phần tử hoặc tuple kích thước |
| `distribution` | `"uniform"` hoặc `"normal"` |
| `low`, `high` | Giới hạn của Uniform |
| `mean`, `std` | Tham số của Normal |
| `as_torch` | Trả về PyTorch Tensor nếu được bật |

Giá trị trả về là NumPy array hoặc PyTorch Tensor, có dtype `float32`.

### `reset()`

```python
prg.reset()
```

Khởi tạo lại encryptor và đưa luồng về đầu.

## 13. Testing and Validation

Chạy file Python trực tiếp để thực hiện các kiểm tra minh họa được cung cấp trong khối `__main__`.

### 13.1. Reproducibility Test

```python
a = CryptographicPRG("hello").generate()
b = CryptographicPRG("hello").generate()

assert np.array_equal(a, b)
```

Xác minh cùng seed và cấu hình tạo cùng kết quả.

### 13.2. Context Separation Test

```python
a = CryptographicPRG(
    "hello",
    context=b"layer1"
).generate()

b = CryptographicPRG(
    "hello",
    context=b"layer2"
).generate()

assert not np.array_equal(a, b)
```

Kiểm tra hai context khác nhau tạo các luồng đầu ra khác nhau trong trường hợp thử nghiệm này.

### 13.3. Stateful and Reset Test

```python
prg = CryptographicPRG("hello")

x = prg.generate(100)
y = prg.generate(100)

assert not np.array_equal(x, y)

prg.reset()
z = prg.generate(100)

assert np.array_equal(x, z)
```

### 13.4. Shape and Data Type Test

```python
prg = CryptographicPRG("hello")

x = prg.generate((200, 222))

assert x.shape == (200, 222)
assert x.dtype == np.float32
```

### 13.5. Statistical Sanity Check

```python
values = CryptographicPRG("hello").generate(
    5_000_000,
    distribution="normal"
)

print("Mean:", values.mean())
print("Std:", values.std())
```

Các thống kê mẫu có thể giúp phát hiện lỗi triển khai hoặc sai lệch rõ rệt trong phân phối. Tuy nhiên, những phép kiểm tra này không chứng minh tính bảo mật mật mã.

## 14. Security Considerations

### 14.1. Deterministic Output

Cùng seed, context và KDF sẽ tạo ra cùng khóa và nonce. Điều này phục vụ tính tái lập nhưng cũng có nghĩa là người biết cấu hình có thể tái tạo luồng dữ liệu.

Không sử dụng seed bí mật hoặc seed có entropy cao một cách thiếu thận trọng nếu đầu ra cần giữ bí mật.

### 14.2. Nonce Reuse

AES-CTR yêu cầu tránh tái sử dụng cùng khóa và nonce cho các luồng mã hóa độc lập.

Trong triển khai này, nonce được dẫn xuất xác định từ seed và context. `reset()` chủ động tái sử dụng cùng cặp khóa/nonce để tạo lại luồng.

Hành vi đó phù hợp với mục đích tái lập dữ liệu, nhưng không nên sử dụng trực tiếp cơ chế này như một hệ thống mã hóa thông điệp độc lập mà không thiết kế lại việc quản lý nonce.

### 14.3. Seed Entropy

KDF không thể tạo ra entropy mà seed không có.

- HKDF thích hợp khi seed đã có entropy tốt.
- scrypt làm tăng chi phí của việc thử đoán seed dạng mật khẩu.
- Raw mode yêu cầu đầu vào 32 byte nhưng không tự xác minh rằng khóa có nguồn gốc ngẫu nhiên an toàn.

### 14.4. Cryptographic Security vs. Statistical Testing

AES-256-CTR là nền tảng mật mã của keystream, nhưng tính an toàn của toàn hệ thống phụ thuộc vào cách quản lý seed, khóa và nonce.

Các kiểm tra như `mean`, `std`, so sánh đầu ra hoặc reset không thay thế được đánh giá bảo mật và các kiểm thử thống kê chuyên dụng.

### 14.5. Not an Authenticated Encryption Scheme

AES-CTR chỉ tạo keystream và không cung cấp cơ chế xác thực tính toàn vẹn cho dữ liệu mã hóa.

Nếu cần mã hóa dữ liệu ứng dụng, nên sử dụng một chế độ authenticated encryption phù hợp, chẳng hạn AES-GCM, cùng quy trình quản lý khóa và nonce an toàn.

## 15. Limitations

- Không tự động tạo seed mới hoặc seed mật mã an toàn.
- Không tự động áp dụng Xavier, He/Kaiming hoặc các chiến lược khởi tạo trọng số chuyên biệt.
- Kết quả `float32` chịu ảnh hưởng của độ chính xác hữu hạn và phép làm tròn.
- `_read()` chia dữ liệu theo chunk nhưng vẫn tích lũy byte trong bộ nhớ.
- Scrypt có thể tiêu thụ đáng kể bộ nhớ và thời gian.
- Việc tái tạo chính xác kết quả Normal qua các môi trường phần mềm khác nhau không được đảm bảo tuyệt đối do khác biệt trong phép tính dấu phẩy động.
- Lớp hiện tại không được thiết kế để nhiều luồng đồng thời gọi `generate()` trên cùng một instance mà không có cơ chế đồng bộ.
- Đây là bộ sinh dữ liệu xác định phục vụ tính toán và thí nghiệm; không nên mặc định xem nó là một hệ thống quản lý khóa hoặc mã hóa ứng dụng hoàn chỉnh.

---

**Summary:** CryptographicPRG kết hợp dẫn xuất khóa, AES-256-CTR và phép biến đổi số học để tạo dữ liệu `float32` có thể tái lập. Thiết kế hỗ trợ seed linh hoạt, phân tách luồng bằng context, hai phân phối cơ bản và tích hợp NumPy/PyTorch, đồng thời cần được sử dụng đúng phạm vi về bảo mật mật mã.
