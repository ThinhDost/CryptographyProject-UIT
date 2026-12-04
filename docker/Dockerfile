FROM python:3.10-slim AS verifier
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
# Ba client chỉ kiểm chữ ký và lưu checkpoint. Khóa riêng không vào image.
RUN pip install --no-cache-dir dilithium-py==1.5.1 filelock
COPY src /app/src
CMD ["python", "-m", "src.infra.release_client", "--help"]

FROM verifier AS training
# Đích riêng cho nhóm tích hợp Flower; chọn gói PyTorch dành cho CPU.
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt
