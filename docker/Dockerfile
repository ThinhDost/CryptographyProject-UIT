FROM python:3.10-slim AS verifier
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
# Ba client chỉ kiểm chữ ký, mTLS SPIFFE và lưu checkpoint. Khóa riêng không vào image.
RUN pip install --no-cache-dir dilithium-py==1.5.1 filelock cryptography
COPY src /app/src
CMD ["python", "-m", "src.infra.release_client", "--help"]

FROM verifier AS training
# Đích riêng cho nhóm tích hợp Flower; ép dùng PyTorch CPU và kiểm chứng không kéo CUDA.
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt \
    && python -c "import torch; assert torch.version.cuda is None, f'Unexpected CUDA torch: {torch.version.cuda}'"
