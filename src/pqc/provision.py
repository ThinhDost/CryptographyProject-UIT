"""F0: sinh một cặp khóa ML-DSA-65 dùng chung qua nhiều vòng của cùng máy chủ."""

import argparse
import os
from pathlib import Path

from src.pqc.mldsa_signer import MLDSASigner


def create_identity(directory: Path) -> None:
    # Thư mục mới giúp tránh ghi đè khóa tin cậy đã cấp cho bệnh viện.
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    signer = MLDSASigner()
    public, generated, _ = signer.generate_keypair()
    secret = bytearray(generated)
    del generated
    try:
        fd = os.open(directory / "signing.key", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as key_file:
            key_file.write(secret)
        (directory / "trusted.pub").write_bytes(public)
    finally:
        signer.zeroize(secret)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    create_identity(parser.parse_args().directory)
