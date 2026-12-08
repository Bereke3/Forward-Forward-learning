"""Download Fashion-MNIST from its official GitHub repo with curl and verify MD5.

Use this when torchvision's HTTP mirror is unreachable:
    python scripts/download_fashion_mnist.py
"""

import argparse
import gzip
import hashlib
import shutil
import subprocess
from pathlib import Path


BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify official Fashion-MNIST")
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()
    raw_dir = args.root / "FashionMNIST" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for filename, expected_md5 in FILES.items():
        archive = raw_dir / filename
        if not archive.exists() or md5sum(archive) != expected_md5:
            subprocess.run(
                ["curl", "-fL", "--retry", "3", "-o", str(archive), BASE_URL + filename],
                check=True,
            )
        if md5sum(archive) != expected_md5:
            raise RuntimeError(f"Checksum mismatch: {archive}")
        extracted = raw_dir / filename.removesuffix(".gz")
        if not extracted.exists():
            with gzip.open(archive, "rb") as source, extracted.open("wb") as target:
                shutil.copyfileobj(source, target)
        print(f"Verified: {filename}")


if __name__ == "__main__":
    main()
