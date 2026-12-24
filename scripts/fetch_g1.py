"""Tải u2netp.onnx (Apache-2.0, bản rembg) và finegrain-product-masks-lite (MIT, 120 ảnh+mask) vào $STUDIO_CACHE/g1."""
import hashlib, os, sys, urllib.request
from pathlib import Path

REV = "17c618f809f87091e35533e0c4dacda065448d7d"
FILES = {
    "u2netp.onnx": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
    "masks.parquet": f"https://huggingface.co/datasets/finegrain/finegrain-product-masks-lite/resolve/{REV}/data/test-00000-of-00001.parquet",
}


def cache() -> Path:
    return Path(os.environ.get("STUDIO_CACHE", Path.home() / ".cache/shop-listing-studio")) / "g1"


def main():
    d = cache(); d.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        if not (d / name).exists():
            urllib.request.urlretrieve(url, d / name)
        print(name, (d / name).stat().st_size, hashlib.sha256((d / name).read_bytes()).hexdigest())


if __name__ == "__main__":
    sys.exit(main())
