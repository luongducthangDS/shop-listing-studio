"""Tải 260 ảnh sản phẩm ABO (CC BY 4.0) vào $STUDIO_CACHE/abo. Chọn xác định (seed 0)."""
import csv, gzip, os, random, sys, urllib.request
from pathlib import Path

BASE = "https://amazon-berkeley-objects.s3.amazonaws.com/images/"
N = 260


def cache() -> Path:
    return Path(os.environ.get("STUDIO_CACHE", Path.home() / ".cache/shop-listing-studio")) / "abo"


def get(url, dst: Path):
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dst)


def main():
    d = cache()
    get(BASE + "metadata/images.csv.gz", d / "images.csv.gz")
    rows = list(csv.DictReader(gzip.open(d / "images.csv.gz", "rt")))
    ok = [r for r in rows if r["path"].endswith(".jpg")
          and 900 <= min(int(r["height"]), int(r["width"])) <= 1600
          and 0.8 <= int(r["width"]) / int(r["height"]) <= 1.25]
    ok.sort(key=lambda r: r["image_id"])
    pick = random.Random(0).sample(ok, N)
    for r in pick:
        get(BASE + "original/" + r["path"], d / "original" / (r["image_id"].replace("+", "_") + ".jpg"))
    (d / "picked.txt").write_text("\n".join(r["image_id"] for r in pick))
    print(len(pick), "ảnh ->", d)


if __name__ == "__main__":
    sys.exit(main())
