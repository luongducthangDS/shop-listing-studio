"""Dựng data/synth_manifest.json từ ảnh ABO đã tải (fetch_abo.py). Chạy lại cho cùng kết quả."""
import json, os, sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio.synth import build_manifest  # noqa: E402

cache = Path(os.environ.get("STUDIO_CACHE", Path.home() / ".cache/shop-listing-studio")) / "abo" / "original"
imgs = {p.stem: Image.open(p).convert("RGB") for p in sorted(cache.glob("*.jpg"))}
rows = build_manifest(imgs)
out = Path(__file__).resolve().parents[1] / "data" / "synth_manifest.json"
out.write_text(json.dumps(rows, separators=(",", ":")))
from collections import Counter
print(len(imgs), "ảnh nguồn,", len(rows), "mẫu")
print(Counter((r["split"], r["label"]) for r in rows))

