"""G1: IoU/boundary F của u2netp và GrabCut trên finegrain-product-masks-lite (120 ảnh), thời gian CPU, RAM đỉnh.
Chạy: python scripts/eval_segment.py u2netp|grabcut  (mỗi phương pháp một process để RAM đo riêng) -> data/seg_eval_<m>.json"""
import io, json, os, sys, time
from pathlib import Path

import numpy as np
import psutil
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio.segment import U2NetP, boundary_f, grabcut, iou

EVAL_LONG = 512  # ảnh và mask thu về cạnh dài 512 trước khi đo (mask gốc 1–4 nghìn px)


def fit(im, long, resample):
    s = long / max(im.size)
    return im if s >= 1 else im.resize((round(im.width * s), round(im.height * s)), resample)


def ci(v, seed=0, n=1000):
    rng = np.random.default_rng(seed)
    v = np.asarray(v)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [float(x) for x in np.percentile(m, [2.5, 97.5])]


def main(method):
    cache = Path(os.environ.get("STUDIO_CACHE", Path.home() / ".cache/shop-listing-studio")) / "g1"
    model = U2NetP(cache / "u2netp.onnx") if method == "u2netp" else None
    proc = psutil.Process()
    rss_load = proc.memory_info().rss / 2**20  # sau khi nạp model, trước khi giải mã ảnh
    ious, fs, ts = [], [], []
    for batch in pq.ParquetFile(cache / "masks.parquet").iter_batches(batch_size=4):
        for r in batch.to_pylist():
            img = fit(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"), EVAL_LONG, Image.BILINEAR)
            gt = np.asarray(fit(Image.open(io.BytesIO(r["mask"]["bytes"])), EVAL_LONG, Image.NEAREST)) > 127
            t = time.perf_counter()
            pred = (model.mask(img) > 0.5) if model else grabcut(img)
            ts.append(time.perf_counter() - t)
            ious.append(iou(pred, gt)); fs.append(boundary_f(pred, gt))
    out = {"method": method, "n": len(ious), "eval_long_side": EVAL_LONG,
           "iou_mean": float(np.mean(ious)), "iou_ci95": ci(ious), "iou_median": float(np.median(ious)),
           "boundary_f_mean": float(np.mean(fs)), "boundary_f_ci95": ci(fs),
           "sec_per_image_mean": float(np.mean(ts)), "sec_per_image_p95": float(np.percentile(ts, 95)),
           "rss_after_load_mb": rss_load, "peak_rss_mb": proc.memory_info().peak_wset / 2**20, "cpu_count": os.cpu_count()}
    Path(__file__).resolve().parents[1].joinpath("data", f"seg_eval_{method}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
