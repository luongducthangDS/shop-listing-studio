"""Q2: chọn ngưỡng trên dev, đo P/R (+CI) trên test -> data/quality_eval.json. Cần ảnh ABO đã tải (fetch_abo.py)."""
import json, os, sys
from pathlib import Path

from PIL import Image

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from studio.quality import DETECTORS, bootstrap_ci, features, flag, pick_threshold, prf  # noqa: E402
from studio.synth import render  # noqa: E402

cache = Path(os.environ.get("STUDIO_CACHE", Path.home() / ".cache/shop-listing-studio")) / "abo" / "original"
rows, cur = json.loads((root / "data/synth_manifest.json").read_text()), None
for r in rows:
    if cur != r["src"]:
        cur, src = r["src"], Image.open(cache / (r["src"] + ".jpg")).convert("RGB")
    r.update(features(render(src, r["defect"], r["param"])))
out = {}
for d, (k, s) in DETECTORS.items():
    dev = [r for r in rows if r["split"] == "dev"]
    te = [r for r in rows if r["split"] == "test"]
    thr = pick_threshold([r[k] for r in dev], [r["label"] == d for r in dev], s)
    pred = [flag(r[k], thr, s) for r in te]
    y = [r["label"] == d for r in te]
    p, rc = prf(pred, y)
    (pl, ph), (rl, rh) = bootstrap_ci(pred, y, [r["src"] for r in te])
    out[d] = {"feature": k, "sign": s, "threshold": thr, "n_pos": sum(y), "n_neg": len(y) - sum(y),
              "precision": p, "precision_ci": [pl, ph], "recall": rc, "recall_ci": [rl, rh]}
    print(d, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in out[d].items() if a != "recall_ci" and a != "precision_ci"}, [round(x, 3) for x in (pl, ph, rl, rh)])
(root / "data/quality_eval.json").write_text(json.dumps(out, indent=1))
