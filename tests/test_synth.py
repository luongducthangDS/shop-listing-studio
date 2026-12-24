import json
from pathlib import Path

import numpy as np
from PIL import Image

from studio.quality import blur_score
from studio.synth import BANDS, bbox, build_manifest, edge_ok, render, split_of


def product(n=400):
    a = np.full((n, n, 3), 255, np.uint8)
    y, x = np.indices((n, n))
    a[100:300, 120:280] = (((x[100:300, 120:280] // 8 + y[100:300, 120:280] // 8) % 2) * 200 + 20)[..., None]
    return Image.fromarray(a)


def gray(i):
    return np.asarray(i.convert("L"))


def test_blur_dark_bright_lowres_direction():
    im = product()
    assert blur_score(gray(render(im, "blur", 4.0))) < blur_score(gray(im)) / 5
    assert gray(render(im, "dark", 0.3)).mean() < gray(im).mean() * 0.4
    assert (gray(render(im, "bright", 2.0)) == 255).mean() > (gray(im) == 255).mean()
    assert min(render(im, "lowres", 240).size) == 240


def test_edge_positive_touches_border_negative_does_not():
    im = product()
    assert edge_ok(im)
    pos = render(im, "edge", 0.15)
    b = bbox(pos)
    assert b[0] == 0 or b[1] == 0 or b[2] == pos.width or b[3] == pos.height
    neg = render(im, "edge", -0.1)
    b = bbox(neg)
    assert b[0] > 0 and b[1] > 0 and b[2] < neg.width and b[3] < neg.height


def test_manifest_deterministic_and_bands():
    imgs = {"a": product(), "b": product(), "c": product()}
    m = build_manifest(imgs)
    assert m == build_manifest(imgs)
    for r in m:
        if r["label"]:
            lo, hi = BANDS[r["defect"]][1]
            assert lo <= r["param"] <= hi
    assert {r["split"] for r in m if r["src"] == "a"} == {split_of("a")}


def test_committed_manifest_split_has_no_leak():
    p = Path(__file__).parents[1] / "data" / "synth_manifest.json"
    rows = json.loads(p.read_text())
    sp = {}
    for r in rows:
        assert sp.setdefault(r["src"], r["split"]) == r["split"] == split_of(r["src"])
