import numpy as np
from PIL import Image

from studio.quality import bootstrap_ci, check, features, flag, pick_threshold, prf
from studio.synth import render
from test_synth import product


def test_pick_threshold_separates_both_signs():
    assert 3 < pick_threshold([1, 2, 3, 7, 8, 9], [0, 0, 0, 1, 1, 1], 1) < 7
    assert 3 < pick_threshold([1, 2, 3, 7, 8, 9], [1, 1, 1, 0, 0, 0], -1) < 7
    assert flag(1, 5, -1) and not flag(9, 5, -1) and flag(9, 5, 1)


def test_prf_and_ci_bounds():
    p, r = prf([1, 1, 0, 0], [1, 0, 1, 0])
    assert (p, r) == (0.5, 0.5)
    (pl, ph), (rl, rh) = bootstrap_ci([1, 1, 0, 0] * 5, [1, 0, 1, 0] * 5, list(range(20)), n=200)
    assert 0 <= pl <= ph <= 1 and 0 <= rl <= rh <= 1


def test_check_flags_defects_not_clean():
    im = product()  # vật thể giữa ảnh, nền trắng, 400 px
    f = features(im)
    thr = {"blur": f["blur"] / 3, "dark": 128, "bright": 0.9, "lowres": 300, "edge": 0.2}
    assert check(im, thr) == []
    assert [x["defect"] for x in check(render(im, "blur", 4.0), thr)] == ["blur"]
    assert [x["defect"] for x in check(render(im, "dark", 0.3), thr)] == ["dark"]
    assert [x["defect"] for x in check(render(im, "lowres", 240), thr)] == ["lowres"]
    assert "edge" in [x["defect"] for x in check(render(im, "edge", 0.2), thr)]
    assert all("chụp" in x["message"] for x in check(render(im, "dark", 0.3), thr))
