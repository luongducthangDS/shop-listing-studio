import numpy as np

from studio.quality import blur_score, exposure


def checker(n=64, k=8):
    y, x = np.indices((n, n))
    return (((x // k) + (y // k)) % 2 * 255).astype(np.uint8)


def box_blur(a, r=3):
    p = np.pad(a.astype(float), r, mode="edge")
    out = np.zeros_like(a, dtype=float)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out += p[dy:dy + a.shape[0], dx:dx + a.shape[1]]
    return out / (2 * r + 1) ** 2


def test_blur_lowers_score():
    sharp = checker()
    assert blur_score(box_blur(sharp)) < blur_score(sharp) / 5


def test_flat_image_scores_zero():
    assert blur_score(np.full((32, 32), 128)) == 0.0


def test_exposure_dark_and_bright():
    dark = exposure(np.full((10, 10), 5))
    assert dark["dark"] == 1.0 and dark["bright"] == 0.0
    bright = exposure(np.full((10, 10), 250))
    assert bright["bright"] == 1.0 and bright["mean"] == 250.0


def test_exposure_mixed():
    a = np.zeros((10, 10)); a[:, 5:] = 255
    e = exposure(a)
    assert e["dark"] == 0.5 and e["bright"] == 0.5
