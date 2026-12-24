import numpy as np
from PIL import Image, ImageDraw

from studio.segment import boundary_f, grabcut, iou


def test_iou():
    a = np.zeros((10, 10), bool); a[:5] = True
    b = np.zeros((10, 10), bool); b[:, :5] = True
    assert iou(a, a) == 1.0 and abs(iou(a, b) - 25 / 75) < 1e-9 and iou(~a & a, ~a & a) == 1.0


def test_boundary_f():
    a = np.zeros((60, 60), bool); a[10:50, 10:50] = True
    b = np.zeros((60, 60), bool); b[11:51, 10:50] = True  # lệch 1 px, trong dung sai
    c = np.zeros((60, 60), bool); c[25:30, 25:30] = True
    assert boundary_f(a, a) == 1.0 and boundary_f(a, b) > 0.95 and boundary_f(a, c) < 0.5
    assert boundary_f(a, np.zeros_like(a)) == 0.0


def test_grabcut_on_synthetic():
    im = Image.new("RGB", (200, 200), (255, 255, 255))
    ImageDraw.Draw(im).ellipse((60, 60, 140, 140), fill=(200, 30, 30))
    gt = np.zeros((200, 200), bool); gt[60:140, 60:140] = True
    assert iou(grabcut(im), gt) > 0.8
