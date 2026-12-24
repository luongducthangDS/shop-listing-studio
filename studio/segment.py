"""Tách nền: u2netp (onnxruntime) và baseline GrabCut. Import nặng để lazy."""
import numpy as np
from PIL import Image

SIZE = 320


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    u = (a | b).sum()
    return 1.0 if u == 0 else float((a & b).sum() / u)


def boundary_f(pred: np.ndarray, gt: np.ndarray, tol: int = 2) -> float:
    """F-measure trên đường biên, dung sai `tol` px (khoảng cách Chebyshev qua giãn nở)."""
    import cv2
    def edge(m):
        m = m.astype(np.uint8)
        return m - cv2.erode(m, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    ep, eg = edge(pred), edge(gt)
    if ep.sum() == 0 and eg.sum() == 0:
        return 1.0
    if ep.sum() == 0 or eg.sum() == 0:
        return 0.0
    p = (ep & cv2.dilate(eg, k)).sum() / ep.sum()
    r = (eg & cv2.dilate(ep, k)).sum() / eg.sum()
    return 0.0 if p + r == 0 else float(2 * p * r / (p + r))


class U2NetP:
    def __init__(self, path):
        import onnxruntime as ort
        self.s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name

    def mask(self, img: Image.Image) -> np.ndarray:
        """Trả mask xác suất float32 [0,1] cùng kích thước ảnh (h, w)."""
        x = np.asarray(img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), np.float32)
        x = x / max(x.max(), 1e-6)
        x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        y = self.s.run(None, {self.inp: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
        y = (y - y.min()) / max(y.max() - y.min(), 1e-6)
        return np.asarray(Image.fromarray(y).resize(img.size, Image.BILINEAR), np.float32)


def grabcut(img: Image.Image, margin: float = 0.05, iters: int = 5) -> np.ndarray:
    """Baseline: GrabCut khởi tạo bằng khung chữ nhật chừa lề `margin`; chạy ở cạnh dài 320 px. Trả mask bool."""
    import cv2
    w, h = img.size
    s = SIZE / max(w, h)
    small = np.asarray(img.convert("RGB").resize((max(2, round(w * s)), max(2, round(h * s)))))[:, :, ::-1].copy()
    sh, sw = small.shape[:2]
    mx, my = max(1, int(sw * margin)), max(1, int(sh * margin))
    m = np.zeros((sh, sw), np.uint8)
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(small, m, (mx, my, sw - 2 * mx, sh - 2 * my), bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    out = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
    return np.asarray(Image.fromarray(out).resize((w, h), Image.NEAREST)).astype(bool)
