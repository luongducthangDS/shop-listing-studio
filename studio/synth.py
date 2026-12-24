"""Tập suy biến có nhãn: ảnh sạch + một lỗi với tham số biết trước. Nhãn do dải tham số quyết định."""
import hashlib
import random

import numpy as np
from PIL import Image, ImageFilter

DEFECTS = ("blur", "dark", "bright", "lowres", "edge")
# (âm = lỗi nhẹ, vẫn chấp nhận được; dương = lỗi rõ) -> dải tham số, đóng hai đầu
BANDS = {
    "blur": {0: (0.5, 1.0), 1: (3.0, 6.0)},       # bán kính Gaussian (px, ảnh gốc 900-1600 px)
    "dark": {0: (0.7, 0.9), 1: (0.2, 0.4)},       # nhân độ sáng
    "bright": {0: (1.05, 1.2), 1: (1.6, 2.2)},    # nhân độ sáng rồi cắt 255
    "lowres": {1: (240, 560)},                    # cạnh ngắn sau thu nhỏ (px); âm = ảnh sạch (>= 900)
    "edge": {0: (0.05, 0.15), 1: (0.05, 0.25)},   # 0: lề giữ quanh bbox; 1: phần bbox bị cắt mỗi cạnh
}


def split_of(image_id: str) -> str:
    """Chia dev/test theo ảnh nguồn (băm cố định) để không rò rỉ giữa hai tập."""
    return "dev" if int(hashlib.sha1(image_id.encode()).hexdigest()[:8], 16) % 2 == 0 else "test"


def bbox(img: Image.Image, thr: int = 240):
    """Hộp bao vùng không-trắng (nền ABO gần như trắng), (l, t, r, b) hoặc None."""
    m = np.asarray(img.convert("L")) < thr
    ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
    if not len(ys):
        return None
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def edge_ok(img: Image.Image, margin: float = 0.03) -> bool:
    """Ảnh nguồn dùng được cho lỗi 'edge' nếu vật thể không đã chạm mép."""
    b = bbox(img)
    if not b:
        return False
    w, h = img.size
    return b[0] >= margin * w and b[1] >= margin * h and b[2] <= (1 - margin) * w and b[3] <= (1 - margin) * h


def render(img: Image.Image, defect: str | None, param: float | None) -> Image.Image:
    img = img.convert("RGB")
    if defect is None:
        return img
    if defect == "blur":
        return img.filter(ImageFilter.GaussianBlur(param))
    if defect in ("dark", "bright"):
        a = np.asarray(img).astype(np.float64) * param
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if defect == "lowres":
        s = param / min(img.size)
        return img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BILINEAR)
    if defect == "edge":
        l, t, r, b = bbox(img)
        w, h = img.size
        if param < 0:  # lề giữ: -m là tỉ lệ lề quanh bbox (không chạm mép)
            m = -param
            dx, dy = (r - l) * m, (b - t) * m
            return img.crop((max(0, int(l - dx)), max(0, int(t - dy)), min(w, int(r + dx)), min(h, int(b + dy))))
        dx, dy = (r - l) * param, (b - t) * param
        return img.crop((int(l + dx), int(t + dy), int(r - dx), int(b - dy)))
    raise ValueError(defect)


def build_manifest(images: dict, seed: int = 0) -> list[dict]:
    """images: {image_id: PIL.Image}. Mỗi ảnh nguồn -> 1 ảnh sạch + với mỗi lỗi: 1 mẫu nhẹ (nhãn âm) và 1 mẫu rõ (nhãn dương)."""
    rng = random.Random(seed)
    rows = []
    for iid in sorted(images):
        sp = split_of(iid)
        rows.append({"id": f"{iid}:clean", "src": iid, "split": sp, "defect": None, "param": None, "label": None})
        for d in DEFECTS:
            if d == "edge" and not edge_ok(images[iid]):
                continue
            for pos, (lo, hi) in sorted(BANDS[d].items()):
                p = round(rng.uniform(lo, hi), 3)
                if d == "edge" and pos == 0:
                    p = -p
                rows.append({"id": f"{iid}:{d}:{pos}", "src": iid, "split": sp, "defect": d, "param": p,
                             "label": d if pos else None})
    return rows
