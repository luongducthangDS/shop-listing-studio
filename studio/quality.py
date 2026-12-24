"""Kiểm chất lượng ảnh sản phẩm trên ảnh xám (mảng numpy 2D, giá trị 0..255)."""
import numpy as np


def blur_score(gray: np.ndarray) -> float:
    """Phương sai của Laplacian 4 lân cận: càng thấp càng mờ."""
    g = gray.astype(np.float64)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def exposure(gray: np.ndarray, low: int = 20, high: int = 235) -> dict:
    """Tỉ lệ điểm ảnh quá tối / cháy sáng và độ sáng trung bình."""
    g = gray.astype(np.float64)
    return {"mean": float(g.mean()), "dark": float((g < low).mean()), "bright": float((g > high).mean())}


def features(img) -> dict:
    """Đặc trưng ảnh PIL cho từng lỗi; tính trên bản thu nhỏ cạnh ngắn 256 px (độc lập độ phân giải gốc)."""
    from PIL import Image

    short = min(img.size)
    s = 256 / short
    g = np.asarray(img.convert("L").resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BILINEAR)).astype(np.float64)
    p95 = float(np.percentile(g, 95))
    ref = max(p95, 1.0)  # độ sáng nền ước lượng; chuẩn hoá để ảnh tối không bị tính là mờ/chạm mép
    frame = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    return {
        "short": float(short),
        "blur": blur_score(g) / ref**2,
        "p95": p95,
        "sat": float((g >= 254).mean()),
        "p25": float(np.percentile(g, 25)),
        "border": float((frame < 0.94 * ref).mean()),
    }


# lỗi -> (đặc trưng, dấu): dấu -1 = lỗi khi đặc trưng THẤP hơn ngưỡng, +1 = khi CAO hơn
DETECTORS = {"blur": ("blur", -1), "dark": ("p95", -1), "bright": ("sat", 1), "lowres": ("short", -1), "edge": ("border", 1)}
MESSAGES = {
    "blur": "Ảnh bị mờ: giữ chắc tay hoặc dùng chân đế, chạm vào sản phẩm để lấy nét rồi chụp lại.",
    "dark": "Ảnh quá tối: chụp gần cửa sổ hoặc bật thêm đèn, tránh ngược sáng.",
    "bright": "Ảnh bị cháy sáng: tránh đèn flash/nắng gắt trực tiếp, giảm độ sáng hoặc chụp nơi có ánh sáng dịu.",
    "lowres": "Ảnh độ phân giải thấp: chụp ở chế độ gốc của máy, không dùng ảnh đã nén hay chụp lại màn hình.",
    "edge": "Sản phẩm bị cắt hoặc sát mép: lùi ra xa, chừa lề quanh sản phẩm khi chụp.",
}


def pick_threshold(values, labels, sign: int) -> float:
    """Ngưỡng tối đa F1 trên (values, labels bool). Ứng viên = trung điểm các giá trị liền kề."""
    v = np.asarray(values, float) * sign
    y = np.asarray(labels, bool)
    u = np.unique(v)
    best, bt = -1.0, float(u[0])
    for t in (u[:-1] + u[1:]) / 2:
        pred = v > t
        tp = (pred & y).sum()
        f1 = 2 * tp / max(pred.sum() + y.sum(), 1)
        if f1 > best:
            best, bt = f1, float(t)
    return bt * sign


def flag(value: float, thr: float, sign: int):
    return value > thr if sign > 0 else value < thr


def prf(pred, y):
    pred, y = np.asarray(pred, bool), np.asarray(y, bool)
    tp = int((pred & y).sum())
    return tp / max(pred.sum(), 1), tp / max(y.sum(), 1)


def bootstrap_ci(pred, y, groups, n: int = 1000, seed: int = 0):
    """CI 95 % (percentile) của (P, R), lấy mẫu lại theo nhóm (ảnh nguồn) để mẫu cùng ảnh không bị coi độc lập."""
    pred, y, groups = np.asarray(pred, bool), np.asarray(y, bool), np.asarray(groups)
    ids, inv = np.unique(groups, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(ids))]
    rng = np.random.default_rng(seed)
    ps, rs = [], []
    for _ in range(n):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(ids), len(ids))])
        p, r = prf(pred[s], y[s])
        ps.append(p), rs.append(r)
    q = lambda a: [float(x) for x in np.percentile(a, [2.5, 97.5])]
    return q(ps), q(rs)


def check(img, thresholds: dict) -> list[dict]:
    """Trả danh sách lỗi phát hiện {defect, message}; thresholds = {lỗi: ngưỡng} từ data/quality_eval.json."""
    f = features(img)
    return [{"defect": d, "message": MESSAGES[d]} for d, (k, s) in DETECTORS.items() if flag(f[k], thresholds[d], s)]
