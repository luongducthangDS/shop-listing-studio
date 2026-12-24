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
