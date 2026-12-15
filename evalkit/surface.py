"""Hangi pikselde gerçekten bir yüzey var? (yok = gökyüzü / boşluk)

Modeller gökyüzüne de bir derinlik verir; bu noktaların doğru ya da yanlışlığı ölçülemez, çünkü orada GT yoktur. Karar yalnız
GT'den verilir, tahmine bakılmaz: her model için aynı pikseller ayıklanır."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .data import DataError, Scene


def load_gt_depth(path) -> np.ndarray:
    if not str(path).endswith(".npy"):
        raise DataError(f"GT derinlik biçimi desteklenmiyor ({path}); .npy (metre) bekleniyor")
    try:
        return np.load(path).astype(np.float64)
    except Exception as e:
        raise DataError(f"GT derinlik okunamadı: {path} ({e})") from e


def sample_like_model(a: np.ndarray, hw: tuple, pixel_map, fill):
    """Orijinal karedeki `a` haritasını modelin gördüğü karenin piksellerine taşır.

    pixel_map = (ax, bx, ay, by): model pikseli u -> orijinal karedeki oran  ax·(u+0.5)+bx  (0..1).
    Kırpma ve dolgu böylece aynen uygulanır; orijinal karenin dışına düşen pikseller `fill` olur."""
    ax, bx, ay, by = pixel_map
    h0, w0 = a.shape
    x = np.floor((ax * (np.arange(hw[1]) + 0.5) + bx) * w0).astype(int)
    y = np.floor((ay * (np.arange(hw[0]) + 0.5) + by) * h0).astype(int)
    okx, oky = (x >= 0) & (x < w0), (y >= 0) & (y < h0)
    out = a[np.ix_(np.clip(y, 0, h0 - 1), np.clip(x, 0, w0 - 1))].copy()
    out[~(oky[:, None] & okx[None, :])] = fill
    return out


def project_points(scene: Scene, i: int, cell: int = 4, points=None):
    """GT noktalarını i. kameraya düşürür. cell×cell piksellik hücre başına -> (en yakın z, nokta sayısı); boş hücre z=inf."""
    w, h = scene.original_size(i)
    K, T = scene.K[i], scene.gt_poses[i]
    X = (np.asarray(scene.gt_points if points is None else points, np.float64) - T[:3, 3]) @ T[:3, :3]
    X = X[X[:, 2] > 0.05]
    u = np.floor((K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2]) / cell)
    v = np.floor((K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]) / cell)
    H, W = -(-h // cell), -(-w // cell)
    ok = (u >= 0) & (v >= 0) & (u < W) & (v < H)
    idx = v[ok].astype(int) * W + u[ok].astype(int)
    z = np.full(H * W, np.inf)
    np.minimum.at(z, idx, X[ok, 2])
    return z.reshape(H, W), np.bincount(idx, minlength=H * W).reshape(H, W)


def surface_mask(scene: Scene, i: int, hw: tuple, pixel_map) -> np.ndarray:
    """Modelin ızgarasında [H,W] bool: True = burada GT yüzeyi (ya da dinamik nesne) var."""
    if scene.gt_depth is not None:
        g = load_gt_depth(scene.gt_depth[i])
        surf = np.isfinite(g) & (g > 0) & (g < scene.max_depth)
    else:                                       # derinlik yok: GT noktalarının düştüğü bölge (delikler kapatılarak)
        from scipy.ndimage import binary_closing
        w, _ = scene.original_size(i)
        surf = np.isfinite(project_points(scene, i, cell=max(1, round(w / 96)))[0])
        surf = binary_closing(np.pad(surf, 3, mode="edge"), iterations=2)[3:-3, 3:-3]
    out = sample_like_model(surf, hw, pixel_map, False)
    m = scene.load_mask(i)
    return out if m is None else out | sample_like_model(m, hw, pixel_map, False)


def points_on_surface(pred, scene: Scene) -> Optional[np.ndarray]:
    """Tahmin noktalarından gerçek bir yüzeye bakanlar [M] bool. Noktaların kaynağı bilinmiyorsa None."""
    if pred.point_src is None or pred.depth is None or pred.pixel_map is None or scene.gt_poses is None:
        return None
    n, H, W = pred.depth.shape
    src = pred.point_src.astype(np.int64)
    frame, keep = src // (H * W), np.zeros(len(src), bool)
    for i in np.unique(frame):
        sel = frame == i
        keep[sel] = surface_mask(scene, int(i), (H, W), pred.pixel_map[i]).ravel()[src[sel] % (H * W)]
    return keep
