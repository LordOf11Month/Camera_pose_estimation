"""Projenin sabit gösterim kuralları ve dönüşüm yardımcıları.

Poz       : camera-to-world (c2w), 4x4, float64
Eksenler  : OpenCV (x sağa, y aşağı, z ileri)
Birimler  : sentetik sahnelerde metre
"""
import numpy as np

# Unity (sol-elli, y yukarı) -> OpenCV (sağ-elli, y aşağı): y ekseni çevrilir.
_F = np.diag([1.0, -1.0, 1.0, 1.0])
UNITY_POINT_FLIP = np.array([1.0, -1.0, 1.0])


def orthonormalize(R: np.ndarray) -> np.ndarray:
    """Ölçek/kayma içeren 3x3'ü en yakın dönme matrisine çevirir (batch'li)."""
    U, _, Vt = np.linalg.svd(R)
    R2 = U @ Vt
    det = np.linalg.det(R2)
    U[..., :, -1] *= np.where(det < 0, -1.0, 1.0)[..., None]
    return U @ Vt


def unity_matrix_problems(m) -> list:
    """Ham Unity matrislerinde (düzeltme ve dönüşümden ÖNCE) yanlış dışa aktarmanın izleri. Boş liste = sorun yok."""
    m = np.asarray(m, dtype=np.float64).reshape(-1, 4, 4)
    out = []
    if not np.isfinite(m).all():
        return ["c2w içinde NaN/Inf var"]
    if not np.allclose(m[:, 3], [0, 0, 0, 1], atol=1e-4):
        out.append("c2w alt satırı 0 0 0 1 değil: matris sütun-öncelikli yazılmış olabilir (m[i] yerine m[satır, sütun] kullanın)")
    R = m[:, :3, :3]
    if (np.linalg.det(R) <= 0).any():
        out.append("c2w eksenleri aynalı (det<0): Camera.cameraToWorldMatrix yerine transform.localToWorldMatrix kullanın")
    Q = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-12)
    if not np.allclose(np.swapaxes(Q, 1, 2) @ Q, np.eye(3), atol=1e-3):
        out.append("c2w eksenleri birbirine dik değil (kayma var)")
    return out


def unity_to_opencv_c2w(m) -> np.ndarray:
    """Unity `transform.localToWorldMatrix` (4x4) -> OpenCV c2w.

    Unity kamerası: x sağ, y yukarı, z ileri (sol-elli dünya).
    c2w_cv = F @ c2w_unity @ F   (F = diag(1,-1,1,1)) — hem dünya hem kamera y'si çevrilir.
    """
    m = np.asarray(m, dtype=np.float64).reshape(-1, 4, 4)
    out = _F @ m @ _F
    out[:, :3, :3] = orthonormalize(out[:, :3, :3])  # Unity matrisinde ölçek olabilir
    out[:, 3, :] = [0, 0, 0, 1]
    return out


def invert_pose(T: np.ndarray) -> np.ndarray:
    """Rijit 4x4 (veya [N,4,4]) dönüşümün tersi."""
    T = np.asarray(T, dtype=np.float64)
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    out = np.zeros_like(T)
    Rt = np.swapaxes(R, -1, -2)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -(Rt @ t[..., None])[..., 0]
    out[..., 3, 3] = 1.0
    return out


def quat_wxyz_to_R(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def colmap_to_c2w(qvec, tvec) -> np.ndarray:
    """COLMAP (world-to-camera, OpenCV eksenleri) -> c2w 4x4."""
    w2c = np.eye(4)
    w2c[:3, :3] = quat_wxyz_to_R(qvec)
    w2c[:3, 3] = tvec
    return invert_pose(w2c)
