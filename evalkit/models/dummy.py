"""GPU'suz, model'siz sahte adaptör: GT'ye gürültü + rastgele Sim(3) ekleyerek 'tahmin' üretir.

Amaç: boru hattını (run -> evaluate -> view) laptopta uçtan uca denemek ve testler.
Her `predict` çağrısı farklı bir Sim(3) uygular -> StitchGroups'u da sınar.
"""
import numpy as np

from ..align import apply_sim3_to_points, apply_sim3_to_poses
from ..data import Prediction, Scene
from ..registry import register
from .base import ModelAdapter


def _random_rotation(rng) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return Q * np.sign(np.linalg.det(Q))


def _small_rotation(rng, deg: float) -> np.ndarray:
    v = rng.normal(size=3)
    v = v / np.linalg.norm(v) * np.radians(deg) * rng.uniform(0, 1)
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


@register("model", "dummy")
class DummyAdapter(ModelAdapter):
    def __init__(self, rot_noise_deg=0.0, trans_noise=0.0, point_noise=0.0, n_points=5000, seed=0):
        self.rot, self.tr, self.pn = rot_noise_deg, trans_noise, point_noise
        self.n_points, self.seed, self._calls = n_points, seed, 0

    def _predict(self, scene: Scene) -> Prediction:
        rng = np.random.default_rng(self.seed + self._calls)
        self._calls += 1
        n = len(scene)

        gt = scene.gt_poses
        if gt is None:
            gt = np.tile(np.eye(4), (n, 1, 1))
            gt[:, :3, 3] = rng.normal(size=(n, 3))
        poses = gt.copy()
        extent = max(float(np.std(gt[:, :3, 3])), 1e-3)
        for i in range(n):
            poses[i, :3, :3] = _small_rotation(rng, self.rot) @ poses[i, :3, :3]
        poses[:, :3, 3] += rng.normal(size=(n, 3)) * self.tr * extent

        if scene.gt_points is not None and len(scene.gt_points):
            idx = rng.integers(0, len(scene.gt_points), self.n_points)
            pts = scene.gt_points[idx].astype(np.float64)
        else:
            pts = rng.uniform(-1, 1, size=(self.n_points, 3))
        pts = pts + rng.normal(size=pts.shape) * self.pn * extent

        s, R, t = rng.uniform(0.3, 3.0), _random_rotation(rng), rng.normal(size=3) * 5
        return Prediction(
            poses=apply_sim3_to_poses(poses, s, R, t),
            points=apply_sim3_to_points(pts, s, R, t),
            confidence=rng.uniform(0, 1, self.n_points).astype(np.float32),
            colors=rng.integers(0, 255, (self.n_points, 3), dtype=np.uint8),
            K=scene.K.copy(),
        )
