import numpy as np
from scipy.spatial import cKDTree

from ..data import Prediction, Scene
from ..registry import register
from ..surface import points_on_surface
from .base import Metric, ModelFailure


def visible_gt_mask(scene: Scene, points: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    """GT noktalarından en az bir GT kameranın görüntüsüne düşenleri işaretler (z>0 ve piksel sınırları içinde).

    Kameraların hiç görmediği yerler tahminde de olamaz; completeness'e sokulmaz.
    NOT: kapanma (occlusion) denetlenmez — başka bir yüzeyin arkasındaki nokta 'görünür' sayılır.
    """
    pts = np.asarray(points, np.float64)
    vis = np.zeros(len(pts), bool)
    for i in range(len(scene.gt_poses)):
        w, h = scene.current_size(i)
        c2w, K = scene.gt_poses[i], scene.K[i]
        for a in range(0, len(pts), chunk):
            p = pts[a:a + chunk]
            cam = (p - c2w[:3, 3]) @ c2w[:3, :3]
            z = cam[:, 2]
            ok = z > 1e-9
            zz = np.where(ok, z, 1.0)
            u = K[0, 0] * cam[:, 0] / zz + K[0, 2]
            v = K[1, 1] * cam[:, 1] / zz + K[1, 2]
            vis[a:a + chunk] |= ok & (u >= -0.5) & (u <= w - 0.5) & (v >= -0.5) & (v <= h - 0.5)
    return vis


@register("metric", "chamfer")
class Chamfer(Metric):
    """Hizalanmış tahmin noktaları ile GT statik noktalar arası Chamfer + precision/recall/F-score.

    accuracy (tahmin->GT): dinamik nesne/gürültü cezalandırılır; completeness (GT->tahmin).
    KD-ağaçları TAM bulutlarla kurulur, yalnızca sorgu noktaları `max_points`'e seyreltilir
    (kusursuz tahmin tam 0 verir).
    visible_only=True: completeness yalnız GT kameralarının gördüğü GT noktaları üzerinden hesaplanır.
    fscore_thresholds: sahne biriminde (Unity'de metre) eşikler.
    ignore_sky=True: GT'de yüzey olmayan piksellerden (gökyüzü) gelen noktalar hesaba katılmaz; oranı `Sky_point_frac`.
    GT derinlik varsa oradan, yoksa GT noktalarının kameralara düştüğü bölgeden bulunur (points.npy sık olmalı).
    """
    name, requires, needs_scale = "chamfer", {"gt_points", "gt_poses", "aligned"}, True

    def __init__(self, max_points=50000, seed=0, visible_only=True, fscore_thresholds=(0.05, 0.1),
                 ignore_sky=True):
        self.max_points, self.seed, self.visible_only = max_points, seed, visible_only
        self.taus, self.ignore_sky = tuple(fscore_thresholds), ignore_sky

    def _sub(self, x, rng):
        return x if len(x) <= self.max_points else x[rng.choice(len(x), self.max_points, replace=False)]

    def compute(self, pred: Prediction, scene: Scene) -> dict:
        if len(pred.points) == 0:
            raise ModelFailure("tahmin nokta bulutu boş")
        rng = np.random.default_rng(self.seed)
        gt_all = np.asarray(scene.gt_points, np.float64)
        out = {}
        pts = pred.points
        surf = points_on_surface(pred, scene) if self.ignore_sky else None
        if surf is not None:
            out["Sky_point_frac"] = float(1 - surf.mean())
            pts = pts[surf]
            if len(pts) == 0:
                raise ModelFailure("gerçek bir yüzeye bakan tahmin noktası yok")
        gt_q = gt_all
        if self.visible_only:
            vis = visible_gt_mask(scene, gt_all)
            out["GT_visible_frac"] = float(vis.mean())
            if not vis.any():
                raise ValueError("hiçbir GT nokta GT kameralarından görünmüyor (K/poz/nokta eşleşmesini kontrol et)")
            gt_q = gt_all[vis]
        p_q, g_q = self._sub(pts, rng), self._sub(gt_q, rng)
        d_acc = cKDTree(gt_all).query(p_q)[0]                   # ağaç: tam GT
        d_comp = cKDTree(pts).query(g_q)[0]             # ağaç: tam tahmin
        acc, comp = float(d_acc.mean()), float(d_comp.mean())
        out.update({"Chamfer": (acc + comp) / 2, "Chamfer_acc": acc, "Chamfer_comp": comp})
        for tau in self.taus:
            P, R = float((d_acc < tau).mean()), float((d_comp < tau).mean())
            out[f"Precision@{tau:g}"], out[f"Recall@{tau:g}"] = P, R
            out[f"F@{tau:g}"] = 2 * P * R / (P + R) if P + R > 0 else 0.0
        return out

    def floor(self, scene: Scene) -> dict:
        return {f"{k}@{tau:g}": 0.0 for k in ("Precision", "Recall", "F") for tau in self.taus}


@register("metric", "cost")
class Cost(Metric):
    """Çalışma süresi ve GPU tepe belleği (pipeline'ın kaydettiği değerler). GT gerektirmez.

    inference_s: yalnız model ileri geçişi (adaptör `model_s` raporlarsa; dosya yazma/okuma ve
    derinlik->nokta dönüşümü hariç). total_s: tüm predict() süresi. Dış süreçte çalışan model (MUSt3R) süresini ve
    belleğini kendisi bildirmezse bu değerler YAZILMAZ (yanlış kıyas yerine boş)."""
    name, requires = "cost", set()

    KEYS = ("inference_s", "total_s", "peak_mem_mb")

    def compute(self, pred: Prediction, scene: Scene) -> dict:
        return {k: float(pred.timing[k]) for k in self.KEYS if k in pred.timing}
