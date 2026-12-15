import numpy as np

from ..data import Prediction, Scene
from ..data.conventions import invert_pose
from ..registry import register
from .base import Metric, NotApplicable


def _unit(t):
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)


def pairwise_pose_errors(pred_c2w, gt_c2w, max_pairs=20000, seed=0, min_baseline_rel=1e-3):
    """Tüm (örneklenmiş) kare çiftleri için:

    rot_err      : göreli dönme hatası (derece)
    trans_err    : göreli öteleme YÖNÜ hatası, işaretten bağımsız (0–90°)  — VGGT geleneği
    trans_signed : aynı hata ama işaretli (0–180°); ters yön 180° alır
    valid        : GT hareketi anlamlı olan çiftler. GT öteleme normu, en büyük GT çift hareketinin
                   `min_baseline_rel` katından küçükse yön tanımsızdır (kamera yer değiştirmiyor) -> False.
                   Geçersiz çiftlerde trans_* değeri anlamsızdır; RTA/AUC'de ÇIKARILMALIDIR.
    Ölçekten ve global hizalamadan bağımsızdır.
    """
    n = len(pred_c2w)
    if n < 2:
        raise ValueError("Poz metrikleri için en az 2 kare gerekir")
    I, J = np.triu_indices(n, k=1)
    if len(I) > max_pairs:
        sel = np.random.default_rng(seed).choice(len(I), max_pairs, replace=False)
        I, J = I[sel], J[sel]

    def rel(c2w):
        T = invert_pose(c2w)[J] @ c2w[I]          # kamera I'den kamera J'ye
        return T[:, :3, :3], T[:, :3, 3]

    Rp, tp = rel(pred_c2w)
    Rg, tg = rel(gt_c2w)
    cos = (np.trace(np.swapaxes(Rp, 1, 2) @ Rg, axis1=1, axis2=2) - 1) / 2
    rot_err = np.degrees(np.arccos(np.clip(cos, -1, 1)))

    gt_norm = np.linalg.norm(tg, axis=1)
    # eşik: tüm çiftlerden (örnekleme değil) GT yörünge boyutuna göre
    c = gt_c2w[:, :3, 3]
    extent = float(np.linalg.norm(c - c.mean(0), axis=1).max()) * 2
    valid = gt_norm > max(min_baseline_rel * extent, 1e-9)
    pred_ok = np.linalg.norm(tp, axis=1) > 1e-12

    d = (_unit(tp) * _unit(tg)).sum(1)
    signed = np.degrees(np.arccos(np.clip(d, -1, 1)))
    unsigned = np.degrees(np.arccos(np.clip(np.abs(d), 0, 1)))
    signed = np.where(pred_ok, signed, 180.0)         # tahmin hareketi yoksa ama GT varsa: en kötü hata
    unsigned = np.where(pred_ok, unsigned, 90.0)
    return rot_err, unsigned, signed, valid


def _gt_static(gt_c2w) -> bool:
    c = gt_c2w[:, :3, 3]
    return float(np.linalg.norm(c - c.mean(0), axis=1).max()) < 1e-9


def _rta_vals(err, valid, th):
    return float((err[valid] < th).mean()) if valid.any() else float("nan")


@register("metric", "rra_rta")
class RRA_RTA(Metric):
    """RRA/RTA. RTA yalnız GT'de anlamlı hareketi olan çiftlerde hesaplanır (yoksa NaN);
    RTA = VGGT geleneği (işaretsiz), RTA_signed = işaretli (ters yön yakalanır)."""
    name, requires = "rra_rta", {"gt_poses"}

    def __init__(self, thresholds=(5, 15, 30), max_pairs=20000, min_baseline_rel=1e-3):
        self.th, self.max_pairs, self.mb = thresholds, max_pairs, min_baseline_rel

    def compute(self, pred: Prediction, scene: Scene) -> dict:
        r, t, ts, valid = pairwise_pose_errors(pred.poses, scene.gt_poses, self.max_pairs, min_baseline_rel=self.mb)
        out = {"valid_pair_frac": float(valid.mean())}
        for th in self.th:
            out[f"RRA@{th}"] = float((r < th).mean())
            out[f"RTA@{th}"] = _rta_vals(t, valid, th)
            out[f"RTA_signed@{th}"] = _rta_vals(ts, valid, th)
        return out

    def floor(self, scene: Scene) -> dict:
        keys = ["RRA"] + ([] if _gt_static(scene.gt_poses) else ["RTA", "RTA_signed"])   # sabit kamerada RTA tanımsız
        return {f"{k}@{th}": 0.0 for k in keys for th in self.th}


@register("metric", "pose_auc")
class PoseAUC(Metric):
    """AUC@N = max(RRA, RTA) hatasının birikimli eğrisi. GT hareketi olmayan çiftlerde yalnız
    dönme hatası kullanılır (öteleme yönü tanımsız). `AUC_signed` ters yönü cezalandırır."""
    name, requires = "pose_auc", {"gt_poses"}

    def __init__(self, max_threshold=30, max_pairs=20000, min_baseline_rel=1e-3):
        self.mt, self.max_pairs, self.mb = int(max_threshold), max_pairs, min_baseline_rel

    def _auc(self, err):
        hist, _ = np.histogram(err, bins=np.arange(self.mt + 1))
        return float(np.mean(np.cumsum(hist / len(err))))

    def compute(self, pred: Prediction, scene: Scene) -> dict:
        r, t, ts, valid = pairwise_pose_errors(pred.poses, scene.gt_poses, self.max_pairs, min_baseline_rel=self.mb)
        return {f"AUC@{self.mt}": self._auc(np.where(valid, np.maximum(r, t), r)),
                f"AUC_signed@{self.mt}": self._auc(np.where(valid, np.maximum(r, ts), r))}

    def floor(self, scene: Scene) -> dict:
        return {f"AUC@{self.mt}": 0.0, f"AUC_signed@{self.mt}": 0.0}


@register("metric", "ate")
class ATE(Metric):
    """Mutlak kamera konumu hatası (RMSE), standart tanımıyla: Sim(3) yalnız kamera MERKEZLERİNDEN bulunur (Umeyama).

    Yönelim hatası buraya karışmaz (onu RRA ve AUC ölçer); değer yayınlardaki ATE ile karşılaştırılabilir.
    Fotoğraf sırasından bağımsızdır. Aligner ayarlarından (ransac, rot_weight) etkilenmez."""
    name, requires, needs_scale = "ate", {"gt_poses"}, True

    def compute(self, pred: Prediction, scene: Scene) -> dict:
        from ..align import umeyama
        cp, cg = pred.poses[:, :3, 3], scene.gt_poses[:, :3, 3]
        if len(cp) < 3:
            raise NotApplicable("ATE için en az 3 kamera gerekir (2 kamera her zaman tam hizalanır)")
        s, R, t = umeyama(cp, cg)
        cp = s * cp @ R.T + t
        rmse = float(np.sqrt(np.mean(np.sum((cp - cg) ** 2, axis=1))))
        spread = float(np.mean(np.linalg.norm(cg - cg.mean(0), axis=1)))
        out = {"ATE": rmse}
        if spread > 1e-9:                         # sabit kamerada oran anlamsız
            out["ATE_norm"] = rmse / spread       # norm: GT yörünge yarıçapına oranı
        return out


@register("metric", "rpe")
class RPE(Metric):
    """Ardışık (delta kare arayla) göreli poz hatası; Sim(3) hizalamadan sonra, GT ölçeğinde.
    Kareler zamansal sıradaysa anlamlıdır. RPE_trans: öteleme farkı normunun RMSE'si (sahne birimi),
    RPE_rot: göreli dönme hatasının RMSE'si (derece)."""
    name, requires, needs_scale = "rpe", {"gt_poses", "aligned"}, True

    def __init__(self, delta: int = 1):
        self.delta = int(delta)

    def compute(self, pred: Prediction, scene: Scene) -> dict:
        n, d = len(pred.poses), self.delta
        if n <= d:
            raise ValueError(f"RPE için en az {d + 1} kare gerekir")
        rel = lambda P: invert_pose(P[:-d]) @ P[d:]
        Dp, Dg = rel(pred.poses), rel(scene.gt_poses)
        E = invert_pose(Dg) @ Dp
        trans = np.linalg.norm(E[:, :3, 3], axis=1)
        cos = (np.trace(E[:, :3, :3], axis1=1, axis2=2) - 1) / 2
        rot = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        return {"RPE_trans": float(np.sqrt(np.mean(trans ** 2))), "RPE_rot": float(np.sqrt(np.mean(rot ** 2)))}
