"""Sim(3) hizalama (Umeyama). Tahminler ancak bir benzerlik dönüşümüne (R, t, s) kadar doğrudur;
GT ile karşılaştırmadan önce kamera merkezlerinden VE yönelimlerinden bu dönüşümü bulup pozlara ve noktalara uygularız.
Nokta bulutu, derinlik, RPE, stitch ve görüntüleyici bu hizalamayı kullanır. ATE ise standart tanımı gereği yalnız
merkezlerle kendi hizalamasını yapar (bkz. metrics/pose.py)."""
from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Optional

import numpy as np

from .data import Prediction, Scene


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """dst ≈ s * R @ src + t  çözümü (en küçük kareler). src, dst: [n,3], n >= 3."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    if n < 3:
        raise ValueError(f"Umeyama için en az 3 nokta gerekir (verilen: {n})")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / n
    s = float((D * np.diag(S)).sum() / var_s) if (with_scale and var_s > 0) else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def apply_sim3_to_points(points: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (s * (np.asarray(points, dtype=np.float64) @ R.T) + t).astype(np.float32)


def apply_sim3_to_poses(poses: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """c2w pozlara x' = sRx + t uygular. Dönme R·Rc olur, öteleme ölçeklenir."""
    out = np.array(poses, dtype=np.float64, copy=True)
    out[:, :3, :3] = R @ out[:, :3, :3]
    out[:, :3, 3] = s * (out[:, :3, 3] @ R.T) + t
    return out



# ---------------------------------------------------------------------- poz tabanlı Sim(3)
_ABS_EPS = 1e-9


def _rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    cos = (np.trace(np.swapaxes(Ra, -1, -2) @ Rb, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def fit_sim3_poses(src_poses, dst_poses, rot_weight: float = 1.0, center_weight: float = 1.0,
                   ref_extent: Optional[float] = None, min_spread_ratio: float = 1e-3,
                   dst_extent: Optional[float] = None):
    """c2w pozlardan Sim(3):  dst ≈ s·R·src + t.

    Yalnız kamera merkezleri kullanılırsa düz yolda (merkezler doğrusal) yol ekseni etrafındaki dönme,
    sabit kamerada ise ölçek belirsiz kalır. Burada kamera DÖNMELERİ de kullanılır: R, ortak bir
    Procrustes problemiyle   H = w_r·mean(R_gt·R_pred^T) + w_c·cov(merkezler, normalize)   üzerinden çözülür.
    Merkezler normalize edilir (σ'ya bölünür) ki iki terim aynı ölçekte olsun.

    ref_extent: tahmin sahnesinin tipik boyutu (ör. noktaların merkezden medyan uzaklığı). Kamera
    yayılımı bunun `min_spread_ratio` katından küçükse ölçek belirsiz sayılır. dst_extent: aynısı hedef (GT) sahne için;
    GT kamerası 2 mm oynarken tahmin 5 cm titrerse ölçek 1/25 çıkar ve bütün sahne büzülürdü.
    s her zaman pozitiftir: R yönelimlerden gelirken merkezler bunun tersini söylüyorsa en küçük kareler s<0 verir;
    bu, sahneyi ayna görüntüsüne çevirip ters yerleşmiş kameraları kusursuz gösterirdi. O durumda yalnız
    merkezlerle (Umeyama) hizalanır ve uyarılır.
    Dönüş: s, R, t, tanı (dict: scale_ambiguous, warnings, center_spread, orientation_conflict)
    """
    P, G = np.asarray(src_poses, np.float64), np.asarray(dst_poses, np.float64)
    n = len(P)
    if n < 2:
        raise ValueError(f"Poz tabanlı hizalama için en az 2 kare gerekir (verilen: {n})")
    cs, cd = P[:, :3, 3], G[:, :3, 3]
    mu_s, mu_d = cs.mean(0), cd.mean(0)
    xs, xd = cs - mu_s, cd - mu_d
    sig_s, sig_d = float(np.sqrt((xs ** 2).sum(1).mean())), float(np.sqrt((xd ** 2).sum(1).mean()))

    warns, conflict = [], False
    ambiguous = sig_s < _ABS_EPS or sig_d < _ABS_EPS
    if not ambiguous and ref_extent is not None and ref_extent > 0 and sig_s < min_spread_ratio * ref_extent:
        ambiguous = True
    if not ambiguous and dst_extent is not None and sig_d < min_spread_ratio * dst_extent:
        ambiguous = True
    if ambiguous:
        warns.append("kamera merkezleri neredeyse hareketsiz: ölçek belirsiz, s=1 alındı")

    H = rot_weight * np.mean(G[:, :3, :3] @ np.swapaxes(P[:, :3, :3], 1, 2), axis=0)
    if not ambiguous:
        H = H + center_weight * (xd / sig_d).T @ (xs / sig_s) / n
        # merkezler (neredeyse) doğrusalsa dönme yalnız kamera yönelimlerinden gelir -> uyar
        sv = np.linalg.svd(xs / sig_s, compute_uv=False)
        if sv[1] / max(sv[0], 1e-12) < 0.02 and rot_weight <= 0:
            warns.append("kamera merkezleri doğrusal ve rot_weight=0: yol ekseni etrafındaki dönme belirsiz")
    U, _, Vt = np.linalg.svd(H)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    if ambiguous:
        s = 1.0
    else:
        denom = float((xs ** 2).sum())
        s = float((xd * (xs @ R.T)).sum() / denom) if denom > 0 else 1.0
        if s <= 0:
            conflict = True
            warns.append("kamera konumları yönelimlerle çelişiyor (ters yerleşim): yalnız merkezlerle hizalandı")
            if n >= 3:
                s, R, _ = umeyama(cs, cd)
            if s <= 0:                                   # 2 kare ya da dejenere durum: yalnız boyut oranı
                s = sig_d / sig_s
    t = mu_d - s * R @ mu_s
    return s, R, t, {"scale_ambiguous": bool(ambiguous), "warnings": warns, "center_spread": sig_s,
                     "orientation_conflict": conflict}


def ransac_fit_poses(src_poses, dst_poses, iters=1000, inlier_frac=0.1, seed=0, **kw):
    """Kötü kameralara dayanıklı poz tabanlı Sim(3). Eşik: GT kamera dağılımının `inlier_frac` katı.

    Her umut veren üçlü, uyumlu kameralar değişmeyene kadar yeniden oturtulur; eşitlikte kalan hatası küçük olan seçilir.
    Böylece sonuç rastgele seçilen üçlülere (dolayısıyla fotoğraf sırasına) çok daha az bağlı kalır."""
    P, G = np.asarray(src_poses), np.asarray(dst_poses)
    n = len(P)
    cs, cd = P[:, :3, 3], G[:, :3, 3]
    spread = np.median(np.linalg.norm(cd - cd.mean(0), axis=1))
    if n < 4 or spread < _ABS_EPS:
        return fit_sim3_poses(P, G, **kw)
    thr = inlier_frac * spread
    rng = np.random.default_rng(seed)
    best, best_key = None, (0, 0.0)

    def inliers(fit):
        err = np.linalg.norm(cd - (fit[0] * cs @ fit[1].T + fit[2]), axis=1)
        inl = err < thr
        return inl, (int(inl.sum()), -float((np.minimum(err, thr) ** 2).sum()))
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        fit = fit_sim3_poses(P[idx], G[idx], **kw)
        if fit[3]["scale_ambiguous"]:
            continue
        inl, key = inliers(fit)
        if key[0] < max(3, 0.8 * best_key[0]):          # açıkça kötü: inceltmeye değmez
            continue
        for _ in range(10):
            fit = fit_sim3_poses(P[inl], G[inl], **kw)
            if fit[3]["scale_ambiguous"]:
                break
            new, new_key = inliers(fit)
            if new_key <= key:
                break
            inl, key = new, new_key
        if key > best_key:
            best, best_key = inl, key
    if best is None or best.sum() < 3:
        return fit_sim3_poses(P, G, **kw)
    s, R, t, d = fit_sim3_poses(P[best], G[best], **kw)
    d["n_inliers"] = int(best.sum())
    if best.sum() < n / 2:
        d["warnings"].append(f"RANSAC yalnız {int(best.sum())}/{n} kamerayı uyumlu buldu: hizalama güvenilir olmayabilir")
    return s, R, t, d


def ransac_umeyama(src, dst, iters=200, inlier_frac=0.1, seed=0):
    """(Eski API) yalnız merkezlerle RANSAC Umeyama."""
    n = len(src)
    spread = np.median(np.linalg.norm(dst - dst.mean(0), axis=1))
    thr = inlier_frac * max(spread, 1e-9)
    rng = np.random.default_rng(seed)
    best_inl = None
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        try:
            s, R, t = umeyama(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        err = np.linalg.norm(dst - (s * src @ R.T + t), axis=1)
        inl = err < thr
        if best_inl is None or inl.sum() > best_inl.sum():
            best_inl = inl
    if best_inl is None or best_inl.sum() < 3:
        return umeyama(src, dst)
    return umeyama(src[best_inl], dst[best_inl])


def points_extent(points) -> Optional[float]:
    """Nokta bulutunun tipik boyutu: ortancadan ortanca uzaklık."""
    if points is None or len(points) == 0:
        return None
    pts = points[:: max(1, len(points) // 20000)]
    return float(np.median(np.linalg.norm(pts - np.median(pts, axis=0), axis=1)))


def gt_is_static(scene: Scene) -> bool:
    """Gerçek kamera, sahne boyutuna göre yerinde mi duruyor? (metre cinsinden metrikler o zaman tanımsızdır)"""
    c = scene.gt_poses[:, :3, 3]
    spread = float(np.sqrt(((c - c.mean(0)) ** 2).sum(1).mean()))
    return bool(spread < max(_ABS_EPS, 1e-3 * (points_extent(scene.gt_points) or 0.0)))


class Aligner:
    """Tahmini GT'ye Sim(3) ile hizalar. Kamera merkezleri + yönelimleri birlikte kullanılır.

    rot_weight=0 verilirse eski (yalnız merkez) davranışa yaklaşır.
    """

    def __init__(self, ransac: bool = False, ransac_iters: int = 1000, inlier_frac: float = 0.1,
                 rot_weight: float = 1.0, center_weight: float = 1.0):
        self.ransac, self.iters, self.inlier_frac = ransac, ransac_iters, inlier_frac
        self.rot_weight, self.center_weight = rot_weight, center_weight

    def align(self, pred: Prediction, scene: Scene) -> Prediction:
        if scene.gt_poses is None:
            raise ValueError("Hizalama için sahnede gt_poses olmalı")
        if len(pred.poses) != len(scene.gt_poses):
            raise ValueError(f"{len(pred.poses)} tahmin poz / {len(scene.gt_poses)} GT poz")
        kw = dict(rot_weight=self.rot_weight, center_weight=self.center_weight, ref_extent=points_extent(pred.points),
                  dst_extent=points_extent(scene.gt_points))
        if self.ransac and len(pred.poses) >= 4:
            s, R, t, diag = ransac_fit_poses(pred.poses, scene.gt_poses, self.iters, self.inlier_frac, **kw)
        else:
            s, R, t, diag = fit_sim3_poses(pred.poses, scene.gt_poses, **kw)
        for w in diag["warnings"]:
            warnings.warn(f"[{scene.name}] hizalama: {w}")
        # ölçek belirsizliği GT'den mi (kamera gerçekten sabit) yoksa modelden mi (kameraları tek noktaya yığmış)?
        c = scene.gt_poses[:, :3, 3]
        gt_spread = float(np.sqrt(((c - c.mean(0)) ** 2).sum(1).mean()))
        if scene.gt_points is not None and len(scene.gt_points):
            gt_static = gt_is_static(scene)
        else:
            # GT noktası yok (COLMAP): gerçek hareketin sahneye göre büyüklüğü bilinmez. Model kamera hareketini yok denecek
            # kadar küçük bulduysa hata modelde mi sahnede mi ayırt edilemez -> None: modele kusur yazılmaz.
            gt_static = True if gt_spread < _ABS_EPS else (None if diag["scale_ambiguous"] else False)
        info = dict(pred.info, sim3_scale=s, scale_ambiguous=diag["scale_ambiguous"], gt_static=gt_static,
                    orientation_conflict=diag["orientation_conflict"], align_warnings=list(diag["warnings"]))
        if "n_inliers" in diag:
            info["n_inliers"] = diag["n_inliers"]
        depth = None if pred.depth is None else (pred.depth * s).astype(np.float32)
        return replace(
            pred,
            poses=apply_sim3_to_poses(pred.poses, s, R, t),
            points=apply_sim3_to_points(pred.points, s, R, t),
            depth=depth,
            info=info,
        )
