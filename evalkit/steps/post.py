from dataclasses import replace

import numpy as np

import warnings

from ..align import apply_sim3_to_points, apply_sim3_to_poses, fit_sim3_poses, points_extent
from ..data import Prediction, Scene
from ..registry import register
from .base import PostStep


@register("post_step", "confidence_filter")
class ConfidenceFilter(PostStep):
    """Düşük güvenli noktaları atar.

    mode="percentile": en düşük `threshold` oranındaki noktalar atılır (0.3 -> %30). Modeller arası
                       karşılaştırılabilir olduğu için varsayılan bu (güven ölçekleri modele göre değişir).
    mode="absolute"  : confidence < threshold olanlar atılır.
    """

    def __init__(self, threshold: float = 0.3, mode: str = "percentile"):
        assert mode in ("percentile", "absolute")
        self.threshold, self.mode = threshold, mode

    def apply(self, pred: Prediction, scene: Scene) -> Prediction:
        if len(pred.points) == 0:
            return pred
        thr = (np.quantile(pred.confidence, self.threshold)
               if self.mode == "percentile" else self.threshold)
        return pred.select_points(pred.confidence >= thr)


@register("post_step", "stitch_groups")
class StitchGroups(PostStep):
    """Grup grup yapılmış tahminleri ortak kareler üzerinden Sim(3) ile tek koordinat sistemine taşır.

    Sim(3), ortak karelerin kamera merkezlerinden VE dönmelerinden bulunur (düz yolda merkezler
    doğrusal olduğundan yalnız merkezlerle yol ekseni etrafındaki dönme belirsiz kalırdı).
    Ortak kareler sahne boyutuna göre hareketsizse ölçek belirsizdir: uyarı verilir ve s=1 alınır. Ortak karelerin
    konumları iki grupta birbirini tutmuyorsa (kalan hata, hareketin yarısından büyük) ölçek gürültüdür: uyarı verilir.
    """

    def apply(self, pred: Prediction, scene: Scene) -> Prediction:
        if pred.pose_group is None:
            return pred
        groups = list(np.unique(pred.pose_group))
        poses_out, pts, conf, cols, dyn, Ks, depths = {}, [], [], [], [], {}, {}
        pmaps, srcs = {}, []
        has_cols, has_dyn = pred.colors is not None, pred.point_dynamic is not None
        notes = []

        for gi, g in enumerate(groups):
            pm, qm = pred.pose_group == g, pred.point_group == g
            fi, P = pred.frame_idx[pm], pred.poses[pm]
            Kg = None if pred.K is None else pred.K[pm]
            Dg = None if pred.depth is None else pred.depth[pm]
            if gi == 0:
                s, R, t = 1.0, np.eye(3), np.zeros(3)
            else:
                shared = [k for k, f in enumerate(fi) if int(f) in poses_out]
                if len(shared) < 3:
                    raise RuntimeError(f"grup {g}: önceki gruplarla yalnız {len(shared)} ortak kare var (≥3 gerekir)")
                dst = np.stack([poses_out[int(fi[k])] for k in shared])
                s, R, t, diag = fit_sim3_poses(P[shared], dst, ref_extent=points_extent(pred.points[qm]))
                c = dst[:, :3, 3]
                err = np.linalg.norm(s * P[shared][:, :3, 3] @ R.T + t - c, axis=1)
                spread = np.linalg.norm(c - c.mean(0), axis=1)
                if not diag["scale_ambiguous"] and np.sqrt((err ** 2).mean()) > 0.5 * np.sqrt((spread ** 2).mean()):
                    diag["warnings"].append("ortak kareler iki grupta uyuşmuyor: birleştirme ölçeği güvenilir değil")
                for w in diag["warnings"]:
                    notes.append(f"grup {g}: {w}")
                    warnings.warn(f"[{scene.name}] stitch grup {g}: {w}")
            P2 = apply_sim3_to_poses(P, s, R, t)
            for k, f in enumerate(fi):
                if int(f) not in poses_out:
                    poses_out[int(f)] = P2[k]
                    if Kg is not None:
                        Ks[int(f)] = Kg[k]
                    if Dg is not None:
                        depths[int(f)] = (Dg[k] * s).astype(np.float32)
                    if pred.pixel_map is not None:
                        pmaps[int(f)] = pred.pixel_map[pm][k]
            if pred.point_src is not None:
                srcs.append((fi, np.where(pm)[0][0], pred.point_src[qm].astype(np.int64)))
            pts.append(apply_sim3_to_points(pred.points[qm], s, R, t))
            conf.append(pred.confidence[qm])
            if has_cols:
                cols.append(pred.colors[qm])
            if has_dyn:
                dyn.append(pred.point_dynamic[qm])

        order = sorted(poses_out)
        src = None
        if srcs:                                # grup içi kare no -> sahnedeki sıra
            H, W = pred.depth.shape[1:]
            pos = {f: k for k, f in enumerate(order)}
            out = []
            for fi, k0, sr in srcs:
                k, v, u = sr // (H * W), sr // W % H, sr % W
                if pmaps:                       # aynı fotoğraf başka grupta farklı dolgu almış olabilir: saklanan ızgaraya taşı
                    ax, bx, ay, by = pred.pixel_map[k].T
                    cx, dx, cy, dy = np.stack([pmaps[int(f)] for f in fi])[k - k0].T
                    u = np.clip(np.floor((ax * (u + 0.5) + bx - dx) / cx), 0, W - 1).astype(np.int64)
                    v = np.clip(np.floor((ay * (v + 0.5) + by - dy) / cy), 0, H - 1).astype(np.int64)
                out.append(np.array([pos[int(f)] for f in fi])[k - k0] * H * W + v * W + u)
            src = np.concatenate(out).astype(np.uint32)
        info = dict(pred.info)
        if notes:
            info["stitch_warnings"] = notes
        return replace(
            pred,
            poses=np.stack([poses_out[f] for f in order]),
            points=np.concatenate(pts),
            confidence=np.concatenate(conf),
            colors=np.concatenate(cols) if has_cols else None,
            point_dynamic=np.concatenate(dyn) if has_dyn else None,
            K=np.stack([Ks[f] for f in order]) if Ks else None,
            depth=np.stack([depths[f] for f in order]) if depths else None,
            pixel_map=np.stack([pmaps[f] for f in order]) if pmaps else None,
            info=info,
            point_src=src, frame_idx=None, pose_group=None, point_group=None,
        )
