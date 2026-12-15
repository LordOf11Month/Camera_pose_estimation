"""Derinlik ve statik/dinamik ayrımlı metrikler."""
import numpy as np
from scipy.spatial import cKDTree

from ..data import Prediction, Scene
from ..registry import register
from ..surface import load_gt_depth, points_on_surface, sample_like_model
from .base import Metric, ModelFailure, NotApplicable


# Modeller kenarları yama boyutuna (çoğunlukla 16 px) yuvarlar: kısa kenarda yarım yamaya kadar fark normaldir.
_ROUND_PX = 8.5


def _resize_nearest(a: np.ndarray, hw: tuple) -> np.ndarray:
    if a.shape == hw:
        return a
    h0, w0 = a.shape
    ys = np.minimum((np.arange(hw[0]) + 0.5) * h0 / hw[0], h0 - 1).astype(int)
    xs = np.minimum((np.arange(hw[1]) + 0.5) * w0 / hw[1], w0 - 1).astype(int)
    return a[np.ix_(ys, xs)]


@register("metric", "depth")
class DepthMetric(Metric):
    """AbsRel ve δ<1.25. Tahmin derinliği Sim(3) hizalamanın ölçeğiyle GT ölçeğine getirilmiştir.

    Tahminde `pixel_map` varsa GT derinlik ve maske, modelin yükleyicisiyle aynı kırpma/dolgudan geçirilir; yoksa
    en-yakın-komşu ile indirgenir ve boyutlar yama yuvarlaması (8 px) dışında uyuşmalıdır.
    Modelin derinlik vermediği (0) pikseller sayılmaz: maskeli koşularda maskelenen bölge böyledir. Bu yüzden maskeli ve
    maskesiz koşuları `AbsRel_static` / `Delta1_static` üzerinden karşılaştırın. Boyut eşitleme dolgusu (negatif) hiç sayılmaz.
    Gökyüzü: GT'de 0, sonsuz ya da sahnenin `max_depth` değerinden uzak pikseller dışarıda kalır.
    Dinamik maske varsa `_static` / `_dynamic` piksel ayrımı da raporlanır (hareketli nesnelerde
    derinlik kalitesi). Pikseller havuzlanır (kare ortalaması değil)."""
    name, requires, needs_scale = "depth", {"gt_depth", "aligned", "depth"}, True

    def __init__(self, max_depth: float = None, thresh: float = 1.25):
        self.max_depth, self.thresh = max_depth, thresh

    def compute(self, pred: Prediction, scene: Scene) -> dict:
        acc = {k: [0.0, 0.0, 0] for k in ("all", "static", "dynamic")}   # sum_absrel, sum_ok, n
        n_valid, n_total = 0, 0
        max_depth = scene.max_depth if self.max_depth is None else self.max_depth
        for i in range(len(pred.depth)):
            d = pred.depth[i].astype(np.float64)
            g_full = load_gt_depth(scene.gt_depth[i])
            if pred.pixel_map is not None:
                g = sample_like_model(g_full, d.shape, pred.pixel_map[i], np.nan)
                m = scene.load_mask(i) if scene.dynamic_masks else None
                m = None if m is None else sample_like_model(m, d.shape, pred.pixel_map[i], False)
            else:
                (gh, gw), (dh, dw) = g_full.shape, d.shape
                if min(abs(dh - dw * gh / gw), abs(dw - dh * gw / gh)) > _ROUND_PX:
                    raise ValueError(f"kare {i}: GT derinlik {g_full.shape} ile tahmin {d.shape} en/boy oranı uyuşmuyor")
                g = _resize_nearest(g_full, d.shape)
                m = scene.load_mask(i, size=(d.shape[1], d.shape[0])) if scene.dynamic_masks else None
            ok = np.isfinite(g) & (g > 0) & (g < max_depth) & ~(d < 0)
            n_total += int(ok.sum())
            ok &= np.isfinite(d) & (d > 0)
            n_valid += int(ok.sum())
            ratio = np.where(ok, np.maximum(d / np.where(g > 0, g, 1), g / np.where(d > 0, d, 1)), 1.0)
            absrel = np.where(ok, np.abs(d - g) / np.where(g > 0, g, 1), 0.0)
            good = ok & (ratio < self.thresh)
            groups = {"all": ok}
            if m is not None:
                m = m.astype(bool)
                groups.update(static=ok & ~m, dynamic=ok & m)
            for k, sel in groups.items():
                acc[k][0] += float(absrel[sel].sum())
                acc[k][1] += float(good[sel].sum())
                acc[k][2] += int(sel.sum())
        if n_total == 0:
            raise NotApplicable("GT derinlikte geçerli piksel yok")
        if n_valid == 0:
            raise ModelFailure("modelin geçerli derinlik pikseli yok")
        out = {"Depth_valid_frac": n_valid / n_total}
        for k, (a, g, n) in acc.items():
            if n:
                suffix = "" if k == "all" else f"_{k}"
                out[f"AbsRel{suffix}"], out[f"Delta1{suffix}"] = a / n, g / n
        return out

    def floor(self, scene: Scene) -> dict:
        return {k: 0.0 for k in (("Delta1", "Delta1_static", "Delta1_dynamic") if scene.dynamic_masks else ("Delta1",))}


@register("metric", "dynamic")
class DynamicMetric(Metric):
    """Dinamik nesnelerin nokta bulutuna etkisi (adaptör `point_dynamic` bayrağını doldurmalı).

    Dyn_point_frac     : tahmin noktalarının dinamik-maske pikselinden gelen oranı
                         (maskeleme açıksa ~0; kapalıysa model hareketli nesneyi ne kadar 'yeniden kurdu').
    Acc_static_pts     : statik pikselden gelen noktaların statik GT'ye ortalama uzaklığı
    Acc_dynamic_pts    : dinamik pikselden gelen noktaların statik GT'ye uzaklığı (hayalet/iz noktalar;
                         statik GT bu nesneleri içermediğinden büyük olması beklenir)
    """
    name, requires, needs_scale = "dynamic", {"gt_points", "aligned", "point_dynamic"}, True

    def __init__(self, max_points: int = 50000, seed: int = 0):
        self.max_points, self.seed = max_points, seed

    def compute(self, pred: Prediction, scene: Scene) -> dict:
        if pred.point_dynamic is None:
            raise NotApplicable("tahminde point_dynamic yok (adaptör doldurmuyor / sahnede maske yok)")
        if len(pred.points) == 0:
            raise ModelFailure("tahmin nokta bulutu boş")
        dyn = pred.point_dynamic.astype(bool)
        out = {"Dyn_point_frac": float(dyn.mean())}
        surf = points_on_surface(pred, scene)                   # gökyüzü noktalarının GT'si yok
        surf = np.ones(len(dyn), bool) if surf is None else surf
        tree = cKDTree(np.asarray(scene.gt_points, np.float64))
        rng = np.random.default_rng(self.seed)
        for name, sel in (("static", ~dyn & surf), ("dynamic", dyn & surf)):
            p = pred.points[sel]
            if len(p) == 0:
                continue
            if len(p) > self.max_points:
                p = p[rng.choice(len(p), self.max_points, replace=False)]
            out[f"Acc_{name}_pts"] = float(tree.query(p)[0].mean())
        return out
