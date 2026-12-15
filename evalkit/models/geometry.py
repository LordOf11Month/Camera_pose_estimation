"""Derinlik haritası -> dünya koordinatlı nokta bulutu (saf numpy)."""
import numpy as np


def unproject_depth_ex(depth, K, c2w, stride=1, conf=None, colors=None, valid=None, dyn=None):
    """depth [S,H,W], K [S,3,3], c2w [S,4,4] -> points [M,3], conf [M], colors [M,3]|None, dyn [M] bool|None, src [M] uint32.
    src: noktanın geldiği piksel (Prediction.point_src).

    Pikseller `stride` adımla örneklenir. depth<=0, NaN/Inf, confidence'ı sonlu olmayan ve
    `valid` (False = at, ör. maskelenmiş dinamik bölge) olan pikseller atılır.
    `dyn` [S,H,W] bool verilirse her noktaya kaynağının dinamik olup olmadığı bayrak olarak eklenir.
    """
    S, H, W = depth.shape
    vs, us = np.mgrid[0:H:stride, 0:W:stride]
    us, vs = us.ravel().astype(np.float64), vs.ravel().astype(np.float64)
    P, C, L, D, I = [], [], [], [], []
    flat = (vs * W + us).astype(np.int64)
    sub = lambda a, i: a[i, 0:H:stride, 0:W:stride].ravel()
    for i in range(S):
        d = sub(depth, i).astype(np.float64)
        ok = np.isfinite(d) & (d > 0)
        if conf is not None:
            ok &= np.isfinite(sub(conf, i))
        if valid is not None:
            ok &= sub(valid, i).astype(bool)
        fx, fy, cx, cy = K[i, 0, 0], K[i, 1, 1], K[i, 0, 2], K[i, 1, 2]
        x = (us[ok] - cx) / fx * d[ok]
        y = (vs[ok] - cy) / fy * d[ok]
        cam = np.stack([x, y, d[ok]], axis=1)
        I.append((flat[ok] + i * H * W).astype(np.uint32))
        P.append((cam @ c2w[i, :3, :3].T + c2w[i, :3, 3]).astype(np.float32))
        C.append(np.ones(ok.sum(), np.float32) if conf is None else sub(conf, i)[ok].astype(np.float32))
        if colors is not None:
            L.append(colors[i, 0:H:stride, 0:W:stride].reshape(-1, 3)[ok])
        if dyn is not None:
            D.append(sub(dyn, i)[ok].astype(bool))
    return (np.concatenate(P), np.concatenate(C),
            np.concatenate(L) if colors is not None else None,
            np.concatenate(D) if dyn is not None else None, np.concatenate(I))


def unproject_depth(depth, K, c2w, stride=1, conf=None, colors=None, valid=None):
    """Eski API: (points, conf, colors)."""
    return unproject_depth_ex(depth, K, c2w, stride, conf, colors, valid)[:3]


def flatten_pointmaps(pointmaps, conf=None, colors=None, valid=None, dyn=None, stride=1):
    """Fotoğraf başına nokta haritaları -> tek nokta bulutu (MUSt3R gibi noktayı doğrudan veren modeller için).

    pointmaps: N adet [H,W,3] dünya koordinatı; conf/valid/dyn: N adet [H,W]; colors: N adet [H,W,3]. Boyutlar fotoğraftan
    fotoğrafa değişebilir. `valid`=False ve NaN/Inf atılır.
    -> points [M,3], conf [M], colors [M,3]|None, dyn [M]|None, src [M] (ortak boyuta dolgulanmış ızgarada piksel no)."""
    P, C, L, D, I = [], [], [], [], []
    H, W = max(np.shape(p)[0] for p in pointmaps), max(np.shape(p)[1] for p in pointmaps)
    for i, pm in enumerate(pointmaps):
        s = lambda a: np.asarray(a)[::stride, ::stride]
        p = s(pm)
        c = np.ones(p.shape[:2], np.float32) if conf is None else s(conf[i])
        ok = np.isfinite(p).all(-1) & np.isfinite(c)
        if valid is not None:
            ok &= s(valid[i]).astype(bool)
        h, w = np.shape(pm)[:2]
        I.append((i * H * W + s(np.arange(h)[:, None] * W + np.arange(w)[None, :])[ok]).astype(np.uint32))
        P.append(p[ok].astype(np.float32))
        C.append(c[ok].astype(np.float32))
        if colors is not None:
            L.append(s(colors[i])[ok])
        if dyn is not None:
            D.append(s(dyn[i])[ok].astype(bool))
    return (np.concatenate(P), np.concatenate(C),
            np.concatenate(L) if colors is not None else None, np.concatenate(D) if dyn is not None else None,
            np.concatenate(I))
