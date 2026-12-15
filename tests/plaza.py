"""Cevabı tam bilinen küçük sahne (Unity koordinatında ışın izleme) ve ona KUSURSUZ cevap veren sahte VGGT-Omega.
Zemin + duvar + her karede yeri değişen bir küre ('kişi') + gökyüzü."""
import json

import numpy as np
from PIL import Image

from tools.make_fake_unity import _look_at_unity

SKY, PERSON = (140, 180, 235), (220, 40, 40)


def render(root, name="p", n=8, wh=(240, 135), sky=0.0):
    rng, d = np.random.default_rng(0), root / name
    for k in ("images", "masks", "depth"):
        (d / k).mkdir(parents=True, exist_ok=True)
    (w, h), f, frames = wh, .8 * wh[0], []
    u, v = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5)
    for i in range(n):
        a = np.radians(-70 + 140 * i / (n - 1))
        pos = np.array([7 * np.sin(a), 1.6 + .4 * np.sin(3 * i), -7 * np.cos(a) + 3])
        M = _look_at_unity(pos, np.array([0, 1., 4.]))
        D = np.stack([(u - w / 2) / f, -(v - h / 2) / f, np.ones_like(u)], -1) @ M[:3, :3].T
        with np.errstate(all="ignore"):
            tg = np.where(D[..., 1] < -1e-6, -pos[1] / D[..., 1], 1e6)
            tw = np.where(D[..., 2] > 1e-6, (12 - pos[2]) / D[..., 2], 1e6)
        X, G = pos + D * tw[..., None], pos + D * tg[..., None]
        tw = np.where((X[..., 1] < 6) & (abs(X[..., 0]) < 15), tw, np.inf)
        tg = np.where((abs(G[..., 0]) < 15) & (G[..., 2] > -8) & (G[..., 2] <= 12), tg, np.inf)
        oc = pos - np.array([rng.uniform(-2, 2), 1, rng.uniform(2, 6)])
        A, B = (D ** 2).sum(-1), (D * oc).sum(-1)
        q = B * B - A * (oc @ oc - .49)
        ts = np.where(q > 0, (-B - np.sqrt(np.maximum(q, 0))) / A, np.inf)
        z = np.minimum(np.minimum(tg, tw), np.where(ts > 0, ts, np.inf))
        hit, person = np.isfinite(z), (ts == z) & np.isfinite(z)
        P = pos + D * np.where(hit, z, 0)[..., None]
        im = np.stack([90 + 80 * (np.floor(P).sum(-1).astype(int) % 2)] * 3, -1)
        im[~hit], im[person] = SKY, PERSON
        Image.fromarray(im.astype(np.uint8)).save(d / f"images/{i:03d}.png")
        Image.fromarray(person.astype(np.uint8) * 255).save(d / f"masks/{i:03d}.png")
        np.save(d / f"depth/{i:03d}.npy", np.where(hit, z, sky).astype(np.float32))
        frames.append({"file": f"images/{i:03d}.png", "mask": f"masks/{i:03d}.png", "depth": f"depth/{i:03d}.npy",
                       "c2w": M.ravel().tolist()})
    g = np.stack(np.meshgrid(np.arange(-15, 15, .1), np.arange(-8, 12, .1)), -1).reshape(-1, 2)
    b = np.stack(np.meshgrid(np.arange(-15, 15, .1), np.arange(0, 6, .1)), -1).reshape(-1, 2)
    np.save(d / "points.npy", np.r_[np.c_[g[:, 0], 0 * g[:, 0], g[:, 1]], np.c_[b, 0 * b[:, 0] + 12]])
    (d / "transforms.json").write_text(json.dumps({"fx": f, "fy": f, "cx": w / 2, "cy": h / 2, "frames": frames}), encoding="utf-8")
    return root


def perfect_prediction(sc, sky_depth, use_masks=False):
    """Kusursuz model: GT pozlar ve derinlik; gökyüzüne (gerçek ağlar gibi) bir derinlik uydurur."""
    from evalkit.data import Prediction
    from evalkit.models.geometry import unproject_depth_ex
    d = np.stack([np.load(p) for p in sc.gt_depth]).astype(np.float64)
    d = np.where((d > 0) & (d < 900), d, sky_depth)
    dyn = np.stack([sc.load_mask(i) for i in range(len(sc))])
    K = sc.K.copy()
    K[:, :2, 2] -= .5                                       # piksel merkezi: unproject tam sayı piksel kullanır
    im = np.stack([sc.load_image(i) for i in range(len(sc))])
    if use_masks:
        d = np.where(dyn, 0, d)
    p, c, l, dy, src = unproject_depth_ex(d, K, sc.gt_poses, 1, None, im, None, dyn)
    h, w = d.shape[1:]
    return Prediction(sc.gt_poses.copy(), p, c, l, depth=d.astype(np.float32), point_dynamic=dy, point_src=src,
                      pixel_map=np.tile([1 / w, 0, 1 / h, 0], (len(sc), 1)))
