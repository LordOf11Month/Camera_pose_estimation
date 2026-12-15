"""GPU/Unity olmadan boru hattını denemek için sahte Unity-formatlı veri üretir.
    python tools/make_fake_unity.py data/fake_unity
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def _look_at_unity(pos, target, up=(0, 1, 0)):
    """Unity (sol-elli, y yukarı) kamera c2w: sütunlar = [sağ, yukarı, ileri, konum]."""
    f = np.asarray(target, float) - pos
    f /= np.linalg.norm(f)
    r = np.cross(up, f); r /= np.linalg.norm(r)
    u = np.cross(f, r)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = r, u, f, pos
    return M


def _check_points(c2w, pts, f, size, n=5):
    """Unity'nin Camera.WorldToScreenPoint ile vereceği bilgi: birkaç dünya noktası ve pikseli (sol üst köşeden)."""
    cam = (pts - c2w[:3, 3]) @ c2w[:3, :3]
    z = np.where(cam[:, 2] > 0.1, cam[:, 2], np.inf)
    u, v = size[0] / 2 + f * cam[:, 0] / z, size[1] / 2 - f * cam[:, 1] / z
    ok = np.where(np.isfinite(z) & (u > 0) & (u < size[0]) & (v > 0) & (v < size[1]))[0]
    return [{"world": pts[k].tolist(), "pixel": [float(u[k]), float(v[k])]} for k in ok[::max(1, len(ok) // n)][:n]]


def make(root, scenes=(("plaza_day", "day", "clear"), ("plaza_night", "night", "clear"),
                       ("plaza_rain", "day", "rain")), n_frames=12, size=(96, 64), seed=0):
    root = Path(root)
    rng = np.random.default_rng(seed)
    pts = np.concatenate([rng.uniform(-1, 1, (1000, 3)) * [1.5, 0.5, 1.5] + c
                          for c in ([2, 0.5, 0], [-2, 0.5, 1], [0, 0.5, -2])])
    f = 80.0
    for name, lighting, weather in scenes:
        d = root / name
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / "masks").mkdir(exist_ok=True)
        frames = []
        for i in range(n_frames):
            a = 2 * np.pi * i / n_frames + rng.normal() * 0.05
            pos = np.array([5 * np.cos(a), 1.5 + rng.normal() * 0.1, 5 * np.sin(a)])
            Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(d / f"images/{i:06d}.png")
            m = np.zeros((size[1], size[0]), np.uint8)
            x0 = rng.integers(0, size[0] // 2); m[10:40, x0:x0 + 20] = 255
            Image.fromarray(m).save(d / f"masks/{i:06d}.png")
            c2w = _look_at_unity(pos, (0, 0.5, 0))
            frames.append({"file": f"images/{i:06d}.png", "mask": f"masks/{i:06d}.png", "c2w": c2w.ravel().tolist(),
                           "check_points": _check_points(c2w, pts, f, size)})
        (d / "transforms.json").write_text(json.dumps(
            {"fx": f, "fy": f, "cx": size[0] / 2, "cy": size[1] / 2, "frames": frames}), encoding="utf-8")
        np.save(d / "points.npy", pts)
        (d / "meta.json").write_text(json.dumps({"lighting": lighting, "weather": weather}), encoding="utf-8")
    return root


if __name__ == "__main__":
    print("oluşturuldu:", make(sys.argv[1] if len(sys.argv) > 1 else "data/fake_unity"))
