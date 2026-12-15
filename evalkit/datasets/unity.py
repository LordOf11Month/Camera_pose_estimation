"""Unity sentetik veri seti.

!!! FORMAT VARSAYIMI — Unity export script'inize göre uyarlayın !!!
Aşağıdaki düzeni varsaydım (NeRF 'transforms.json' stiline yakın). Ekip arkadaşınızın export
formatı farklıysa SADECE `load()` içindeki okuma kısmını değiştirmeniz yeterli; geri kalan her şey
`Scene` üzerinden çalışır.

    root/<sahne>/
        transforms.json
        images/000000.png ...
        masks/000000.png ...     (opsiyonel; 0 olmayan piksel = dinamik nesne)
        points.npy               (opsiyonel; GT statik nokta bulutu [M,3], Unity dünya koordinatı)
        meta.json                (opsiyonel; {"lighting": "night", "weather": "rain", "crowd": "high"})

    transforms.json:
        {"fx":..., "fy":..., "cx":..., "cy":...,            # piksel (kare başına da verilebilir)
         "far": 1000,                                       # opsiyonel: kameranın uzak düzlemi (varsayılan 1000 m)
         "frames": [{"file": "images/000000.png",
                     "mask": "masks/000000.png",             # opsiyonel
                     "depth": "depth/000000.npy",            # opsiyonel: [H,W] float32, metre, kameranın baktığı
                                                             # yönde (z) ölçülür, ilk satır ÜST; gökyüzü = 0
                     "c2w": [16 sayı, satır-öncelikli],      # Unity transform.localToWorldMatrix
                     "check_points": [{"world": [x,y,z],     # ÖNERİLİR: ~5 bilinen dünya noktası (Unity koordinatı) ve
                                       "pixel": [u,v]}]}]}   # görüntüdeki pikseli (sol üst köşeden); çekim hatalarını yakalar

Unity (sol-elli, y yukarı) -> OpenCV (sağ-elli, y aşağı) dönüşümü `conventions.py` içinde.
"""
import json
import warnings
from pathlib import Path

import numpy as np

from ..data import DataError, Scene
from ..data.conventions import UNITY_POINT_FLIP, unity_matrix_problems, unity_to_opencv_c2w
from ..registry import register
from .base import Dataset


@register("dataset", "unity_synthetic")
class UnitySyntheticDataset(Dataset):
    def __init__(self, root):
        self.root = Path(root)

    def scenes(self) -> list:
        return sorted(p.name for p in self.root.iterdir() if (p / "transforms.json").exists())

    def load(self, name: str) -> Scene:
        d = self.root / name
        tf = json.loads((d / "transforms.json").read_text(encoding="utf-8-sig"))      # -sig: BOM'lu dosya da okunur
        frames = tf["frames"]
        path = lambda p: d / str(p).replace("\\", "/")              # Windows'ta yazılmış yol Linux'ta (Kaggle) da çalışsın

        image_paths = [path(f["file"]) for f in frames]
        masks = [path(f["mask"]) if f.get("mask") else None for f in frames]
        has_masks = any(m is not None for m in masks)
        depths = [path(f["depth"]) if f.get("depth") else None for f in frames]   # opsiyonel .npy (metre)
        has_depth = all(x is not None for x in depths)
        n_missing = sum(x is None for x in depths)
        if 0 < n_missing < len(depths):
            warnings.warn(f"{name}: {n_missing}/{len(depths)} karede derinlik yok; GT derinlik bu sahnede hiç kullanılmıyor")

        K = np.zeros((len(frames), 3, 3))
        for i, f in enumerate(frames):
            g = lambda k: f.get(k, tf.get(k))
            bad = [k for k in ("fx", "fy", "cx", "cy") if not isinstance(g(k), (int, float))]
            if bad:
                raise DataError(f"{name}: kare {i}: {bad} eksik ya da sayı değil")
            K[i] = [[g("fx"), 0, g("cx")], [0, g("fy"), g("cy")], [0, 0, 1]]

        raw = [np.ravel(f["c2w"]).tolist() for f in frames]
        n = {len(m) for m in raw}
        if n != {16}:
            raise DataError(f"{name}: c2w 16 sayı olmalı, {sorted(n)} bulundu. Türkçe Windows'ta C# ondalığı virgülle yazar "
                            "(1,5 iki sayı olur): ToString(CultureInfo.InvariantCulture) kullanın")
        problems = unity_matrix_problems(raw)              # sessizce düzeltmek yerine dur: yanlış poz tüm sonuçları bozar
        if problems:
            raise DataError(f"{name}: " + "; ".join(problems))
        c2w = unity_to_opencv_c2w(raw)

        pts = None
        if (d / "points.npy").exists():
            pts = np.load(d / "points.npy").astype(np.float64)
            if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
                raise DataError(f"{name}: points.npy [M,3] ve sonlu olmalı, şekli {pts.shape}")
            pts = pts * UNITY_POINT_FLIP

        meta = {}
        if (d / "meta.json").exists():
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8-sig"))

        return Scene(
            name=name,
            image_paths=image_paths,
            K=K,
            gt_poses=c2w,
            gt_points=pts,
            dynamic_masks=masks if has_masks else None,
            gt_depth=depths if has_depth else None,
            meta=meta,
            max_depth=0.99 * float(tf.get("far", 1000.0)),
        )
