from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np


def pad_stack(maps, fill=-1.0) -> np.ndarray:
    """Farklı boyutlu [H,W] haritaları sağ/alt dolguyla [N,H,W] yapar. Sol üst köşe sabit kalır: pixel_map geçerli kalır.
    Derinlikte dolgu -1'dir ("karenin dışı"); 0 olan geçersiz piksellerle karışmaz."""
    H, W = max(m.shape[0] for m in maps), max(m.shape[1] for m in maps)
    out = np.full((len(maps), H, W), fill, dtype=maps[0].dtype)
    for i, m in enumerate(maps):
        out[i, :m.shape[0], :m.shape[1]] = m
    return out


@dataclass
class Prediction:
    """Model çıktısı — bizim gösterimimizde (c2w, OpenCV, 4x4 float64)."""

    poses: np.ndarray                               # [N,4,4]
    points: np.ndarray                              # [M,3]
    confidence: np.ndarray                          # [M]
    colors: Optional[np.ndarray] = None             # [M,3] uint8
    K: Optional[np.ndarray] = None                  # [N,3,3] (modelin girdi çözünürlüğünde)
    timing: dict = field(default_factory=dict)      # inference_s, peak_mem_mb ...
    info: dict = field(default_factory=dict)        # serbest, JSON'lanabilir notlar

    # Grup çıkarımı için (GroupFrames -> StitchGroups); normalde None
    frame_idx: Optional[np.ndarray] = None          # [N] her pozun sahnedeki kare indeksi
    pose_group: Optional[np.ndarray] = None         # [N]
    point_group: Optional[np.ndarray] = None        # [M]

    # İsteğe bağlı ek çıktılar
    # [N,H,W] modelin derinliği (modelin kendi ölçeğinde). 0 = geçersiz/maskeli, negatif = karenin dışı (boyut eşitleme dolgusu)
    depth: Optional[np.ndarray] = None
    point_dynamic: Optional[np.ndarray] = None      # [M] bool: nokta dinamik-maske pikselinden mi geldi

    pixel_map: Optional[np.ndarray] = None          # [N,4] model pikseli -> orijinal karedeki oran (models/pixelmap.py)

    point_src: Optional[np.ndarray] = None          # [M] uint32: noktanın geldiği derinlik pikseli, kare·H·W + v·W + u

    _ARRAYS = ("poses", "points", "confidence", "colors", "K",
               "frame_idx", "pose_group", "point_group", "depth", "point_dynamic", "pixel_map", "point_src")

    # ------------------------------------------------------------------ doğrulama
    def check(self, n_frames: Optional[int] = None) -> "Prediction":
        p = self
        assert p.poses.ndim == 3 and p.poses.shape[1:] == (4, 4), f"poses şekli {p.poses.shape}"
        assert p.points.ndim == 2 and p.points.shape[1] == 3, f"points şekli {p.points.shape}"
        assert p.confidence.shape == (len(p.points),), "confidence uzunluğu points ile aynı olmalı"
        if p.colors is not None:
            assert p.colors.shape == p.points.shape, "colors şekli points ile aynı olmalı"
        if n_frames is not None and p.pose_group is None:
            assert len(p.poses) == n_frames, f"{len(p.poses)} poz var, sahnede {n_frames} kare var"
        assert np.isfinite(p.poses).all(), "poses içinde NaN/Inf var"
        R = p.poses[:, :3, :3]
        assert (np.allclose(R @ np.swapaxes(R, 1, 2), np.eye(3), atol=1e-2) and (np.linalg.det(R) > 0).all()
                and np.allclose(p.poses[:, 3], [0, 0, 0, 1], atol=1e-6)), (
            "poses geçerli kamera pozu değil (3x3 kısım dönme matrisi, alt satır 0 0 0 1 olmalı)")
        if p.pixel_map is not None:
            assert p.pixel_map.shape == (len(p.poses), 4), f"pixel_map şekli {p.pixel_map.shape}"
        assert np.isfinite(p.points).all(), "points içinde NaN/Inf var"
        assert np.isfinite(p.confidence).all(), "confidence içinde NaN/Inf var"
        if p.point_dynamic is not None:
            assert p.point_dynamic.shape == (len(p.points),), "point_dynamic uzunluğu points ile aynı olmalı"
        if p.point_src is not None:
            assert p.point_src.shape == (len(p.points),), "point_src uzunluğu points ile aynı olmalı"
            assert p.depth is not None and (not len(p.point_src) or p.point_src.max() < p.depth.size), "point_src depth ızgarasının dışında"
        return p

    # ------------------------------------------------------------------ yardımcılar
    def select_points(self, mask: np.ndarray) -> "Prediction":
        return replace(
            self,
            points=self.points[mask],
            confidence=self.confidence[mask],
            colors=None if self.colors is None else self.colors[mask],
            point_group=None if self.point_group is None else self.point_group[mask],
            point_dynamic=None if self.point_dynamic is None else self.point_dynamic[mask],
            point_src=None if self.point_src is None else self.point_src[mask],
        )

    @staticmethod
    def concat(parts: list, frame_idxs: list) -> "Prediction":
        """Grup başına yapılmış tahminleri tek Prediction'da birleştirir (henüz hizalanmamış)."""
        def cat(name):
            xs = [getattr(p, name) for p in parts]
            return None if any(x is None for x in xs) else np.concatenate(xs)

        depth = src = None
        if all(p.depth is not None for p in parts):          # grupların boyutu farklıysa sağ/alt dolguyla eşitle
            depth = pad_stack([d for p in parts for d in p.depth])
            H, W = depth.shape[1:]
            if all(p.point_src is not None for p in parts):
                src, k0 = [], 0
                for p in parts:
                    h, w = p.depth.shape[1:]
                    k, v, u = p.point_src // (h * w), p.point_src // w % h, p.point_src % w
                    src.append(((k.astype(np.int64) + k0) * H * W + v * W + u).astype(np.uint32))
                    k0 += len(p.depth)
                src = np.concatenate(src)
        pixel_map = cat("pixel_map") if depth is not None else None
        # fotoğraf başına notlar kaybolmasın: ilk grubun bilgisi + tüm grupların listesi
        info = dict(parts[0].info, groups=[dict(p.info) for p in parts]) if any(p.info for p in parts) else {}
        timing = {}                                  # süreler/bellek gruplar üzerinden: süre toplanır, bellek max
        for p in parts:
            for k, v in p.timing.items():
                if isinstance(v, (int, float)):
                    timing[k] = max(timing.get(k, v), v) if k.endswith("_mb") else timing.get(k, 0) + v
        return Prediction(
            timing=timing,
            info=info,
            depth=depth,
            pixel_map=pixel_map,
            point_src=src,
            point_dynamic=cat("point_dynamic"),
            poses=np.concatenate([p.poses for p in parts]),
            points=np.concatenate([p.points for p in parts]),
            confidence=np.concatenate([p.confidence for p in parts]),
            colors=cat("colors"),
            K=cat("K"),
            frame_idx=np.concatenate([np.asarray(f) for f in frame_idxs]),
            pose_group=np.concatenate([np.full(len(p.poses), g) for g, p in enumerate(parts)]),
            point_group=np.concatenate([np.full(len(p.points), g) for g, p in enumerate(parts)]),
        )

    # ------------------------------------------------------------------ disk
    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: getattr(self, k) for k in self._ARRAYS if getattr(self, k) is not None}
        arrays["poses"] = arrays["poses"].astype(np.float64)
        arrays["points"] = arrays["points"].astype(np.float32)
        arrays["confidence"] = arrays["confidence"].astype(np.float32)
        arrays["_timing"] = np.array(json.dumps(self.timing))
        arrays["_info"] = np.array(json.dumps(self.info))
        tmp = path.with_name(path.name + ".tmp.npz")         # yarıda kesilirse eski dosya bozulmasın
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)

    @staticmethod
    def load(path) -> "Prediction":
        with np.load(path, allow_pickle=False) as z:          # kapat: Windows'ta açık dosya üzerine yazılamaz
            kw = {k: z[k] for k in Prediction._ARRAYS if k in z.files}
            return Prediction(
                **kw,
                timing=json.loads(str(z["_timing"])),
                info=json.loads(str(z["_info"])),
            )
