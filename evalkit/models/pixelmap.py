"""Maske / dolgu / kırpma hizası — MODELDEN BAĞIMSIZ.

Her modelin yükleyicisi fotoğrafı kendine göre kırpar, boyutlandırır, dolgular (VGGT-Omega farklı boyutlarda beyaz kenar
ekler, MUSt3R ortadan kırpar). Bu kuralları model model yeniden yazmak yerine yükleyicinin KENDİSİNE üç sonda görüntüsü
verilir ve ne yaptığı çıktıdan okunur:

    black, white : düz siyah / düz beyaz. İkisinin AYNI çıktığı yer yükleyicinin eklediği dolgudur.
    mask         : R = x rampası, G = y rampası, B = dinamik maske. Maskenin modelin ızgarasındaki yerini ve her model
                   pikselinin orijinal karedeki konumunu (pixel_map) verir.

Yükleyici piksel değerlerini normalize edebilir (kanal başına doğrusal); RGB sırasını koruduğu varsayılır.
Yalnız numpy + PIL: aynı dosya MUSt3R ortamındaki export betiğinde de kullanılır.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

KINDS = ("black", "white", "mask")
_DYN_MIN = 0.25     # küçültmede kişi kenarı arka planla karışır: pikselin dörtte biri kişiyse dinamik say


@dataclass
class PixelMap:
    pad: list                       # N adet bool [H,W]: yükleyicinin eklediği dolgu (nokta üretmemeli)
    dyn: Optional[list]             # N adet bool [H,W]: dinamik nesne (sahnede maske yoksa None)
    to_input: np.ndarray            # [N,4] (ax,bx,ay,by): model pikseli u -> orijinal karedeki oran ax·(u+0.5)+bx


def write_probes(scene, out_dir) -> dict:
    """Sonda görüntülerini out_dir/{black,white,mask}/000000.png ... olarak yazar -> {tür: yol listesi}."""
    out_dir = Path(out_dir)
    paths = {k: [] for k in KINDS}
    for k in KINDS:
        (out_dir / k).mkdir(parents=True, exist_ok=True)
    for i in range(len(scene)):
        w, h = scene.current_size(i)
        probe = np.zeros((h, w, 3), np.uint8)
        probe[..., 0] = np.round(255 * (np.arange(w) + 0.5) / w)[None, :]
        probe[..., 1] = np.round(255 * (np.arange(h) + 0.5) / h)[:, None]
        m = scene.load_mask(i, size=(w, h))
        if m is not None:
            probe[..., 2] = np.where(m, 255, 0)
        for k, a in (("black", np.zeros_like(probe)), ("white", np.full_like(probe, 255)), ("mask", probe)):
            p = out_dir / k / f"{i:06d}.png"
            Image.fromarray(a).save(p, compress_level=1)
            paths[k].append(p)
    return paths


def _fit_axis(vals: np.ndarray, content: np.ndarray, axis: int):
    """Rampa değerlerinden (0..1) doğrusal eşleme: oran = a·(u+0.5) + b. Yeniden örnekleme kenarları dışarıda tutulur."""
    v = np.where(content, vals, np.nan)
    has = content.any(axis=axis)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        line = np.nanmedian(v, axis=axis)
    u = np.where(has)[0]
    cut = int(0.08 * len(u)) if len(u) >= 12 else 0
    u = u[cut:len(u) - cut]
    if len(u) < 2:
        return 1.0 / len(line), 0.0, 0.0
    a, b = np.polyfit(u + 0.5, line[u], 1)
    return float(a), float(b), float(np.abs(a * (u + 0.5) + b - line[u]).max())


def read_probes(black, white, mask, has_masks: bool) -> PixelMap:
    """Yükleyicinin üç sonda için verdiği çıktılar (her biri N adet [3,H,W]) -> PixelMap."""
    pads, dyns, maps = [], [], []
    for i, (k, w, m) in enumerate(zip(black, white, mask)):
        k, w, m = (np.asarray(x, dtype=np.float32) for x in (k, w, m))
        if not (k.shape == w.shape == m.shape and k.ndim == 3 and k.shape[0] == 3):
            raise ValueError(f"yükleyici [3,H,W] döndürmeli, sonda şekilleri: {k.shape} {w.shape} {m.shape}")
        rng = np.abs(w - k).reshape(3, -1).max(1)[:, None, None]
        if (rng <= 0).any():
            raise ValueError("yükleyici siyah ve beyaz görüntüyü ayırt etmiyor: maske hizası bulunamadı")
        pad = (np.abs(w - k) < 0.5 * rng).any(0)
        v = (m - k) / np.where(np.abs(w - k) < 0.5 * rng, np.inf, w - k)      # 0..1; dolguda 0
        ax, bx, ex = _fit_axis(v[0], ~pad, axis=0)
        ay, by, ey = _fit_axis(v[1], ~pad, axis=1)
        if ax <= 0 or ay <= 0 or max(ex, ey) > 0.03:
            warnings.warn(f"kare {i}: yükleyici görüntüyü döndürüyor/çeviriyor ya da kanal sırasını değiştiriyor olabilir; "
                          "GT derinlik hizası güvenilir değil")
        pads.append(pad)
        dyns.append((v[2] > _DYN_MIN) & ~pad)
        maps.append((ax, bx, ay, by))
    return PixelMap(pads, dyns if has_masks else None, np.array(maps, np.float64))


def probe_loader(loader, scene, tmp_dir) -> PixelMap:
    """loader(yol listesi) -> N adet [3,H,W] (tensor ya da numpy). Fotoğraflarla AYNI çağrı ve ayarlar kullanılmalıdır."""
    paths = write_probes(scene, tmp_dir)
    out = {k: [np.asarray(x) for x in loader([str(p) for p in paths[k]])] for k in KINDS}
    return read_probes(out["black"], out["white"], out["mask"], bool(scene.dynamic_masks))
