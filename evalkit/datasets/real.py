"""Gerçek sahneler. İsteğe bağlı olarak COLMAP çıktısı 'sözde GT' (pseudo-GT) poz olarak kullanılır.

    root/<sahne>/
        images/*.jpg|png
        sparse/0/{cameras,images}.txt   (opsiyonel, COLMAP TEXT formatı)
        meta.json                       (opsiyonel)

COLMAP binary ise önce çevir:
    colmap model_converter --input_path sparse/0 --output_path sparse/0 --output_type TXT

COLMAP varsa sadece COLMAP'in kaydedebildiği kareler kullanılır (GT'si eksik kare kalmasın diye).
EXIF: COLMAP yoksa yan duran telefon fotoğrafları dik çevrilir. COLMAP varsa ÇEVRİLMEZ, çünkü pozlar dosyadaki yan
görüntüye göredir (uyarı verilir); en iyisi fotoğrafları önce çevirip COLMAP'i yeniden çalıştırmaktır.
COLMAP nokta bulutu seyrek olduğu için gt_points olarak KULLANILMAZ (Chamfer anlamsız olur).
"""
import json
import re
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

from ..data import Scene
from ..data.conventions import colmap_to_c2w
from ..data.scene import exif_op, is_sideways
from ..registry import register
from .base import Dataset

_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def _intrinsics(model: str, p: list) -> np.ndarray:
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        fx = fy = p[0]; cx, cy = p[1], p[2]
    elif model in ("PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE"):
        fx, fy, cx, cy = p[:4]
    else:
        raise NotImplementedError(f"COLMAP kamera modeli desteklenmiyor: {model}")
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def natural_key(s: str):
    """'img2' < 'img10' (doğal sıra). Sayı olmayan kısımlar küçük harfe çevrilir."""
    parts = re.split(r"(\d+)", s.lower())
    return [int(p) if i % 2 else p for i, p in enumerate(parts)]


def read_colmap_text(sparse_dir: Path):
    """-> {görüntü_adı: (c2w 4x4, K 3x3)}. Ad, COLMAP'te kayıtlı göreli yoldur (alt klasör ve boşluk olabilir)."""
    cams = {}
    for line in (sparse_dir / "cameras.txt").read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        t = line.split()
        cams[int(t[0])] = _intrinsics(t[1], [float(x) for x in t[4:]])

    out = {}
    lines = [l for l in (sparse_dir / "images.txt").read_text(encoding="utf-8-sig").splitlines() if not l.startswith("#")]
    for line in lines[0::2]:  # çift satırlı format: başlık satırı + 2D nokta satırı (boş olabilir)
        t = line.split()
        if len(t) < 10:
            continue
        q = [float(x) for x in t[1:5]]
        tv = [float(x) for x in t[5:8]]
        # dosya adı boşluk içerebilir: 9. alandan satır sonuna kadar
        name = line.split(None, 9)[9].strip().replace("\\", "/")
        out[name] = (colmap_to_c2w(q, tv), cams[int(t[8])])
    return out


def _match_colmap(rel_paths: list, col: dict) -> dict:
    """rel_paths: images/ altındaki göreli (posix) yollar. -> {rel_path: colmap_adı}.
    Önce tam yol / 'images/' öneki, sonra yalnız dosya adı. Bir COLMAP pozu EN ÇOK bir fotoğrafa verilir: aynı adlı
    iki fotoğraf (cam1/0001.jpg, cam2/0001.jpg) tek kayda denk geliyorsa ikisi de atlanır ve uyarılır."""
    matched = {}
    for rp in rel_paths:
        for cand in (rp, "images/" + rp):
            if cand in col:
                matched[rp] = cand
                break
    free = [n for n in col if n not in set(matched.values())]
    by_base, claims = {}, {}
    for n in free:
        by_base.setdefault(n.rsplit("/", 1)[-1], []).append(n)
    for rp in rel_paths:
        if rp in matched:
            continue
        base = by_base.get(rp.rsplit("/", 1)[-1], [])
        alt = [n for n in base if n.endswith("/" + rp)]          # COLMAP adı daha uzun bir yol içeriyorsa
        cands = alt if len(alt) == 1 else base
        if len(cands) == 1:
            claims.setdefault(cands[0], []).append(rp)
    for n, rps in claims.items():
        if len(rps) == 1:
            matched[rps[0]] = n
        else:
            warnings.warn(f"COLMAP kaydı '{n}' birden çok fotoğrafla eşleşiyor, hiçbiri kullanılmadı: {rps}")
    return matched


@register("dataset", "real_scene")
class RealSceneDataset(Dataset):
    def __init__(self, root, use_colmap: bool = True):
        self.root, self.use_colmap = Path(root), use_colmap

    def scenes(self) -> list:
        return sorted((p.name for p in self.root.iterdir() if (p / "images").is_dir()), key=natural_key)

    def load(self, name: str) -> Scene:
        d = self.root / name
        img_dir = d / "images"
        rels = sorted((p.relative_to(img_dir).as_posix() for p in img_dir.rglob("*")
                       if p.is_file() and p.suffix.lower() in _IMG_EXT), key=natural_key)   # 1,2,10 (1,10,2 değil)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8-sig")) if (d / "meta.json").exists() else {}

        sparse = d / "sparse" / "0"
        col, matched = None, {}
        if self.use_colmap and (sparse / "images.txt").exists():
            col = read_colmap_text(sparse)
            matched = _match_colmap(rels, col)
            rels = [r for r in rels if r in matched]
            if not rels:
                raise RuntimeError(f"{name}: COLMAP kayıtlarıyla eşleşen görüntü yok")
        elif self.use_colmap and (sparse / "images.bin").exists():
            warnings.warn(f"{name}: COLMAP sonucu ikili (.bin) biçimde, OKUNMADI: sahne GT'siz sayılıyor. Çevirin: colmap "
                          f"model_converter --input_path {sparse} --output_path {sparse} --output_type TXT")
        files = [img_dir / r for r in rels]
        masks = self._find_masks(d / "masks", rels)

        if col is not None:
            c2w = np.stack([col[matched[r]][0] for r in rels])
            K = np.stack([col[matched[r]][1] for r in rels])
            meta = dict(meta, gt_source="colmap")
            if len(col) > len(rels):
                warnings.warn(f"{name}: COLMAP'teki {len(col) - len(rels)} kaydın fotoğrafı bulunamadı")
            n_side = 0
            for p in files:
                with Image.open(p) as im:
                    n_side += exif_op(im) is not None
            if n_side:
                warnings.warn(f"{name}: {n_side} fotoğraf yan ya da ters kaydedilmiş (EXIF). COLMAP pozları bu haline göre "
                              "olduğundan çevrilmedi ve modele böyle gidiyor: fotoğrafları çevirip COLMAP'i yeniden çalıştırın")
            return Scene(name, files, K, gt_poses=c2w, dynamic_masks=masks, meta=meta)

        # GT yok: K için kaba tahmin (VGGT/MUSt3R K istemez; sadece Scene'in tutarlılığı için)
        K = np.zeros((len(files), 3, 3))
        for i, p in enumerate(files):
            with Image.open(p) as im:
                w, h = im.size[::-1] if is_sideways(im) else im.size
            f = 1.2 * max(w, h)
            K[i] = [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]
        return Scene(name, files, K, dynamic_masks=masks, meta=dict(meta, K_is_guess=True), apply_exif=True)

    @staticmethod
    def _find_masks(mask_dir: Path, rels: list):
        """İsteğe bağlı masks/<aynı göreli yol>.png (0 olmayan = dinamik). Hepsi yoksa None."""
        if not mask_dir.is_dir():
            return None
        out = []
        for r in rels:
            base = r[:len(r) - len(Path(r).suffix)]              # with_suffix kullanma: "12.30.15.jpg" adında ".15"i de atar
            cands = [mask_dir / (base + e) for e in (".png", ".jpg", ".jpeg", ".bmp")]
            hit = next((c for c in cands if c.exists()), None)
            out.append(hit)
        return out if any(m is not None for m in out) else None
