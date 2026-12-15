from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageOps


class DataError(RuntimeError):
    """Girdi verisi bozuk/eksik (fotoğraf, maske, derinlik). Modelin başarısızlığı SAYILMAZ, ceza almaz."""


_ORIENT = 0x0112
_T = Image.Transpose
# EXIF yön kodu -> dosyadaki görüntüyü dik hale getiren işlem (ImageOps.exif_transpose ile aynı)
_EXIF_OPS = {2: _T.FLIP_LEFT_RIGHT, 3: _T.ROTATE_180, 4: _T.FLIP_TOP_BOTTOM,
             5: _T.TRANSPOSE, 6: _T.ROTATE_270, 7: _T.TRANSVERSE, 8: _T.ROTATE_90}


def exif_op(im):
    """Görüntünün dik durması için gereken işlem; gerekmiyorsa None."""
    return _EXIF_OPS.get(im.getexif().get(_ORIENT))


def is_sideways(im) -> bool:
    """EXIF'e göre 90° çevrilmesi gereken (genişlik/yükseklik yer değiştiren) görüntü mü?"""
    return im.getexif().get(_ORIENT) in (5, 6, 7, 8)


@contextmanager
def _reading(path):
    try:
        yield
    except DataError:
        raise
    except Exception as e:
        raise DataError(f"okunamadı: {path} ({type(e).__name__}: {e})") from e


@dataclass
class Scene:
    """Bir sahnenin girdi verisi + (varsa) gerçek değerler (GT).

    Görüntüler RAM'e toplu yüklenmez: `load_image(i)` ihtiyaç anında okur ve
    ön işleme adımlarının (resize, maske) ayarlarını o anda uygular.
    """

    name: str
    image_paths: list
    K: np.ndarray                                   # [N,3,3] piksel cinsinden
    gt_poses: Optional[np.ndarray] = None           # [N,4,4] c2w, OpenCV
    gt_points: Optional[np.ndarray] = None          # [M,3] dünya koordinatı
    dynamic_masks: Optional[list] = None            # N adet yol (veya None); !=0 -> dinamik
    gt_depth: Optional[list] = None                 # N adet .npy yolu (veya None); metre, orijinal çözünürlük
    meta: dict = field(default_factory=dict)        # aydinlatma / hava / kalabalik ...

    # --- ön işleme adımlarının doldurduğu alanlar ---
    long_side: Optional[int] = None                 # Resize
    use_masks: bool = False                         # MaskDynamic
    mask_fill: int = 0
    groups: Optional[list] = None                   # GroupFrames: kare indeks listeleri

    # Telefon fotoğrafları yan kaydedilip EXIF ile "çevir" diye işaretlenir. True: görüntü dik hale getirilir.
    apply_exif: bool = False
    # GT derinlikte bu değerden uzağı "yüzey yok" (gökyüzü) sayılır. Unity uzak düzlemi genelde 1000 m'dir.
    max_depth: float = 990.0

    def __len__(self) -> int:
        return len(self.image_paths)

    # ------------------------------------------------------------------ görüntü
    def original_size(self, i: int) -> tuple:
        """(genişlik, yükseklik) — dosyanın sadece başlığını okur."""
        with _reading(self.image_paths[i]), Image.open(self.image_paths[i]) as im:
            w, h = im.size
            return (h, w) if self.apply_exif and is_sideways(im) else (w, h)

    def current_size(self, i: int) -> tuple:
        """Resize sonrası (varsa) (genişlik, yükseklik) — `load_image(i)` ile aynı boyut."""
        w, h = self.original_size(i)
        return (w, h) if self.long_side is None else self._target_size(w, h)

    def _target_size(self, w: int, h: int) -> tuple:
        s = self.long_side / max(w, h)
        return max(1, round(w * s)), max(1, round(h * s))

    def load_mask(self, i: int, size: Optional[tuple] = None):
        if not self.dynamic_masks or self.dynamic_masks[i] is None:
            return None
        with _reading(self.dynamic_masks[i]), Image.open(self.dynamic_masks[i]) as m:
            m = self._orient_mask(i, m).convert("L")
            if size is not None and m.size != size:
                m = m.resize(size, Image.NEAREST)
            return np.asarray(m) > 0

    def _orient_mask(self, i: int, m):
        """Maskeyi dik çevrilmiş fotoğrafla aynı yöne getirir.

        Maske dosyadaki (çevrilmemiş) görüntüye göre de, zaten dik görüntüye göre de çizilmiş olabilir. 90°'de boyut bunu
        söyler. 180°, ayna ve kare fotoğrafta söylemez: dosyadaki görüntüye göre çizildiği varsayılır."""
        up = self.original_size(i)
        tall = lambda wh: (wh[0] > wh[1]) - (wh[0] < wh[1])            # yatay 1, kare 0, dikey -1
        op = None
        if self.apply_exif:
            with Image.open(self.image_paths[i]) as im:
                op = exif_op(im)
                if op is not None and is_sideways(im) and tall(up) and tall(m.size) == tall(up):
                    op = None                                          # maske zaten dik
        if op is not None:
            m = m.transpose(op)
        if tall(m.size) * tall(up) < 0:
            raise DataError(f"maske {m.size} ile fotoğraf {up} yan yana uymuyor (genişlik/yükseklik ters): {self.dynamic_masks[i]}")
        return m

    # ------------------------------------------------------------------ kimlik
    def data_id(self) -> str:
        """Fotoğraf ve maske dosyalarının özeti. Aynı klasöre yeni veri konursa değişir; eski tahmin böylece fark edilir.
        Hız için her dosyanın boyutu ile başından ve sonundan 64 KB okunur. Yollar değil yalnız dosya adları girer."""
        h = hashlib.sha256(f"{len(self)}|{self.apply_exif}".encode())
        for p in [*self.image_paths, *(m for m in self.dynamic_masks or [] if m is not None)]:
            with _reading(p), open(p, "rb") as f:
                n = os.fstat(f.fileno()).st_size
                h.update(f"|{Path(p).name}|{n}|".encode() + f.read(65536))
                if n > 65536:
                    f.seek(max(65536, n - 65536))
                    h.update(f.read(65536))
        return h.hexdigest()[:16]

    def load_image(self, i: int) -> np.ndarray:
        """uint8 [H,W,3]. Resize ve (açıksa) dinamik maskeleme uygulanmış halde."""
        with _reading(self.image_paths[i]), Image.open(self.image_paths[i]) as im:
            im = (ImageOps.exif_transpose(im) if self.apply_exif else im).convert("RGB")
            if self.long_side is not None:
                im = im.resize(self._target_size(*im.size), Image.LANCZOS)
            arr = np.array(im)
        if self.use_masks:
            mask = self.load_mask(i, size=(arr.shape[1], arr.shape[0]))
            if mask is not None:
                arr[mask] = self.mask_fill
        return arr

    # ------------------------------------------------------------------ yardımcılar
    def subset(self, idx) -> "Scene":
        idx = [int(i) for i in idx]
        return replace(
            self,
            image_paths=[self.image_paths[i] for i in idx],
            K=self.K[idx],
            gt_poses=None if self.gt_poses is None else self.gt_poses[idx],
            dynamic_masks=None
            if self.dynamic_masks is None
            else [self.dynamic_masks[i] for i in idx],
            gt_depth=None if self.gt_depth is None else [self.gt_depth[i] for i in idx],
            groups=None,
        )

    def materialize(self, out_dir) -> list:
        """İşlenmiş (resize+maske) görüntüleri PNG olarak yazar; yol listesi döndürür.
        Yol bekleyen model yükleyicileri (ör. VGGT-Omega) için."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for i in range(len(self)):
            p = out_dir / f"{i:06d}.png"
            Image.fromarray(self.load_image(i)).save(p, compress_level=1)
            paths.append(p)
        return paths
