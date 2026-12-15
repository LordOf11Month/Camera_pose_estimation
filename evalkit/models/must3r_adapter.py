"""MUSt3R adaptörü  (https://github.com/naver/must3r)  —  DIŞ KOMUT KÖPRÜSÜ.

MUSt3R kendi ortamında (ayrı torch/xformers sürümleri) çalışır; adaptör `tools/must3r_export.py`'yi komut olarak çağırır ve
yazdığı `.npz`'yi doğrulayarak okur. Betik MUSt3R'nin `must3r.demo.inference.must3r_inference` fonksiyonunu kullanır.

!!! SIRA: MUSt3R fotoğrafları girdiği sırada DÖNDÜRMEZ (önce anahtar kareler, sonra kalanlar; retrieval ile her zaman, onsuz
50'den çok fotoğrafta). Bu yüzden her poz fotoğraf ADIYLA gelmek zorundadır ve burada ada göre eşlenir.

Export dosyası (N fotoğraf, hepsi `names` sırasında):
    names         [N]      dosya adları ({images} klasöründekilerle aynı)                                  ZORUNLU
    poses         [N,4,4]  kamera matrisleri (c2w ya da w2c — `poses_are_w2c`), OpenCV eksenleri            ZORUNLU
    points        [M,3]    ortak dünya koordinatında nokta bulutu (dolgu pikselleri hariç)                  ZORUNLU
    confidence    [M]      (yoksa 1 alınır)
    colors        [M,3]    uint8
    point_dynamic [M]      bool: nokta dinamik maske pikselinden mi geldi (`mask_dynamic` kullanılıyorsa ZORUNLU)
    K             [N,3,3]
    depth         [N,H,W]  z-derinlik; 0 = geçersiz, -1 = karenin dışı (farklı boyutlu fotoğrafları eşitleme dolgusu)
    dynamic_map   [N,H,W]  bool;  pixel_map [N,4]  (bkz. pixelmap.py)
    point_src     [M]      uint32: noktanın depth ızgarasındaki pikseli, kare·H·W + v·W + u. Yoksa gökyüzü ayıklanamaz
    model_s, peak_mem_mb   skaler: yalnız model süresi (sn) ve GPU tepe belleği. Yoksa raporda boş kalır.

Komuttaki yer tutucular: {images} {probes} {out} {weights} {retrieval} {image_size} {point_stride} {device}
Başka bir model de aynı .npz sözleşmesiyle bu köprüden bağlanabilir.
"""
import os
import re
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from ..data import Prediction, Scene
from ..data.conventions import invert_pose
from ..registry import register
from .base import ModelAdapter, SetupError
from .pixelmap import write_probes

_SETUP = re.compile(r"ModuleNotFoundError|ImportError|can't open file|No such file or directory|FileNotFoundError|"
                    r"unrecognized arguments|the following arguments are required")


@register("model", "must3r")
class MUSt3RAdapter(ModelAdapter):
    external = True

    def __init__(self, command=None, weights=None, retrieval=None, image_size=512, device="cuda",
                 poses_are_w2c=False, point_stride=2, timeout=None):
        self.command, self.weights, self.retrieval = command, weights, retrieval
        self.image_size, self.device, self.poses_are_w2c = image_size, device, poses_are_w2c
        self.point_stride, self.timeout = point_stride, timeout

    def load(self) -> None:
        if not self.command:
            raise SetupError("MUSt3RAdapter: config'te `command` yok (bkz. configs/exp03_must3r.yaml)")

    def _tokens(self, **kw) -> list:
        # önce böl, sonra yerleştir: boşluk içeren yollar (Windows kullanıcı adı vb.) komutu bozmasın
        windows = os.name == "nt"
        toks = [t.strip('"') if windows else t for t in shlex.split(self.command, posix=not windows)]
        return [t.format(**kw) for t in toks]

    def _predict(self, scene: Scene) -> Prediction:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            img_dir, out = Path(tmp) / "images", Path(tmp) / "out.npz"
            names = [p.name for p in scene.materialize(img_dir)]
            write_probes(scene, Path(tmp) / "probes")
            cmd = self._tokens(images=img_dir, probes=Path(tmp) / "probes", out=out, weights=self.weights,
                               retrieval=self.retrieval, image_size=self.image_size, point_stride=self.point_stride,
                               device=self.device)
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                     timeout=self.timeout, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            except FileNotFoundError as e:
                raise SetupError(f"MUSt3R komutu bulunamadı: {cmd[0]}") from e
            if res.returncode != 0:
                msg = f"MUSt3R komutu başarısız (kod {res.returncode}):\n{res.stderr[-2000:]}"
                raise (SetupError if _SETUP.search(res.stderr[-2000:]) else RuntimeError)(msg)
            if not out.exists():
                raise SetupError(f"MUSt3R komutu {out} dosyasını üretmedi")
            wall = time.perf_counter() - t0
            pred = self._read(out, names, use_masks=scene.use_masks, has_masks=bool(scene.dynamic_masks))
        pred.timing["wall_incl_load_s"] = wall            # model yükleme de içerir: kıyas için KULLANMAYIN
        return pred

    def _read(self, path, names: list, use_masks=False, has_masks=False) -> Prediction:
        with np.load(path, allow_pickle=False) as f:
            z = {k: f[k] for k in f.files}
        for k in ("names", "poses", "points"):
            if k not in z:
                raise SetupError(f"export dosyasında '{k}' yok (var: {sorted(z)})"
                                 + (": MUSt3R sırayı değiştirdiği için adlar zorunludur" if k == "names" else ""))
        got = [Path(str(n)).name for n in z["names"]]
        if sorted(got) != sorted(names):
            raise ValueError(f"export'taki fotoğraf adları gönderilenlerle aynı değil ({len(got)} / {len(names)})")
        order = [got.index(n) for n in names]                  # bizim sıramızdaki i. fotoğraf export'ta nerede?
        n = len(names)
        if z["poses"].shape != (n, 4, 4):
            raise ValueError(f"poses şekli {z['poses'].shape}, beklenen ({n},4,4)")
        per = lambda k, t: z[k][order].astype(t) if k in z else None      # fotoğraf başına diziler aynı sıraya

        poses = per("poses", np.float64)
        if self.poses_are_w2c:
            poses = invert_pose(poses)
        pts = z["points"].astype(np.float32)
        dyn = z["point_dynamic"].astype(bool) if "point_dynamic" in z else None
        if use_masks and dyn is None:
            raise SetupError("mask_dynamic açık ama export `point_dynamic` yazmıyor: maskelenen kişiler hayalet nokta "
                             "üretirdi (tools/must3r_export.py'yi {probes} ile çağırın)")
        src = None
        if "point_src" in z and "depth" in z:                  # kare numarasını bizim sıramıza çevir
            area, s = z["depth"][0].size, z["point_src"].astype(np.int64)
            src = (np.argsort(order)[s // area] * area + s % area).astype(np.uint32)
        pred = Prediction(poses=poses, points=pts, point_src=src,
                          confidence=z["confidence"].astype(np.float32) if "confidence" in z else np.ones(len(pts), np.float32),
                          colors=z["colors"].astype(np.uint8) if "colors" in z else None,
                          K=per("K", np.float64), depth=per("depth", np.float32), pixel_map=per("pixel_map", np.float64),
                          point_dynamic=dyn if has_masks else None)
        if use_masks:                                          # maskelenen bölge nokta ve derinlik üretmez
            pred = pred.select_points(~dyn)
            dmap = per("dynamic_map", bool)
            if pred.depth is not None and dmap is not None:
                pred.depth = np.where(dmap & (pred.depth > 0), 0.0, pred.depth).astype(np.float32)
        for k in ("model_s", "peak_mem_mb"):
            if k in z:
                pred.timing[k] = float(z[k])
        return pred.check(n_frames=n)
