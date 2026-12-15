"""VGGT-Omega adaptörü  (https://github.com/facebookresearch/vggt-omega).

Kurulum (çıkarım yapılan makinede):
    git clone https://github.com/facebookresearch/vggt-omega && cd vggt-omega
    pip install -r requirements.txt && pip install -e .
Checkpoint'e erişim için HuggingFace'te başvuru gerekir (facebook/VGGT-Omega) — otomatik onay,
ama erken başvur.

README'deki resmi akış:
    images = load_and_preprocess_images(paths, image_resolution=512)      # [S,3,H,W]
    predictions = model(images)                                           # dict
    extrinsics, intrinsics = encoding_to_camera(predictions["pose_enc"], predictions["images"].shape[-2:])
    depth, depth_conf = predictions["depth"], predictions["depth_conf"]

Model nokta bulutunu DOĞRUDAN vermiyor; derinlikten (depth + K + poz) biz üretiyoruz.

Repo kaynağından doğrulananlar (10.12.2026):
  1. extrinsics world-to-camera (pose_enc.py: "camera-from-world, OpenCV") -> `extrinsics_are_w2c: true`.
     "auto" seçeneği duruyor ama ÖNERİLMEZ: çıkarım sırasında GT'ye bakar ve kameralar benzer yöne bakıyorsa yanılabilir.
  2. Tensör şekilleri: ext [1,S,3,4], intr [1,S,3,3], depth [1,S,H,W,1], conf [1,S,H,W], images [1,S,3,H,W]
     (gerçek ağ rastgele ağırlıklarla çalıştırıldı; gerçek checkpoint ile GPU koşusu henüz yapılmadı).
  3. Yükleyici farklı boyutları BEYAZ kenarla eşitler, 2:1'den uzun kareleri kırpar. Maske ve dolgu `pixelmap` ile
     yükleyicinin kendisinden okunur.
Checkpoint biçimi: düz state_dict ya da {"model"/"state_dict": ...} sarmalı; ikisi de denenir.
Benchmark notu: README'ye göre 512 checkpoint "gerçek dünya kullanımı" içindir; kıyaslama için
`vggt_omega_1b_416_reproduce.pt` (image_resolution=416) referans gösteriliyor.

Süre ölçümü: `timing["model_s"]` YALNIZ model ileri geçişidir (CUDA senkronlu). PNG yazma/okuma ve
derinlik->nokta dönüşümü `preprocess_s` / `postprocess_s` olarak ayrı tutulur; Cost metriği
`inference_s` olarak model_s'i raporlar, toplam `total_s`'tir.
"""
import contextlib
import tempfile
import time
import warnings

import numpy as np

from ..data import Prediction, Scene
from ..data.conventions import invert_pose
from ..registry import register
from .base import ModelAdapter
from .geometry import unproject_depth_ex
from .pixelmap import probe_loader


@register("model", "vggt_omega")
class VGGTOmegaAdapter(ModelAdapter):
    def __init__(self, weights, image_resolution=512, mode=None, device="cuda",
                 amp=None, point_stride=2, extrinsics_are_w2c=True):
        """mode: None (repo varsayılanı 'balanced') | 'max_size' (uzun kenar=çözünürlük, daha az bellek)
        amp : None (fp32, resmi quick-start gibi) | 'bf16' | 'fp16'
        extrinsics_are_w2c: True (doğrusu) | False | "auto" (bkz. dosya başı)"""
        self.weights, self.res, self.mode = weights, image_resolution, mode
        self.device, self.amp, self.stride = device, amp, point_stride
        self.ext_w2c = extrinsics_are_w2c

    def load(self) -> None:
        import torch
        from vggt_omega.models import VGGTOmega

        self.model = VGGTOmega().to(self.device).eval()
        sd = torch.load(self.weights, map_location="cpu")
        for key in ("model", "state_dict"):                      # olası sarmalayıcılar
            if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
                sd = sd[key]
        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        self.model.load_state_dict(sd)

    # ------------------------------------------------------------------
    def _sync(self, torch):
        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    def _predict(self, scene: Scene) -> Prediction:
        import torch
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        from vggt_omega.utils.pose_enc import encoding_to_camera

        t_start = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            # Resize + dinamik maske uygulanmış kareleri diske yaz, resmi yükleyiciyle oku
            kw = {"image_resolution": self.res}
            if self.mode:
                kw["mode"] = self.mode
            with warnings.catch_warnings():                        # "different shapes" uyarısı: dolgu aşağıda ele alınıyor
                warnings.filterwarnings("ignore", message="Found images with different shapes")
                pm = probe_loader(lambda ps: load_and_preprocess_images(ps, **kw).numpy(), scene, f"{tmp}/probes")
                images = load_and_preprocess_images([str(p) for p in scene.materialize(f"{tmp}/images")], **kw)
            images = images.to(self.device)
        self._sync(torch)
        t_model = time.perf_counter()

        dev_type = str(self.device).split(":")[0]
        amp = (torch.autocast(dev_type, dtype=torch.bfloat16 if self.amp == "bf16" else torch.float16)
               if self.amp else contextlib.nullcontext())
        with torch.inference_mode(), amp:
            preds = self.model(images)
            ext, intr = encoding_to_camera(preds["pose_enc"], preds["images"].shape[-2:])
        self._sync(torch)
        t_post = time.perf_counter()

        f = lambda x: x.detach().float().cpu().numpy()
        ext, intr, depth, conf, imgs = (f(ext), f(intr), f(preds["depth"]), f(preds["depth_conf"]), f(preds["images"]))
        had_batch = ext.ndim == 4                                  # ext: [1,S,3,4] veya [S,3,4]
        if had_batch:
            ext, intr, depth, conf, imgs = ext[0], intr[0], depth[0], conf[0], imgs[0]

        pad = np.stack(pm.pad)
        if pad.shape != conf.shape:
            raise ValueError(f"yükleyici ızgarası {pad.shape} ile model çıktısı {conf.shape} farklı")
        if pad.any():
            warnings.warn(f"[{scene.name}] fotoğraf boyutları farklı: girdinin %{100 * pad.mean():.0f}'i beyaz dolgu. Bu "
                          "pikseller nokta üretmez, ama model onları görür (pozlara etkisi ölçülmedi)")
        valid, dyn = ~pad, None
        if pm.dyn is not None:
            dyn = np.stack(pm.dyn)
            if scene.use_masks:                                    # maskelenen bölge nokta üretmez
                valid &= ~dyn
                dyn = np.zeros_like(dyn)                           # kalan noktaların hiçbiri dinamik değil
        pred = self._postprocess(ext, intr, depth, conf, imgs, valid=valid, dyn=dyn,
                                 gt_poses=scene.gt_poses, scene_name=scene.name)
        pred.pixel_map = pm.to_input
        pred.info["pad_frac"] = float(pad.mean())
        t_end = time.perf_counter()
        pred.timing.update(preprocess_s=t_model - t_start, model_s=t_post - t_model,
                           postprocess_s=t_end - t_post)
        return pred

    # ------------------------------------------------------------------
    def _choose_convention(self, E, gt_poses, scene_name=""):
        """-> (c2w, w2c_kullanıldı_mı, not). GT varsa iki yorumu rotasyon hatasıyla karşılaştırır."""
        from ..metrics.pose import pairwise_pose_errors

        as_w2c, as_c2w = invert_pose(E), E
        med = None
        if gt_poses is not None and len(E) >= 3:
            med = {k: float(np.median(pairwise_pose_errors(c, gt_poses)[0]))
                   for k, c in (("w2c", as_w2c), ("c2w", as_c2w))}
        if self.ext_w2c == "auto":
            if med is None:
                warnings.warn(f"[{scene_name}] extrinsics yönü doğrulanamadı (GT yok): w2c varsayıldı")
                return as_w2c, True, "assumed_w2c_unverified"
            w2c = med["w2c"] <= med["c2w"]
            return (as_w2c if w2c else as_c2w), w2c, f"auto:{'w2c' if w2c else 'c2w'} (rot hata medyanı {med})"
        use_w2c = bool(self.ext_w2c)
        note = "configured"
        if med is not None:
            mine, other = (med["w2c"], med["c2w"]) if use_w2c else (med["c2w"], med["w2c"])
            if other < 0.5 * mine and other < 15:
                warnings.warn(f"[{scene_name}] extrinsics_are_w2c={use_w2c} şüpheli: diğer yorum çok daha iyi "
                              f"(rot hata medyanı {mine:.1f}° vs {other:.1f}°). Config'i kontrol et veya 'auto' kullan.")
                note = "configured_but_suspicious"
        return (as_w2c if use_w2c else as_c2w), use_w2c, note

    def _postprocess(self, ext, intr, depth, conf, imgs, valid=None, dyn=None,
                     gt_poses=None, scene_name="") -> Prediction:
        """Saf numpy: model çıktısı -> bizim Prediction'ımız."""
        if depth.ndim == 4:
            depth = depth[..., 0]
        S = len(ext)
        assert depth.ndim == 3 and conf.shape == depth.shape and imgs.shape[0] == S, (
            f"Beklenmeyen şekiller: depth{depth.shape} conf{conf.shape} images{imgs.shape} ext{ext.shape} "
            "— vggt-omega/demo_gradio.py ile karşılaştır")

        E = np.tile(np.eye(4), (S, 1, 1))
        E[:, :3, :4] = ext[:, :3, :4]
        c2w, used_w2c, note = self._choose_convention(E, gt_poses, scene_name)

        colors = (np.clip(imgs, 0, 1) * 255).astype(np.uint8).transpose(0, 2, 3, 1)  # [S,H,W,3]
        if valid is not None:                                      # dolgu/maske pikselinde derinlik de yok (0 = geçersiz)
            depth = np.where(valid, depth, 0.0)
        pts, cf, cl, pdyn, src = unproject_depth_ex(depth, intr, c2w, self.stride, conf, colors, valid, dyn)
        return Prediction(poses=c2w, points=pts, confidence=cf, colors=cl, K=intr.astype(np.float64),
                          depth=depth.astype(np.float32), point_dynamic=pdyn, point_src=src,
                          info={"extrinsics_are_w2c": bool(used_w2c), "extrinsics_note": note})
