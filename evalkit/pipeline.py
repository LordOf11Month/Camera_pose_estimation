from __future__ import annotations

import time

import numpy as np

from .data import Prediction, Scene
from .registry import build_from_spec
from .steps import StitchGroups
from .models import ModelAdapter, SetupError


def _cuda():
    try:
        import torch
    except Exception:                       # kurulu değil ya da bozuk kurulum: GPU ölçümü olmadan devam
        return None
    return torch if torch.cuda.is_available() else None


class GroupConfigError(SetupError, ValueError):
    pass


class Pipeline:
    """Template Method: sıra sabit — ön işleme adımları -> model -> son işleme adımları."""

    def __init__(self, pre: list, model: ModelAdapter, post: list):
        self.pre, self.model, self.post = pre, model, post

    @classmethod
    def from_config(cls, cfg: dict) -> "Pipeline":
        return cls(
            pre=[build_from_spec("pre_step", s) for s in cfg.get("pre", [])],
            model=build_from_spec("model", cfg["model"]),
            post=[build_from_spec("post_step", s) for s in cfg.get("post", [])],
        )

    def infer(self, scene: Scene):
        """Ön işleme + model. HAM tahmini (post adımları uygulanmamış) ve işlenmiş sahneyi döndürür.
        Ham tahmin diske yazılırsa confidence eşiği gibi post ayarları GPU'suz yeniden uygulanabilir."""
        for step in self.pre:                                   # Strategy adımları
            scene = step.apply(scene)
        if scene.groups and not any(isinstance(s, StitchGroups) for s in self.post):
            raise GroupConfigError("group_frames kullanıldı ama post listesinde stitch_groups yok")

        self.model.ensure_loaded()                              # ağırlık yükleme süreye dahil değil
        torch = None if self.model.external else _cuda()        # dış süreçteki modelin belleği buradan ölçülemez
        if torch:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        if scene.groups:                                        # sahne tek geçişe sığmıyor
            parts = [self.model.predict(scene.subset(g)) for g in scene.groups]
            pred = Prediction.concat(parts, [np.array(g) for g in scene.groups])
        else:
            pred = self.model.predict(scene)                    # Adapter

        if torch:
            torch.cuda.synchronize()
            pred.timing["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
        total = time.perf_counter() - t0
        pred.timing["total_s"] = total                          # predict() duvar süresi (g/ç dahil)
        # adil kıyas: adaptör yalnız model ileri geçişini `model_s` olarak bildirebilir
        if "model_s" in pred.timing or not self.model.external:
            pred.timing["inference_s"] = pred.timing.get("model_s", total)
        # (dış model süresini bildirmediyse inference_s yazılmaz: total_s ağırlık yüklemeyi de içerir)
        pred.timing["n_frames"] = len(scene)
        return pred, scene

    def postprocess(self, pred: Prediction, scene: Scene) -> Prediction:
        for step in self.post:
            pred = step.apply(pred, scene)
        return pred.check(n_frames=len(scene))

    def run(self, scene: Scene) -> Prediction:
        pred, scene = self.infer(scene)
        return self.postprocess(pred, scene)