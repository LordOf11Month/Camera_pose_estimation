import warnings
from dataclasses import replace

from ..data import Scene
from ..registry import register
from .base import PreStep


@register("pre_step", "resize")
class Resize(PreStep):
    """Uzun kenarı `long_side` piksele getirir ve K'yı buna göre ölçekler (görüntü lazy kalır)."""

    def __init__(self, long_side: int):
        self.long_side = int(long_side)

    def apply(self, scene: Scene) -> Scene:
        # Piksel merkezi konvansiyonu (merkez = x+0.5) ve gerçek (yuvarlanmış) çıktı boyutu kullanılır:
        #   fx' = fx·sx,  cx' = (cx+0.5)·sx − 0.5   (sx = yeni_genişlik / eski_genişlik; y için aynı)
        K = scene.K.copy()
        for i in range(len(scene)):
            w0, h0 = scene.current_size(i)
            w1, h1 = replace(scene, long_side=self.long_side).current_size(i)
            sx, sy = w1 / w0, h1 / h0
            K[i, 0, 0] *= sx
            K[i, 1, 1] *= sy
            K[i, 0, 2] = (K[i, 0, 2] + 0.5) * sx - 0.5
            K[i, 1, 2] = (K[i, 1, 2] + 0.5) * sy - 0.5
        return replace(scene, K=K, long_side=self.long_side)


@register("pre_step", "mask_dynamic")
class MaskDynamic(PreStep):
    """Dinamik nesne piksellerini `fill` değeriyle (0=siyah) doldurur.

    Maskeler `Scene.dynamic_masks`'ten gelir (Unity'de hazır). Gerçek sahnelerde maske yoksa
    uyarı verir ve hiçbir şey yapmaz. (İleride: YOLO/SAM ile otomatik maske buraya eklenebilir.)
    """

    def __init__(self, fill: int = 0):
        self.fill = int(fill)

    def apply(self, scene: Scene) -> Scene:
        if not scene.dynamic_masks:
            warnings.warn(f"[{scene.name}] dinamik maske yok; mask_dynamic etkisiz")
            return scene
        return replace(scene, use_masks=True, mask_fill=self.fill)


@register("pre_step", "group_frames")
class GroupFrames(PreStep):
    """Sahne tek ileri geçişe sığmıyorsa karelere `size`'lık, `overlap` örtüşmeli pencereler böler.

    NOT: pencereler dosya sırasına göre kayar; kareler zamansal/uzamsal olarak sıralıysa
    anlamlıdır. Gerçekten SIRASIZ koleksiyonlarda retrieval (NetVLAD vb.) ile gruplamak gerekir.
    Bu adımı kullanırsan post'a `stitch_groups` da eklemelisin.
    """

    def __init__(self, size: int = 32, overlap: int = 4):
        if overlap < 3 or overlap >= size:
            raise ValueError("3 <= overlap < size olmalı (Sim(3) için ≥3 ortak kare gerekir)")
        self.size, self.overlap = size, overlap

    def apply(self, scene: Scene) -> Scene:
        n = len(scene)
        if n <= self.size:
            return replace(scene, groups=None)
        stride, groups, s = self.size - self.overlap, [], 0
        while True:
            if s + self.size >= n:
                groups.append(list(range(max(0, n - self.size), n)))
                break
            groups.append(list(range(s, s + self.size)))
            s += stride
        return replace(scene, groups=groups)
