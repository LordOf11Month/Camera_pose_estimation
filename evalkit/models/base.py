from abc import ABC, abstractmethod

from ..data import Prediction, Scene


class SetupError(RuntimeError):
    """Kurulum/ayar sorunu (eksik paket, ağırlık, betik, yanlış config). Modelin başarısızlığı SAYILMAZ, ceza almaz."""


class ModelAdapter(ABC):
    """Her modelin kendi girdi/çıktı formatını `predict()` arkasına gizler ve
    BİZİM gösterimimizde (c2w, OpenCV, 4x4 float64) bir Prediction döndürür.

    Ağır bağımlılıkları (torch, model reposu) `load()`/`_predict()` içinde import et ki
    evaluate.py / view.py bu paketler olmayan dizüstünde de çalışsın.

    Yeni model eklerken maske/dolgu/kırpma için modele özel kod YAZMAYIN: modelin yükleyicisini
    `pixelmap.probe_loader(yükleyici, scene, klasör)`'a verin; `pad` pikselleri nokta üretmesin, `dyn` noktaları işaretlensin
    (scene.use_masks ise atılsın), `to_input` Prediction.pixel_map'e yazılsın. Örnek: vggt_omega_adapter.py.
    """

    _loaded = False
    external = False        # True: model ayrı süreçte çalışır; süre ve GPU belleği buradan ölçülemez

    def load(self) -> None:
        """Ağırlıkları yükle (bir kez). Süre ölçümüne dahil edilmez."""

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()
            self._loaded = True

    def predict(self, scene: Scene) -> Prediction:
        self.ensure_loaded()
        return self._predict(scene)

    @abstractmethod
    def _predict(self, scene: Scene) -> Prediction: ...
