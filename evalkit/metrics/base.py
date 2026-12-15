from abc import ABC, abstractmethod

from ..data import Prediction, Scene


class ModelFailure(ValueError):
    """Model bu sahnede kullanılabilir çıktı vermedi (ör. boş nokta bulutu). 0-1 arası metrikler 0 sayılır."""


class NotApplicable(ValueError):
    """Metrik bu sahnede/modelde tanımsız (ör. sabit kamera, model derinlik vermiyor). Ceza yok, ATLANIR."""


class Metric(ABC):
    """`requires`: sahnede/tahminde olması gerekenler. Eksikse değerlendirici metriği ATLAR.
    Kullanılabilen anahtarlar: GT -> 'gt_poses', 'gt_points', 'gt_depth'; tahmin -> 'aligned', 'depth', 'point_dynamic'.
    `needs_scale`: sonuç sahne biriminde (metre); hizalama ölçeği belirsizse anlamsızdır."""

    name: str = ""
    requires: set = set()
    needs_scale: bool = False

    @abstractmethod
    def compute(self, pred: Prediction, scene: Scene) -> dict:
        """-> {'AnahtarAdı': float, ...}"""

    def floor(self, scene: Scene) -> dict:
        """Model başarısız olursa yazılacak değerler. Yalnız 0-1 arası ve 'büyük = iyi' metriklerin doğal tabanı
        vardır (0). ATE, Chamfer, AbsRel gibi hatalarda doğal bir en kötü değer yoktur: burada yer almazlar."""
        return {}
