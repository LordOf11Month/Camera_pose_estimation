from abc import ABC, abstractmethod

from ..data import Prediction, Scene


class PreStep(ABC):
    @abstractmethod
    def apply(self, scene: Scene) -> Scene: ...


class PostStep(ABC):
    @abstractmethod
    def apply(self, pred: Prediction, scene: Scene) -> Prediction: ...
