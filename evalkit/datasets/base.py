from abc import ABC, abstractmethod

from ..data import Scene


class Dataset(ABC):
    @abstractmethod
    def scenes(self) -> list:
        """Mevcut sahne isimleri."""

    @abstractmethod
    def load(self, name: str) -> Scene:
        """Bir Scene döndürür (görüntüler lazy — dosya yolları tutulur, okunmaz)."""
