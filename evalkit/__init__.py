"""evalkit — MUSt3R / VGGT-Omega değerlendirme altyapısı."""
from . import data  # noqa: F401
from . import datasets, models, steps, metrics  # noqa: F401  (bileşenleri registry'ye kaydeder)
from .registry import Registry, register, build_from_spec  # noqa: F401
from .pipeline import Pipeline  # noqa: F401
