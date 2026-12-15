"""Registry + Factory: config'teki isimleri gerçek nesnelere çevirir.

Kullanım:
    @register("pre_step", "resize")
    class Resize(PreStep): ...

    step = Registry.build("pre_step", "resize", long_side=512)
    step = build_from_spec("pre_step", {"name": "resize", "long_side": 512})
"""
from collections import defaultdict

KINDS = ("dataset", "model", "pre_step", "post_step", "metric")


class Registry:
    _store: dict = defaultdict(dict)

    @classmethod
    def register(cls, kind: str, name: str):
        if kind not in KINDS:
            raise ValueError(f"Bilinmeyen tür '{kind}'. Geçerliler: {KINDS}")

        def deco(obj):
            if name in cls._store[kind]:
                raise KeyError(f"'{kind}/{name}' zaten kayıtlı")
            cls._store[kind][name] = obj
            return obj

        return deco

    @classmethod
    def names(cls, kind: str) -> list:
        return sorted(cls._store[kind])

    @classmethod
    def build(cls, kind: str, name: str, **cfg):
        if name not in cls._store[kind]:
            raise KeyError(
                f"'{kind}/{name}' kayıtlı değil. Mevcut olanlar: {cls.names(kind)}"
            )
        return cls._store[kind][name](**cfg)


register = Registry.register


def build_from_spec(kind: str, spec):
    """spec: 'resize' veya {'name': 'resize', 'long_side': 512}"""
    if isinstance(spec, str):
        return Registry.build(kind, spec)
    spec = dict(spec)
    name = spec.pop("name")
    return Registry.build(kind, name, **spec)
