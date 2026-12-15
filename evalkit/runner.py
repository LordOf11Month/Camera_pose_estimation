"""Adım 1 — çıkarım (GPU'lu makine: lab / Colab / Kaggle). Sonuçları diske yazar.

Koşu klasörleri: ilk koşu results/<run_id>. Sonucu değiştiren bir ayar (dataset, pre, model, post) değişirse eski sonuçların
üstüne yazılmaz: results/<run_id>_1, _2 ... açılır; klasördeki config.yaml'ın run_id'si de aynı adı alır. Aynı config ile
yeniden çalıştırmak (ör. yarıda kalan Kaggle koşusu) kendi klasöründe kaldığı yerden devam eder. Yalnız `post` (ör.
confidence eşiği) değiştiyse model YENİDEN ÇALIŞTIRILMAZ: önceki klasördeki ham tahmin kullanılır."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
import traceback
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from .align import Aligner
from .data import DataError, Prediction
from .models import SetupError
from .pipeline import Pipeline
from .registry import build_from_spec

RAW_NAME = "prediction_raw.npz"
# Çıkarım kodunun sürümü: adaptörlerin ürettiği ham tahmin değişirse artırın, eski tahminler yeniden üretilsin.
CODE_VERSION = 3
_OOM = re.compile(r"OutOfMemory|out of memory|MemoryError", re.I)


def _git_hash(cwd) -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "unknown"
    except Exception:
        return "unknown"


def _env_info() -> dict:
    info = {"time": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:                                           # kurulu değil ya da bozuk kurulum
        pass
    return info


def _free_gpu() -> None:
    try:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass


def _digest(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def config_hash(cfg: dict) -> str:
    """HAM tahmini etkileyen config kısmının özeti: dataset (sahne listesi hariç), pre, model."""
    ds = {k: v for k, v in dict(cfg["dataset"]).items() if k != "scenes"}
    return _digest({"code": CODE_VERSION, "dataset": ds, "pre": cfg.get("pre") or [], "model": cfg["model"]})


def post_hash(cfg: dict) -> str:
    """prediction.npz'yi ham tahminden ayıran kısım: post adımları."""
    return _digest(cfg.get("post") or [])


def load_config(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def stored_hashes(pred_path: Path) -> tuple:
    """Kayıtlı tahminin (config_hash, post_hash, data_id) değerleri; yoksa/okunamazsa None."""
    try:
        with np.load(pred_path, allow_pickle=False) as z:
            info = json.loads(str(z["_info"]))
        return info.get("config_hash"), info.get("post_hash"), info.get("data_id")
    except Exception:
        return None, None, None


def _siblings(out_root: Path, base: str) -> dict:
    """{numara: klasör} — base (0), base_1 (1), base_2 (2) ..."""
    out = {}
    if out_root.is_dir():
        for d in out_root.iterdir():
            m = re.fullmatch(re.escape(base) + r"(?:_(\d+))?", d.name)
            if d.is_dir() and m:
                out[int(m.group(1) or 0)] = d
    return out


def pick_run_dir(cfg: dict, out_root) -> Path:
    """Aynı ayarlarla yapılmış en yeni koşunun klasörü; yoksa sıradaki boş numara."""
    sib = _siblings(Path(out_root), cfg["run_id"])
    want = (config_hash(cfg), post_hash(cfg))
    for k in sorted(sib, reverse=True):
        try:
            old = load_config(sib[k] / "config.yaml")
            if (config_hash(old), post_hash(old)) == want:
                return sib[k]
        except Exception:
            continue
    used = [k for k in sib if any(sib[k].iterdir())]
    n = max(used) + 1 if used else 0
    return Path(out_root) / (cfg["run_id"] if n == 0 else f"{cfg['run_id']}_{n}")


def find_raw(run_dir, scene: str, chash: Optional[str] = None, data_id: Optional[str] = None) -> Optional[Path]:
    """Sahnenin ham tahmini: önce bu klasörde, yoksa aynı deneyin diğer numaralarında (exp01, exp01_1, ...).

    Yalnız dataset/pre/model ayarı (chash) ve fotoğrafları (data_id) uyan alınır. data_id verilmezse (evaluate --reprocess)
    ve uyan yoksa bu klasördeki döner: config elle değiştirilmiştir, evaluate bunu ayrıca uyarır."""
    run_dir = Path(run_dir)

    def fits(p):
        c, _, d = stored_hashes(p)
        return c == chash and (data_id is None or d == data_id)
    local = run_dir / scene / RAW_NAME
    if local.exists() and (chash is None or fits(local)):
        return local
    try:
        base = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8")).get("base_run_id")
    except Exception:
        base = None
    if chash is not None and base:
        for _, d in sorted(_siblings(run_dir.parent, base).items(), reverse=True):
            p = d / scene / RAW_NAME
            if d != run_dir and p.exists() and fits(p):
                return p
    return local if data_id is None and local.exists() else None


def _write_config(cfg: dict, run_dir: Path, config_path) -> None:
    """config.yaml'ı klasöre yazar; run_id klasör adını alır. Dosyadan geldiyse yorumlar korunur."""
    if config_path:
        text = Path(config_path).read_text(encoding="utf-8")
        text, n = re.subn(r"(?m)^run_id:[^\r\n#]*?([ \t]*(?:#[^\r\n]*)?)(\r?)$",
                          lambda m: f"run_id: {run_dir.name}{m.group(1)}{m.group(2)}", text, count=1)
        if n == 1 and yaml.safe_load(text) == dict(cfg, run_id=run_dir.name):
            (run_dir / "config.yaml").write_text(text, encoding="utf-8")
            return
    (run_dir / "config.yaml").write_text(yaml.safe_dump(dict(cfg, run_id=run_dir.name), sort_keys=False, allow_unicode=True),
                                         encoding="utf-8")


def _error_kind(stage: str, exc: BaseException, trace: str) -> str:
    """model: modelin başarısızlığı (0-1 metriklerde 0 alır). Diğerleri ceza almaz, ayrı etiketlenir."""
    if _OOM.search(trace):
        return "oom"
    if isinstance(exc, (SetupError, ImportError)):
        return "setup"
    if isinstance(exc, DataError):                              # bozuk/eksik fotoğraf modelin suçu değil
        return "data"
    return stage


def run_experiment(cfg: dict, out_root="results", overwrite=False, scenes=None, config_path=None) -> Path:
    """Koşuyu yapar ve sonuç klasörünü döndürür (numara almış olabilir)."""
    chash, phash = config_hash(cfg), post_hash(cfg)
    ds_cfg = dict(cfg["dataset"])
    cfg_scenes = ds_cfg.pop("scenes", None)
    dataset = build_from_spec("dataset", ds_cfg)
    names = scenes or cfg_scenes or dataset.scenes()
    pipeline = Pipeline.from_config(cfg)
    for m in cfg.get("metrics") or []:                          # yazım hatası saatler süren GPU koşusundan SONRA değil, şimdi görülsün
        build_from_spec("metric", m)
    Aligner(**(cfg.get("aligner") or {}))

    run_dir = pick_run_dir(cfg, out_root)
    run_dir.mkdir(parents=True, exist_ok=True)
    if run_dir.name != cfg["run_id"]:
        print(f"koşu klasörü: {run_dir}")

    # tekrar üretilebilirlik: config + git hash + ortam bilgisi sonuçların yanında
    _write_config(cfg, run_dir, config_path)
    (run_dir / "run_info.json").write_text(json.dumps(
        {"git_commit": _git_hash(Path(__file__).parent), "config_hash": chash, "post_hash": phash,
         "base_run_id": cfg["run_id"], **_env_info()}, indent=2), encoding="utf-8")

    # önceki koşunun hataları: bu kez çalıştırılacak sahnelerinkiler geçersiz
    err_path, failed = run_dir / "errors.json", {}
    try:
        failed = {k: v for k, v in json.loads(err_path.read_text(encoding="utf-8")).items() if k not in names}
    except Exception:
        pass
    new_fail = []

    def save_errors():                                          # her sahneden sonra: oturum ölürse (Kaggle) hatalar kaybolmasın
        if failed:
            tmp = err_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(failed, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(err_path)
        else:
            err_path.unlink(missing_ok=True)
    save_errors()

    for k, name in enumerate(names, 1):
        tag = f"[{k}/{len(names)}] {name}"
        pred_path, raw_path = run_dir / name / "prediction.npz", run_dir / name / RAW_NAME
        stage, data_id = "data", None
        try:
            scene = dataset.load(name)
            data_id = scene.data_id()
            have = stored_hashes(pred_path)
            if not overwrite and have == (chash, phash, data_id):
                print(f"{tag}: zaten var (config ve fotoğraflar aynı), atlandı (--overwrite ile yeniden çalıştır)")
                continue
            if have[2] not in (None, data_id):
                print(f"{tag}: fotoğraflar ya da maskeler değişmiş, eski tahmin kullanılmıyor")
            old_raw = None if overwrite else find_raw(run_dir, name, chash, data_id)
            if old_raw is not None:
                print(f"{tag}: ham tahmin hazır ({old_raw.parent.parent.name}), yalnız post uygulanıyor", flush=True)
                raw = Prediction.load(old_raw)
                for step in pipeline.pre:
                    scene = step.apply(scene)
            else:
                print(f"{tag} çalıştırılıyor ...", flush=True)
                stage = "setup"
                pipeline.model.ensure_loaded()
                stage = "model"
                raw, scene = pipeline.infer(scene)
                raw.check(n_frames=len(scene))
                raw.info.update(config_hash=chash, data_id=data_id)
                raw.save(raw_path)                              # ham: post ayarları GPU'suz yeniden uygulanabilir
            stage = "post"
            pred = pipeline.postprocess(raw, scene)
            pred.info = dict(pred.info, config_hash=chash, post_hash=phash, data_id=data_id)
            pred.save(pred_path)
            (run_dir / name / "timing.json").write_text(json.dumps(pred.timing, indent=2), encoding="utf-8")
            print(f"    tamam: {pred.timing}")
        except Exception as e:                                  # bir sahne (ör. OOM) tüm koşuyu öldürmesin
            trace = traceback.format_exc()
            failed[name] = {"kind": _error_kind(stage, e, trace), "trace": trace}
            new_fail.append(name)
            # Eski ayarın/verinin tahmini başarılıymış gibi görünmesin. Aynı ayar ve veriyle daha önce üretilmiş geçerli
            # sonuç (başarısız --overwrite) ve post hatasında GPU çıktısı (ham tahmin) KORUNUR.
            if data_id is None or stored_hashes(pred_path) != (chash, phash, data_id):
                pred_path.unlink(missing_ok=True)
            if data_id is None or stored_hashes(raw_path)[::2] != (chash, data_id):
                raw_path.unlink(missing_ok=True)
            save_errors()
            print(f"    HATA ({failed[name]['kind']}): {name}\n{trace}")
        if name in new_fail:                                    # except bloğunun DIŞINDA: içeride hata izi GPU tensörlerini tutar
            _free_gpu()
    if new_fail:
        print(f"\n{len(new_fail)} sahne başarısız: {new_fail} (ayrıntı: {err_path})")
    print(f"\nsonuçlar: {run_dir}")
    return run_dir
