"""Adım 1 (GPU'lu makine: lab / Colab / Kaggle):  python run.py --config configs/exp01.yaml

Ayar değişirse eski sonucun üstüne yazmaz: results/exp01_1, exp01_2 ... (bkz. evalkit/runner.py)"""
import argparse

import evalkit  # noqa: F401  (bileşenleri kaydeder)
from evalkit.console import safe_console
from evalkit.runner import load_config, run_experiment

if __name__ == "__main__":
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--overwrite", action="store_true", help="var olan sahne sonuçlarını yeniden hesapla")
    ap.add_argument("--scenes", help="virgülle ayrılmış sahne adları (config'i geçersiz kılar)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    run_experiment(cfg, a.out, a.overwrite, [s.strip() for s in a.scenes.split(",")] if a.scenes else None, config_path=a.config)
