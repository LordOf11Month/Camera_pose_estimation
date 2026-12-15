"""3B görüntüleyici:  python view.py results/exp01 --scene plaza_night"""
import argparse
from pathlib import Path

import evalkit  # noqa: F401
from evalkit.console import safe_console
from evalkit.align import Aligner
from evalkit.data import Prediction
from evalkit.evaluator import load_run
from evalkit.viewer import show

if __name__ == "__main__":
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--data-root")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()

    cfg, dataset = load_run(a.run_dir, a.data_root)
    scene = dataset.load(a.scene)
    pred = Prediction.load(Path(a.run_dir) / a.scene / "prediction.npz")
    if scene.gt_poses is not None:                      # metriklerle AYNI hizalama
        pred = Aligner(**cfg.get("aligner", {})).align(pred, scene)
    else:
        print("GT yok: hizalama atlandı, sadece tahmin gösteriliyor")
    show(pred, scene, port=a.port)
