"""Adım 2 (dizüstü):
    python evaluate.py results/exp01 [--data-root /baska/yol/data/unity]
    python evaluate.py results/exp01 results/exp02 --common     # ortak sahne kümesinde karşılaştır
    python evaluate.py results/exp01 --reprocess                # config'teki post'u (ör. confidence eşiği) ham tahminden yeniden uygula
"""
import argparse

import evalkit  # noqa: F401
from evalkit.console import safe_console
from evalkit.evaluator import compare_runs, evaluate_run, print_comparison, print_report

if __name__ == "__main__":
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--data-root", help="veri setinin bu makinedeki yolu (config'tekini geçersiz kılar)")
    ap.add_argument("--scenes")
    ap.add_argument("--reprocess", action="store_true",
                    help="prediction_raw.npz'den post adımlarını config.yaml'daki güncel ayarlarla yeniden uygula (GPU gerekmez)")
    ap.add_argument("--common", action="store_true", help="birden çok koşuyu ortak (hepsinde başarılı) sahnelerde karşılaştır (birden çok klasör verilirse zaten yapılır)")
    a = ap.parse_args()
    reports = []
    for d in a.run_dirs:
        rep = evaluate_run(d, a.data_root, [s.strip() for s in a.scenes.split(",")] if a.scenes else None, reprocess=a.reprocess)
        print_report(rep)
        print(f"\nyazıldı: {d}/{rep['stem']}.json ve {rep['stem']}.csv")
        reports.append(rep)
    if len(reports) > 1 or a.common:
        print_comparison(compare_runs(reports))
