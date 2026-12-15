"""Adım 2 — analiz (dizüstü): kayıtlı tahminleri yükle, (isteğe bağlı post'u yeniden uygula), hizala, metrikleri hesapla."""
from __future__ import annotations

import csv
import json
import math
import warnings
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .align import Aligner, gt_is_static
from .data import DataError, Prediction
from .metrics import ModelFailure, NotApplicable
from .registry import build_from_spec
from .runner import config_hash, find_raw, load_config, post_hash

SUMMARY_KEYS = ["RRA@30", "RTA@30", "RTA_signed@30", "AUC@30", "ATE", "RPE_trans", "Chamfer", "F@0.05",
                "AbsRel", "Delta1", "AbsRel_static", "Delta1_static", "inference_s", "peak_mem_mb"]
# sahne başına tanı değerleri: raporlanır ama ortalamaya GİRMEZ
DIAG_KEYS = ("sim3_scale", "n_inliers", "n_points", "pad_frac")
# başarısızlık türleri; yalnız "model" ceza alır
KIND_TEXT = {"model": "model başarısız", "oom": "BELLEK YETMEDİ", "setup": "kurulum/ayar hatası", "post": "post adımı hatası",
             "data": "veri okunamadı ya da değişmiş", "not_run": "henüz çalıştırılmadı"}


def load_run(run_dir, data_root=None):
    cfg = load_config(Path(run_dir) / "config.yaml")
    ds_cfg = {k: v for k, v in cfg["dataset"].items() if k != "scenes"}
    if data_root:
        ds_cfg["root"] = data_root
    return cfg, build_from_spec("dataset", ds_cfg)


def reprocess_scene(run_dir, name, cfg, chash=None) -> Prediction:
    """Ham tahmini (prediction_raw.npz) config'teki GÜNCEL post adımlarıyla yeniden işler ve
    prediction.npz'yi günceller. GPU/model gerekmez (ör. confidence eşiğini değiştirdikten sonra)."""
    run_dir = Path(run_dir)
    path = find_raw(run_dir, name, chash)
    if path is None:
        raise FileNotFoundError(f"ham tahmin yok: {run_dir / name}")
    pred = Prediction.load(path)
    n = None if pred.frame_idx is None else int(pred.frame_idx.max()) + 1
    n = len(pred.poses) if n is None else n
    sc = SimpleNamespace(name=name)             # post adımları yalnız sahne adı ister
    for spec in cfg.get("post") or []:
        pred = build_from_spec("post_step", spec).apply(pred, sc)
    pred.check(n_frames=n)
    pred.info = dict(pred.info, post_hash=post_hash(cfg))
    pred.save(run_dir / name / "prediction.npz")
    return pred


def _read_errors(run_dir: Path) -> dict:
    try:
        raw = json.loads((run_dir / "errors.json").read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {k: (v if isinstance(v, dict) else {"kind": "model", "trace": str(v)}) for k, v in raw.items()}


def _no_nan(x):
    """NaN geçerli JSON değildir: null yazılır."""
    if isinstance(x, dict):
        return {k: _no_nan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_no_nan(v) for v in x]
    return None if isinstance(x, (float, np.floating)) and not math.isfinite(x) else x


def _last_line(text: str) -> str:
    return (text.strip().splitlines() or ["?"])[-1]


def _nan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def evaluate_run(run_dir, data_root=None, scenes=None, reprocess=False) -> dict:
    """Beklenen her sahneyi değerlendirir. Model başarısızlığı 0-1 arası metriklerde 0 sayılır (bkz. Metric.floor)."""
    run_dir = Path(run_dir)
    cfg, dataset = load_run(run_dir, data_root)
    metrics = [build_from_spec("metric", m) for m in cfg.get("metrics") or []]
    aligner = Aligner(**(cfg.get("aligner") or {}))
    chash, phash = config_hash(cfg), post_hash(cfg)

    # beklenen sahneler: config > veri setindeki hepsi. Diskte kalmış ama config'te olmayan sahne ortalamaya GİRMEZ.
    on_disk = sorted(p.parent.name for p in run_dir.glob("*/prediction.npz"))
    try:
        expected = list(cfg["dataset"].get("scenes") or dataset.scenes())
    except Exception:
        expected = on_disk
    names = list(scenes) if scenes else expected
    run_errors = _read_errors(run_dir)

    report = {"run_id": cfg["run_id"], "run_dir": str(run_dir), "config_hash": chash, "scenes": {}, "failed": {},
              "failure_kind": {}, "ignored_on_disk": sorted(set(on_disk) - set(expected) - set(names))}
    for name in names:
        report["scenes"][name] = _evaluate_scene(run_dir, name, cfg, dataset, metrics, aligner, chash, phash,
                                                 run_errors.get(name), reprocess, report)
    _drop_unsupported_penalties(report)

    n_fail = len(report["failed"])
    report["coverage"] = {"expected": len(names), "evaluated": len(names) - n_fail, "failed": sorted(report["failed"]),
                          "n_failed": n_fail, "kinds": dict(report["failure_kind"])}
    report["mean"] = _mean([e["values"] for e in report["scenes"].values()])
    report["metric_gaps"] = _metric_gaps(report)
    report["by_condition"] = _by_condition(report["scenes"])
    # --scenes ile yapılan kısmi değerlendirme tam raporun üstüne yazmasın
    report["stem"] = "metrics" if set(names) >= set(expected) else "metrics_partial"
    (run_dir / f"{report['stem']}.json").write_text(json.dumps(_no_nan(report), indent=2, default=float, ensure_ascii=False, allow_nan=False),
                                                    encoding="utf-8")
    _write_csv(run_dir / f"{report['stem']}.csv", report)
    return report


def _evaluate_scene(run_dir, name, cfg, dataset, metrics, aligner, chash, phash, run_error, reprocess, report) -> dict:
    entry = {"meta": {}, "values": {}, "penalized": [], "diagnostics": {}, "skipped": {}, "errors": {}, "warnings": []}

    def fail(kind, why):
        report["failed"][name], report["failure_kind"][name] = why, kind
        entry["errors"]["load"] = why
        return entry

    def penalize(metric, scene):
        if metric.needs_scale and gt_is_static(scene):              # çalışan modelde de ölçülemiyor: ceza yok
            return
        vals = metric.floor(scene)
        entry["values"].update(vals)
        entry["penalized"] += list(vals)

    try:
        scene = dataset.load(name)
        entry["meta"] = scene.meta
    except Exception as e:
        return fail("data", f"{type(e).__name__}: {e}")
    have_gt = {k for k in ("gt_poses", "gt_points", "gt_depth") if getattr(scene, k) is not None}
    gt_needs = lambda m: {k for k in m.requires if k.startswith("gt_")} | ({"gt_poses"} if "aligned" in m.requires else set())

    pred_path = run_dir / name / "prediction.npz"
    try:
        if reprocess:
            if find_raw(run_dir, name, chash) is not None:
                reprocess_scene(run_dir, name, cfg, chash)
            elif pred_path.exists():
                entry["warnings"].append("ham tahmin (prediction_raw.npz) yok: --reprocess uygulanamadı, eski tahmin kullanıldı")
        if not pred_path.exists():
            if run_error is None:
                return fail("not_run", f"tahmin yok: {pred_path}")
            if run_error["kind"] == "model":
                for m in metrics:
                    if gt_needs(m) and gt_needs(m) <= have_gt:
                        penalize(m, scene)
            return fail(run_error["kind"], f"çıkarım başarısız: {_last_line(run_error['trace'])}")
        pred = Prediction.load(pred_path)
        pred.check()
        try:
            same = pred.info.get("data_id") in (None, scene.data_id())
        except DataError as e:                                      # fotoğraflar bu makinede yoksa denetlenemez
            same = True
            entry["warnings"].append(f"fotoğrafların değişip değişmediği denetlenemedi: {e}")
        if not same or (scene.gt_poses is not None and len(pred.poses) != len(scene.gt_poses)):
            raise DataError("fotoğraflar ya da maskeler bu tahminden sonra değişmiş; run.py'yi yeniden çalıştırın")
        if run_error is not None:
            entry["warnings"].append("son çalıştırma denemesi başarısız oldu; önceki geçerli sonuç kullanıldı "
                                     f"({_last_line(run_error['trace'])})")
    except DataError as e:
        return fail("data", str(e))
    except Exception as e:
        return fail("post" if reprocess else "data", f"{type(e).__name__}: {e}")

    old_c, old_p = pred.info.get("config_hash"), pred.info.get("post_hash")
    if old_c is None:
        entry["warnings"].append("tahminde config hash yok (eski sürüm); güncelliği doğrulanamadı")
    elif old_c != chash:
        entry["warnings"].append(f"tahmin farklı bir dataset/pre/model ayarıyla üretilmiş ({old_c} != {chash}); "
                                 "run.py'yi yeniden çalıştırın")
    if old_p is not None and old_p != phash:
        entry["warnings"].append("config'teki post ayarı bu tahmine uygulanmamış; --reprocess kullanın")

    have = set(have_gt)
    for k in ("depth", "point_dynamic"):
        if getattr(pred, k) is not None:
            have.add(k)
    entry["diagnostics"]["n_points"] = int(len(pred.points))
    if "pad_frac" in pred.info:
        entry["diagnostics"]["pad_frac"] = pred.info["pad_frac"]

    if len(pred.poses) < 2:                                         # tek fotoğraf: karşılaştırılacak çift ve hizalama yok
        for m in metrics:
            if gt_needs(m):
                entry["skipped"][m.name] = "en az 2 fotoğraf gerekir"
        metrics = [m for m in metrics if not gt_needs(m)]
        have.discard("gt_poses")

    aligned, no_scale = pred, None
    if "gt_poses" in have:
        try:
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter("always")
                aligned = aligner.align(pred, scene)
            entry["warnings"] += [str(w.message) for w in wl]
            have.add("aligned")
            for k in ("sim3_scale", "scale_ambiguous", "n_inliers", "orientation_conflict"):
                if k in aligned.info:
                    entry["diagnostics"][k] = aligned.info[k]
            if aligned.info["scale_ambiguous"]:
                no_scale = {True: "gt", None: "unknown", False: "model"}[aligned.info["gt_static"]]
        except Exception as e:
            entry["errors"]["alignment"] = repr(e)
    entry["warnings"] += list(pred.info.get("stitch_warnings", []))

    for m in metrics:
        missing = m.requires - have
        if missing:
            who = "model vermiyor" if missing <= {"depth", "point_dynamic"} else "gereksinim yok"
            entry["skipped"][m.name] = f"{who}: {sorted(missing)}"
            continue
        if m.needs_scale and (no_scale == "gt" or (no_scale == "unknown" and m.name != "ate")):
            entry["skipped"][m.name] = ("kamera gerçekte sabit" if no_scale == "gt" else "kamera neredeyse sabit görünüyor") + \
                ": ölçek belirsiz, sahne birimindeki sonuç anlamsız"
            continue
        try:
            if m.needs_scale and no_scale == "model" and m.name != "ate":
                raise ModelFailure("model tüm kameraları aynı noktaya koymuş: ölçek bulunamıyor")
            entry["values"].update(m.compute(aligned, scene))
        except ModelFailure as e:
            entry["errors"][m.name] = f"model başarısız: {e}"
            penalize(m, scene)
        except NotApplicable as e:
            entry["skipped"][m.name] = str(e)
        except Exception as e:
            entry["errors"][m.name] = repr(e)
    return entry


def _drop_unsupported_penalties(report: dict) -> None:
    """Modelin başarılı olduğu hiçbir sahnede üretmediği değer (ör. derinlik vermeyen model) için ceza yazılmaz."""
    ok = [e for n, e in report["scenes"].items() if n not in report["failed"]]
    if not ok:
        return
    real = {k for e in ok for k in e["values"] if k not in e["penalized"]}
    tried = {k for e in ok for k in e["penalized"]}             # başarılı sahnede de ceza aldıysa model bunu deniyor demektir
    for e in report["scenes"].values():
        for k in [k for k in e["penalized"] if k not in real | tried]:
            e["penalized"].remove(k)
            e["values"].pop(k, None)


def _metric_gaps(report: dict) -> dict:
    """{değer: hangi sahnelerde yok} — ortalaması tüm sahneleri kapsamayan her değer için."""
    keys = {k for e in report["scenes"].values() for k in e["values"]}
    gaps = {k: [n for n, e in report["scenes"].items() if _nan(e["values"].get(k))] for k in sorted(keys)}
    return {k: v for k, v in gaps.items() if v}


def _mean(dicts: list) -> dict:
    """Metrik başına NaN'ları atarak ortalama (ör. hareketsiz sahnede tanımsız RTA)."""
    acc = defaultdict(list)
    for d in dicts:
        for k, v in d.items():
            if not _nan(v):
                acc[k].append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def _by_condition(scenes: dict) -> dict:
    """meta anahtarlarına göre (ör. lighting=night) ortalama. Projenin ana sorusu bu.
    Metin ve tam sayılar gruplanır; ondalık sayılar (ölçülen oranlar) bilerek gruplanmaz: "crowd": "25%" gibi yazın."""
    groups = defaultdict(lambda: defaultdict(list))
    for e in scenes.values():
        for mk, mv in e["meta"].items():
            if isinstance(mv, (str, int, bool)):
                groups[mk][str(mv)].append(e["values"])
    return {mk: {mv: _mean(vs) for mv, vs in vals.items()} for mk, vals in groups.items()}


def compare_runs(reports: list) -> dict:
    """Birden çok koşuyu karşılaştırır: HER METRİK, tüm koşularda değeri olan AYNI sahnelerin ortalamasıdır.

    Model başarısızlığı 0-1 arası metriklerde 0 olarak bu ortalamaya girer. ATE/Chamfer/AbsRel'de ceza yoktur: o sahne
    herkes için çıkarılır ve kaç sahne kullanıldığı yazılır. Bir koşunun hiç üretmediği metrik diğerlerini etkilemez."""
    labels, seen = [], set()
    for r in reports:                                              # aynı run_id'li koşular birbirini ezmesin
        lab = r["run_id"]
        if lab in seen or sum(x["run_id"] == lab for x in reports) > 1:
            lab = r.get("run_dir") or lab
        base, k = lab, 2
        while lab in seen:
            lab, k = f"{base} #{k}", k + 1
        seen.add(lab)
        labels.append(lab)
    ok_sets = [{n for n in r["scenes"] if n not in r["failed"]} for r in reports]
    common = sorted(set.intersection(*ok_sets)) if ok_sets else []

    has = lambda r, n, k: not _nan(r["scenes"].get(n, {"values": {}})["values"].get(k))
    keys = sorted({k for r in reports for e in r["scenes"].values() for k in e["values"]})
    scenes_for = {}
    for k in keys:
        users = [r for r in reports if any(has(r, n, k) for n in r["scenes"])]
        scenes_for[k] = sorted(n for n in set.intersection(*[set(r["scenes"]) for r in users]) if all(has(r, n, k) for r in users))
    out = {"common_scenes": common, "metric_scenes": scenes_for, "runs": {}, "warnings": []}
    for lab, r, ok in zip(labels, reports, ok_sets):
        mean = {k: float(np.mean([r["scenes"][n]["values"][k] for n in ns])) for k, ns in scenes_for.items()
                if ns and all(has(r, n, k) for n in ns)}
        out["runs"][lab] = {"mean": mean, "n_common": len(common), "n_failed": r["coverage"]["n_failed"],
                            "failed": r["coverage"]["failed"], "kinds": r["coverage"].get("kinds", {}),
                            "penalized": {n: e["penalized"] for n, e in r["scenes"].items() if e.get("penalized")},
                            "n_excluded_for_others": len(ok - set(common))}
    dens = [np.median([e["diagnostics"]["n_points"] for e in r["scenes"].values() if "n_points" in e["diagnostics"]] or [0])
            for r in reports]
    if min(dens, default=0) > 0 and max(dens) > 2 * min(dens):
        out["warnings"].append("nokta sayıları çok farklı (" + ", ".join(f"{l}: {int(d)}" for l, d in zip(labels, dens))
                               + "): Chamfer/F-score yoğun buluta avantaj verir; point_stride değerlerini eşitleyin")
    return out


def _write_csv(path: Path, report: dict) -> None:
    keys = sorted({k for e in report["scenes"].values() for k in e["values"]})
    with open(path, "w", newline="", encoding="utf-8-sig") as f:             # -sig: Excel Türkçe karakterleri doğru açsın
        w = csv.writer(f)
        w.writerow(["scene", *keys, "status"])
        for name, e in report["scenes"].items():
            status = "ok"
            if name in report["failed"]:
                status = f"FAILED ({report['failure_kind'][name]}): {report['failed'][name]}"
            elif e["errors"]:
                status = "ERROR: " + "; ".join(f"{k}: {v}" for k, v in e["errors"].items())
            if e["penalized"]:
                status += " | 0 yazılan: " + " ".join(e["penalized"])
            w.writerow([name, *[f"{e['values'][k]:.6g}" if k in e["values"] else "" for k in keys], status])
        cov = report["coverage"]
        w.writerow(["MEAN", *[f"{report['mean'][k]:.6g}" if k in report["mean"] else "" for k in keys],
                    f"{cov['evaluated']}/{cov['expected']} sahne; {cov['n_failed']} başarısız"])


def print_report(report: dict) -> None:
    keys = [k for k in SUMMARY_KEYS if any(k in e["values"] for e in report["scenes"].values())]
    fmt = lambda v: "-" if _nan(v) else f"{v:9.4f}"
    cell = lambda e, k: fmt(e["values"].get(k)) + ("!" if k in e["penalized"] else " ")
    print(f"\n=== {report['run_id']} ===\n{'sahne':<24}" + "".join(f"{k:>15}" for k in keys))
    for name, e in report["scenes"].items():
        if name in report["failed"]:
            print(f"{name:<24}{KIND_TEXT[report['failure_kind'][name]]}: {report['failed'][name]}")
            if not e["penalized"]:
                continue
        print(f"{name:<24}" + "".join(f"{cell(e, k):>15}" for k in keys))
        for m, why in e["skipped"].items():
            print(f"    (atlandı) {m}: {why}")
        for m, err in e["errors"].items():
            if m != "load":
                print(f"    (HATA) {m}: {err}")
        for w in e["warnings"]:
            print(f"    (uyarı) {w}")
    print(f"{'ORTALAMA':<24}" + "".join(f"{fmt(report['mean'].get(k)) + ' ':>15}" for k in keys))
    cov = report["coverage"]
    if any(e["penalized"] for e in report["scenes"].values()):
        print("'!': model bu sahnede başarısız oldu, değer 0 sayıldı ve ortalamaya girdi.")
    if cov["n_failed"]:
        kinds = ", ".join(f"{n} ({KIND_TEXT[k]})" for n, k in cov["kinds"].items())
        print(f"!! {cov['n_failed']}/{cov['expected']} sahne değerlendirilemedi: {kinds}")
    gaps = {k: v for k, v in report["metric_gaps"].items() if k in keys}
    if gaps:
        print("!! ortalaması tüm sahneleri kapsamayanlar: " + "; ".join(f"{k} (eksik: {', '.join(v)})" for k, v in gaps.items()))
    if report["ignored_on_disk"]:
        print(f"(config'te olmadığı için yok sayılan eski sahneler: {report['ignored_on_disk']})")
    for mk, vals in report["by_condition"].items():
        print(f"\n-- koşula göre: {mk}")
        for mv, d in vals.items():
            print(f"  {mv:<22}" + "".join(f"{fmt(d.get(k)) + ' ':>15}" for k in keys))


def print_comparison(cmp: dict, keys=None) -> None:
    keys = keys or SUMMARY_KEYS
    present = [k for k in keys if any(k in r["mean"] for r in cmp["runs"].values())]
    width = max([24] + [len(x) + 2 for x in cmp["runs"]])
    print("\n=== KARŞILAŞTIRMA (her sütun tüm koşularda aynı sahneler; model başarısızlığı 0-1 metriklerde 0 sayılır) ===")
    print(f"{'koşu':<{width}}" + "".join(f"{k:>14}" for k in present) + f"{'başarısız':>11}")
    for rid, r in cmp["runs"].items():
        print(f"{rid:<{width}}" + "".join(
            f"{'-' if k not in r['mean'] else format(r['mean'][k], '9.4f'):>14}" for k in present) + f"{r['n_failed']:>11}")
    print(f"{'kullanılan sahne sayısı':<{width}}" + "".join(f"{len(cmp['metric_scenes'][k]):>14}" for k in present))
    for rid, r in cmp["runs"].items():
        for n, k in r["kinds"].items():
            print(f"  {rid} / {n}: {KIND_TEXT[k]}")
        for n, ks in r["penalized"].items():
            print(f"  {rid} / {n}: 0 sayılan değerler: {', '.join(ks)}")
    for w in cmp["warnings"]:
        print(f"!! {w}")
