"""Unity export doğrulayıcı: ekibin gerçek export'u beklenen biçime uyuyor mu?

    python tools/check_unity_export.py data/unity [--scene plaza_day]

Denetler: dosyaların varlığı, c2w matrislerinin geçerliliği (ölçek/yansıma), K ve görüntü boyutu, maske ve
derinlik boyutları. Poz hataları üç yoldan aranır:
  1. ham matris: alt satır 0 0 0 1 mi, eksenler aynalı mı (düzeltmeden önce)
  2. HER kamera ayrı ayrı GT noktalarını görüyor mu (hepsinin birleşimi yanlış pozu gizler)
  3. `check_points`: Unity'nin verdiği bilinen dünya noktaları doğru piksele düşüyor mu. Küçük kayma ve dönmeleri yalnız
     bu yakalar; export'a eklenmesi önemle önerilir (Unity kodu: README bölüm 5).
Derinlik ve maske: GT noktaları kameralara düşürülüp dışa aktarılan derinlikle karşılaştırılır. Baş aşağı derinlik, yanlış
uzaklık türü (ışın boyunca), yanlış birim, gökyüzüne yazılmış uzak düzlem ve baş aşağı maske böyle aranır.
Hata bulunursa çıkış kodu 1.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evalkit  # noqa: E402,F401
from evalkit.data.conventions import UNITY_POINT_FLIP  # noqa: E402
from evalkit.datasets import UnitySyntheticDataset  # noqa: E402
from evalkit.metrics.reconstruction import visible_gt_mask  # noqa: E402
from evalkit.surface import project_points  # noqa: E402
from evalkit.console import safe_console  # noqa: E402


MIN_VISIBLE = 0.05        # ortanca kameranın görmesi gereken en az GT noktası oranı
MAX_PIXEL_ERR = 2.0
MAX_DEPTH_ERR = 0.03       # ortanca göreli derinlik farkı


def _check_points_error(ds, name, sc):
    """Bilinen noktaların piksel hataları (kameranın arkasındaysa inf). Export'ta yoksa None."""
    frames = json.loads((ds.root / name / "transforms.json").read_text(encoding="utf-8-sig"))["frames"]
    err = []
    for i, f in enumerate(frames):
        for cp in f.get("check_points") or []:
            X = np.asarray(cp["world"], float) * UNITY_POINT_FLIP
            x, y, z = (X - sc.gt_poses[i, :3, 3]) @ sc.gt_poses[i, :3, :3]
            K = sc.K[i]
            err.append(np.inf if z <= 0 else np.hypot(K[0, 0] * x / z + K[0, 2] - cp["pixel"][0],
                                                      K[1, 1] * y / z + K[1, 2] - cp["pixel"][1]))
    return np.array(err) if err else None


def _depth_and_mask(sc, problems, notes):
    """Dışa aktarılan derinlik ve maskeyi, kameralara düşürülen GT noktalarıyla karşılaştırır."""
    cell, variants, far, front = 4, {"as_is": [], "flip": [], "ray": []}, [], {"as_is": [], "flip": []}
    for i in range(len(sc)):
        g = np.load(sc.gt_depth[i]).astype(np.float64)
        w, h = sc.original_size(i)
        if g.shape != (h, w):
            problems.append(f"kare {i}: GT derinlik {g.shape} != görüntü {(h, w)}")
            return
        z, cnt = project_points(sc, i, cell)
        ys, xs = (np.minimum(np.arange(n) * cell + cell // 2, m - 1) for n, m in zip(z.shape, (h, w)))
        pick = lambda a: a[np.ix_(ys, xs)]
        K = sc.K[i]
        ray = np.sqrt(1 + ((xs - K[0, 2]) / K[0, 0])[None] ** 2 + ((ys - K[1, 2]) / K[1, 1])[:, None] ** 2)
        m = sc.load_mask(i) if sc.dynamic_masks else None
        mask = np.zeros(z.shape, bool) if m is None else pick(m)
        d, known = pick(g), cnt >= 3
        use = known & ~mask
        for k, dk in (("as_is", d), ("flip", pick(g[::-1])), ("ray", d / ray)):
            ok = use & (dk > 0)
            if ok.sum() >= 30:
                variants[k].append(np.median(dk[ok] / z[ok]))
                variants.setdefault(k + "_err", []).append(np.median(np.abs(dk[ok] / z[ok] - 1)))
        top = g.max()
        if top > 0:
            at_top = pick(g) >= 0.999 * top
            # en uzak değer çok sayıda pikselde sabit ve orada hiç GT noktası yok: gökyüzüne uzak düzlem yazılmış
            if at_top.mean() > 0.01 and (cnt[at_top] == 0).mean() > 0.8 and top < sc.max_depth:
                far.append(top)
        if m is not None and m.any() and not m.all():
            infront = known & (d > 0) & (d < 0.85 * z)
            for k, mk in (("as_is", mask), ("flip", pick(m[::-1]))):
                union = (infront | (mk & known)).sum()
                if union >= 10:
                    front[k].append((infront & mk).sum() / union)
    if not variants["as_is"]:
        notes.append("GT noktaları derinliği denetlemek için çok seyrek")
        return
    e = {k: float(np.median(variants[k + "_err"])) if variants[k] else np.inf for k in ("as_is", "flip", "ray")}
    notes.append(f"derinlik ile GT noktaları arasındaki ortanca fark: %{100 * e['as_is']:.1f}")
    if e["as_is"] > MAX_DEPTH_ERR:
        ratio = float(np.median(variants["as_is"]))
        why = ("baş aşağı yazılmış (ilk satır ÜST olmalı)" if e["flip"] < 0.5 * e["as_is"] and e["flip"] < 0.1 else
               "ışın boyunca ölçülmüş (kameranın baktığı yöndeki z uzaklığı olmalı)" if e["ray"] < 0.5 * e["as_is"] and e["ray"] < 0.1 else
               f"birimi yanlış olabilir (yaklaşık {ratio:.3g} kat)" if not 0.5 < ratio < 2 else "K, poz ya da derinlik yanlış")
        problems.append(f"GT derinlik GT noktalarıyla uyuşmuyor (%{100 * e['as_is']:.0f}): {why}")
    elif front["as_is"]:
        a, f = float(np.median(front["as_is"])), float(np.median(front["flip"] or [0]))
        notes.append(f"maske ile öndeki nesnelerin örtüşmesi: {a:.2f}")
        if a < 0.5 or f > a + 0.1:
            problems.append("maskeler öndeki hareketli nesnelerle örtüşmüyor" + (": baş aşağı yazılmış olabilir" if f > a + 0.1 else ""))
    if far:
        problems.append(f"gökyüzüne uzak düzlem değeri yazılmış görünüyor ({np.median(far):.1f}): gökyüzü 0 olmalı ya da "
                        "transforms.json'a \"far\" ekleyin")


def check_scene(ds, name):
    problems, notes = [], []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                        # aynı sorunlar aşağıda raporlanıyor
            sc = ds.load(name)
    except Exception as e:
        return [f"yüklenemedi: {e!r}"], notes
    n = len(sc)
    missing = [str(p) for p in sc.image_paths if not Path(p).exists()]
    if missing:
        problems.append(f"{len(missing)} görüntü dosyası yok (ilk: {missing[0]})")
        return problems, notes
    for i in range(n):
        w, h = sc.original_size(i)
        K = sc.K[i]
        if not (0 < K[0, 0] and 0 < K[1, 1] and 0 <= K[0, 2] <= w and 0 <= K[1, 2] <= h):
            problems.append(f"kare {i}: K ({K[0,0]:.1f},{K[1,1]:.1f},{K[0,2]:.1f},{K[1,2]:.1f}) görüntü {w}x{h} ile uyumsuz")
            break
    if sc.dynamic_masks:
        for i, m in enumerate(sc.dynamic_masks):
            if m is not None and not Path(m).exists():
                problems.append(f"maske yok: {m}")
                break
            if m is not None and sc.load_mask(i).shape != sc.original_size(i)[::-1]:
                problems.append(f"kare {i}: maske boyutu görüntüyle aynı değil")
                break
    if sc.gt_points is not None and len(sc.gt_points):
        vis = np.array([visible_gt_mask(sc.subset([i]), sc.gt_points).mean() for i in range(n)])
        notes.append(f"bir kameranın gördüğü GT noktası oranı: ortanca {np.median(vis):.2f}, en az {vis.min():.2f}")
        if np.median(vis) < MIN_VISIBLE:
            problems.append(f"kameraların çoğu GT noktalarını görmüyor (ortanca %{100 * np.median(vis):.0f}): poz ters "
                            "(world-to-camera) yazılmış ya da nokta/poz koordinat sistemleri farklı olabilir")
        elif (vis == 0).any():
            notes.append(f"hiç GT noktası görmeyen kareler: {np.where(vis == 0)[0].tolist()[:10]} (beklenmiyorsa kontrol edin)")
    else:
        notes.append("points.npy yok (Chamfer/F-score atlanır)")
    if sc.gt_depth:
        missing = [str(p) for p in sc.gt_depth if not Path(p).exists()]
        if missing:
            problems.append(f"{len(missing)} derinlik dosyası yok (ilk: {missing[0]})")
        elif sc.gt_points is not None and len(sc.gt_points) and not problems:     # poz yanlışken derinlik karşılaştırması anlamsız
            _depth_and_mask(sc, problems, notes)
    elif any(f.get("depth") for f in json.loads((ds.root / name / "transforms.json").read_text(encoding="utf-8-sig"))["frames"]):
        problems.append("bazı karelerde \"depth\" yok: GT derinlik ya her karede olmalı ya hiçbirinde")
    else:
        notes.append("GT derinlik yok: gökyüzü points.npy'den yaklaşık bulunur, AbsRel/δ hesaplanmaz")
    err = _check_points_error(ds, name, sc)
    if err is None:
        notes.append("check_points yok: küçük poz hataları (birkaç derece, yarım metre) bu denetimle YAKALANAMAZ")
    else:
        notes.append(f"bilinen noktalar: {len(err)} adet, ortanca piksel hatası {np.median(err):.2f}")
        if np.median(err) > MAX_PIXEL_ERR:
            problems.append(f"bilinen noktalar yanlış piksele düşüyor (ortanca {np.median(err):.1f} px): poz, K veya piksel "
                            "ekseni (Unity'de y aşağıdan başlar) yanlış")
        elif (err > MAX_PIXEL_ERR).any():
            notes.append(f"{int((err > MAX_PIXEL_ERR).sum())} bilinen nokta {MAX_PIXEL_ERR:g} pikselden fazla sapıyor")
    c = sc.gt_poses[:, :3, 3]
    if np.ptp(c, axis=0).max() < 1e-6:
        notes.append("kamera hareketsiz: ölçek belirsiz, RTA tanımsız")
    notes.append(f"{n} kare, boyut {sc.original_size(0)}")
    return problems, notes


if __name__ == "__main__":
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--scene")
    a = ap.parse_args()
    root = Path(a.root)
    if not root.exists():
        sys.exit(f"{root} yok — Unity export'u henüz bu makinede değil.")
    ds = UnitySyntheticDataset(root)
    bad = 0
    for name in ([a.scene] if a.scene else ds.scenes()):
        probs, notes = check_scene(ds, name)
        print(f"[{'HATA' if probs else 'ok'}] {name}")
        for t in notes:
            print(f"    - {t}")
        for t in probs:
            print(f"    ! {t}")
        bad += bool(probs)
    sys.exit(1 if bad else 0)
