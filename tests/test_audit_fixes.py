"""10.12.2026 düzeltmeleriyle gelen yeni davranışların testleri."""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import evalkit  # noqa: F401
from evalkit.align import Aligner
from evalkit.data import Prediction, Scene
from evalkit.data.conventions import invert_pose
from evalkit.datasets import RealSceneDataset, UnitySyntheticDataset
from evalkit.evaluator import compare_runs, evaluate_run, print_comparison, print_report
from evalkit.metrics.depth import DepthMetric
from evalkit.metrics.pose import ATE, PoseAUC
from evalkit.models.base import ModelAdapter, SetupError
from evalkit.models.dummy import DummyAdapter
from evalkit.models.must3r_adapter import MUSt3RAdapter
from evalkit.models.pixelmap import probe_loader
from evalkit.pipeline import Pipeline
from evalkit.registry import Registry, register
from evalkit.runner import load_config, run_experiment
from evalkit.steps import MaskDynamic
from tools.check_unity_export import check_scene
from tools.make_fake_unity import make


def _cfg(root, run_id="x", model=None, post=None, pre=None, metrics=None):
    return {"run_id": run_id, "dataset": {"name": "unity_synthetic", "root": str(root)}, "pre": pre or [],
            "post": post or [], "model": model or {"name": "dummy", "n_points": 1000},
            "metrics": metrics or ["rra_rta", "pose_auc", "ate", "chamfer", "cost"], "aligner": {}}


def _filter(t):
    return [{"name": "confidence_filter", "threshold": t}]


# ------------------------------------------------------------------ maske / dolgu: modelden bağımsız
def _pad_loader(paths):
    """VGGT-Omega gibi: uzun kenar 64, 16'nın katı, ortadan BEYAZ dolgu, 0..1."""
    ims = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = 64 / max(w, h)
        tw, th = (max(16, round(v * s / 16) * 16) for v in (w, h))
        ims.append(np.asarray(im.resize((tw, th), Image.BICUBIC), np.float32).transpose(2, 0, 1) / 255)
    H, W = max(i.shape[1] for i in ims), max(i.shape[2] for i in ims)
    out = np.ones((len(ims), 3, H, W), np.float32)
    for o, i in zip(out, ims):
        t, l = (H - i.shape[1]) // 2, (W - i.shape[2]) // 2
        o[:, t:t + i.shape[1], l:l + i.shape[2]] = i
    return out


def _crop_loader(paths):
    """MUSt3R gibi: ortadan kare kırpma, -1..1 normalize, dolgu yok."""
    out = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        c = min(w, h)
        im = im.crop(((w - c) // 2, (h - c) // 2, (w + c) // 2, (h + c) // 2)).resize((64, 64), Image.BICUBIC)
        out.append(np.asarray(im, np.float32).transpose(2, 0, 1) / 127.5 - 1)
    return out


def _people_scene(tmp_path, sizes=((400, 300), (300, 400), (480, 270), (900, 300))):
    ims, ms, ds = [], [], []
    for i, (w, h) in enumerate(sizes):
        a = np.full((h, w, 3), (60, 160, 60), np.uint8)
        m = np.zeros((h, w), np.uint8)
        m[int(.3 * h):int(.8 * h), int(.3 * w):int(.45 * w)] = 255
        a[m > 0] = (255, 0, 0)                                  # 'kişi' kırmızı
        d = np.where(m > 0, 4.0, 10.0).astype(np.float32)
        Image.fromarray(a).save(tmp_path / f"i{i}.png")
        Image.fromarray(m).save(tmp_path / f"m{i}.png")
        np.save(tmp_path / f"d{i}.npy", d)
        ims.append(tmp_path / f"i{i}.png"), ms.append(tmp_path / f"m{i}.png"), ds.append(tmp_path / f"d{i}.npy")
    n = len(sizes)
    g = np.tile(np.eye(4), (n, 1, 1))
    g[:, 0, 3] = np.arange(n)
    K = np.stack([[[w, 0, w / 2], [0, w, h / 2], [0, 0, 1.0]] for w, h in sizes])
    return Scene("s", ims, K, gt_poses=g, dynamic_masks=ms, gt_depth=ds)


@pytest.mark.parametrize("loader,lo", [(_pad_loader, 0.0), (_crop_loader, -1.0)])
def test_probe_finds_people_and_padding_for_any_loader(tmp_path, loader, lo):
    sc = _people_scene(tmp_path)
    pm = probe_loader(loader, sc, tmp_path / "probes")
    depths = []
    for i, im in enumerate(loader([str(p) for p in sc.image_paths])):
        v = (np.asarray(im) - lo) / (1 - lo)
        red, white = (v[0] > 0.6) & (v[1] < 0.35), v.min(0) > 0.95
        assert (red & ~pm.dyn[i]).sum() == 0                     # hiçbir kişi pikseli kaçmıyor
        assert (pm.dyn[i] & ~red).mean() < 0.03                  # kenar pikselleri dışında fazlası da yok
        assert (white == pm.pad[i]).all()                        # beyaz kenarın tamamı ve yalnız o
        depths.append(np.where(pm.pad[i], 0, np.where(red, 4.0, 10.0)).astype(np.float32))
    # aynı eşleme GT derinliği de doğru yere taşır: kusursuz derinlik ~0 hata (kenar pikselleri hariç)
    p = Prediction(sc.gt_poses, np.zeros((1, 3), np.float32), np.ones(1, np.float32), depth=np.stack(depths), pixel_map=pm.to_input)
    out = DepthMetric().compute(p, sc)
    assert out["AbsRel"] < 0.03 and out["Depth_valid_frac"] > 0.97


def test_probe_without_masks_still_finds_padding(tmp_path):
    sc = _people_scene(tmp_path)
    sc.dynamic_masks = None
    pm = probe_loader(_pad_loader, sc, tmp_path / "probes")
    assert pm.dyn is None and any(p.any() for p in pm.pad)


# ------------------------------------------------------------------ MUSt3R köprüsü
_EXPORT = '''
import sys, numpy as np
from pathlib import Path
images, out, gt, mode = sys.argv[1:5]
names = sorted(p.name for p in Path(images).iterdir()); n = len(names); g = np.load(gt)
order = np.r_[np.arange(0, n, 3), [i for i in range(n) if i % 3]]          # once anahtar kareler
d = dict(poses=g[order], names=np.array(names)[order], points=np.random.rand(90, 3).astype("f"), confidence=np.ones(90, "f"),
         point_dynamic=np.arange(90) < 30)
if mode == "noname": d.pop("names")
if mode == "nodyn": d.pop("point_dynamic")
if mode == "oom": sys.exit("torch.OutOfMemoryError: CUDA out of memory")
np.savez(out, **d)
'''


def _bridge(tmp_path, mode, mask=False):
    root = make(tmp_path / "veri seti", scenes=(("s", "day", "clear"),))          # boşluklu yol
    sc = UnitySyntheticDataset(root).load("s")
    (tmp_path / "e x.py").write_text(_EXPORT)
    np.save(tmp_path / "gt.npy", sc.gt_poses)
    ad = MUSt3RAdapter(command=f'"{sys.executable}" "{tmp_path / "e x.py"}" {{images}} {{out}} "{tmp_path / "gt.npy"}" {mode}')
    return sc, Pipeline([MaskDynamic()] if mask else [], ad, [])


def test_must3r_poses_are_matched_by_photo_name(tmp_path):
    sc, pipe = _bridge(tmp_path, "ok")
    p = pipe.run(sc)
    assert np.allclose(p.poses, sc.gt_poses) and PoseAUC().compute(p, sc)["AUC@30"] > 0.99
    assert "inference_s" not in p.timing and "peak_mem_mb" not in p.timing        # bildirilmedi: yanlış değer yazılmaz
    assert p.point_dynamic.sum() == 30


def test_must3r_masked_people_make_no_points(tmp_path):
    sc, pipe = _bridge(tmp_path, "ok", mask=True)
    p = pipe.run(sc)
    assert len(p.points) == 60 and not p.point_dynamic.any()


@pytest.mark.parametrize("mode,mask", [("noname", False), ("nodyn", True)])
def test_must3r_incomplete_export_is_refused(tmp_path, mode, mask):
    sc, pipe = _bridge(tmp_path, mode, mask)
    with pytest.raises(SetupError):
        pipe.run(sc)


def _upstream(repo_module):
    """torch + ilgili repo yoksa testi atla."""
    pytest.importorskip("torch")
    return pytest.importorskip(repo_module)


def test_real_must3r_code_end_to_end(tmp_path):
    """MUSt3R'nin gerçek kodu, küçük rastgele ağırlıklarla: sıra, boyutlar, maskeler ve export biçimi."""
    _upstream("must3r.demo.inference")
    import argparse
    import torch
    from must3r.model import Dust3rEncoder, MUSt3R
    enc = "Dust3rEncoder(img_size=(224,224),embed_dim=64,depth=1,num_heads=4)"
    dec = ("MUSt3R(img_size=(224,224),enc_embed_dim=64,embed_dim=48,depth=2,num_heads=4,feedback_type='single_mlp',"
           "memory_mode='kv',landscape_only=False)")
    torch.manual_seed(0)
    torch.save({"args": argparse.Namespace(encoder=enc, decoder=dec), "encoder": eval(enc).state_dict(),
                "decoder": eval(dec).state_dict()}, tmp_path / "w.pth")
    sc = _people_scene(tmp_path)
    script = Path(__file__).resolve().parents[1] / "tools" / "must3r_export.py"
    ad = MUSt3RAdapter(command=f'"{sys.executable}" "{script}" --images {{images}} --probes {{probes}} --out {{out}} '
                               "--weights {weights} --image-size {image_size} --point-stride 1 --device cpu --num-mem-images 3",
                       weights=tmp_path / "w.pth", image_size=224)
    p = Pipeline([], ad, []).run(sc)
    c = p.colors.astype(int)
    red = (c[:, 0] > 150) & (c[:, 1] < 90)
    assert red.any() and (red & ~p.point_dynamic).sum() == 0
    assert p.timing["inference_s"] > 0 and p.depth.shape[0] == 4 and p.pixel_map.shape == (4, 4)
    m = Pipeline([MaskDynamic()], ad, []).run(sc)
    assert not m.point_dynamic.any() and len(m.points) < len(p.points)


# ------------------------------------------------------------------ Unity denetleyicisi: küçük hatalar
def _edit(root, f):
    p = root / "s" / "transforms.json"
    t = json.loads(p.read_text(encoding="utf-8"))
    for fr in t["frames"]:
        f(fr)
    p.write_text(json.dumps(t), encoding="utf-8")


def _turn(deg):
    a = np.radians(deg)
    R = np.eye(4)
    R[0, 0] = R[2, 2] = np.cos(a)
    R[0, 2], R[2, 0] = np.sin(a), -np.sin(a)
    return R


@pytest.mark.parametrize("wrong", [lambda m: m + np.outer([.5, 0, 0, 0], [0, 0, 0, 1]), lambda m: m @ _turn(5),
                                   lambda m: m @ np.diag([-1, -1, 1, 1.0])], ids=["0.5m", "5deg", "upside_down"])
def test_known_points_catch_small_pose_errors(tmp_path, wrong):
    root = make(tmp_path / "d", scenes=(("s", "day", "clear"),))
    assert check_scene(UnitySyntheticDataset(root), "s")[0] == []
    _edit(root, lambda fr: fr.update(c2w=wrong(np.array(fr["c2w"]).reshape(4, 4)).ravel().tolist()))
    assert check_scene(UnitySyntheticDataset(root), "s")[0]


def test_checker_says_when_known_points_are_missing(tmp_path):
    root = make(tmp_path / "d", scenes=(("s", "day", "clear"),))
    _edit(root, lambda fr: fr.pop("check_points"))
    problems, notes = check_scene(UnitySyntheticDataset(root), "s")
    assert not problems and any("check_points yok" in n for n in notes)


# ------------------------------------------------------------------ koşu klasörleri
def test_changed_settings_get_numbered_folders_and_same_settings_resume(tmp_path):
    root, out = make(tmp_path / "d"), tmp_path / "r"
    a = run_experiment(_cfg(root), out)
    assert run_experiment(_cfg(root), out) == a == out / "x"                                    # aynı ayar: aynı klasör
    b = run_experiment(_cfg(root, model={"name": "dummy", "n_points": 500}), out)
    c = run_experiment(_cfg(root, model={"name": "dummy", "n_points": 600}), out)
    assert (b.name, c.name) == ("x_1", "x_2")
    assert load_config(c / "config.yaml")["run_id"] == "x_2" == evaluate_run(c)["run_id"]
    assert run_experiment(_cfg(root, model={"name": "dummy", "n_points": 500}), out) == b        # eski ayara dönüş
    assert len(Prediction.load(a / "plaza_day" / "prediction.npz").points) == 1000              # ilk sonuç bozulmadı


def test_only_post_changed_reuses_raw_without_running_the_model(tmp_path, monkeypatch):
    root, out = make(tmp_path / "d"), tmp_path / "r"
    a = run_experiment(_cfg(root, post=_filter(0.3)), out)

    def no_gpu(self, scene):
        raise AssertionError("model çalışmamalıydı")
    monkeypatch.setattr(DummyAdapter, "_predict", no_gpu)
    b = run_experiment(_cfg(root, post=_filter(0.8)), out)
    n = [len(Prediction.load(d / "plaza_day" / "prediction.npz").points) for d in (a, b)]
    assert b.name == "x_1" and n == [700, 200] and not (b / "errors.json").exists()
    rep = evaluate_run(b, reprocess=True)                                                      # ham tahmin x klasöründe bulunur
    assert not rep["failed"] and not rep["scenes"]["plaza_day"]["warnings"]


def test_config_comments_survive(tmp_path):
    root = make(tmp_path / "d")
    import yaml
    f = tmp_path / "c.yaml"
    f.write_text("# açıklama: şğı\n" + yaml.safe_dump(_cfg(root), sort_keys=False).replace("run_id: x", "run_id: x  # not"),
                 encoding="utf-8")
    run_experiment(load_config(f), tmp_path / "r", config_path=f)
    cfg = load_config(f)
    cfg["post"] = _filter(0.5)
    f.write_text(f.read_text(encoding="utf-8").replace("post: []", "post: [{name: confidence_filter, threshold: 0.5}]"), encoding="utf-8")
    d = run_experiment(cfg, tmp_path / "r", config_path=f)
    text = (d / "config.yaml").read_text(encoding="utf-8")
    assert "şğı" in text and "run_id: x_1  # not" in text


# ------------------------------------------------------------------ cezalar
if "_fails" not in Registry.names("model"):
    @register("model", "_fails")
    class _Fails(ModelAdapter):
        """plaza_night'ta `how` türünde başarısız olur."""

        def __init__(self, how):
            self.how, self.ok = how, DummyAdapter(n_points=1000, point_noise=0.01)

        def _predict(self, sc):
            if sc.name == "plaza_night":
                if self.how == "crash":
                    raise RuntimeError("boom")
                if self.how == "oom":
                    raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
                if self.how == "setup":
                    raise ModuleNotFoundError("No module named 'x'")
                if self.how == "empty":
                    return self.ok._predict(sc).select_points(np.zeros(1000, bool))
            return self.ok._predict(sc)


def _rep(tmp_path, how):
    root = tmp_path / "d"
    if not root.exists():
        make(root)
    return evaluate_run(run_experiment(_cfg(root, how, model={"name": "_fails", "how": how}), tmp_path / "r"))


def test_model_failure_scores_zero_on_bounded_metrics_only(tmp_path, capsys):
    r = _rep(tmp_path, "crash")
    v = r["scenes"]["plaza_night"]["values"]
    assert v["AUC@30"] == v["RRA@30"] == v["F@0.05"] == 0 and "ATE" not in v and "Chamfer" not in v
    assert np.isclose(r["mean"]["AUC@30"], 2 / 3, atol=0.01) and r["metric_gaps"]["ATE"] == ["plaza_night"]
    assert r["by_condition"]["lighting"]["night"]["AUC@30"] == 0                 # başarısız sahne koşul tablosunda da görünür
    e = _rep(tmp_path, "empty")
    v = e["scenes"]["plaza_night"]["values"]
    assert v["F@0.05"] == 0 and v["AUC@30"] > 0.9 and "Chamfer" not in v         # pozlar sağlam: yalnız nokta metrikleri 0
    print_report(r), print_report(e), print_comparison(compare_runs([r, e]))
    assert "0 sayıldı" in capsys.readouterr().out


@pytest.mark.parametrize("how", ["oom", "setup"])
def test_memory_and_setup_problems_are_labelled_not_penalised(tmp_path, how):
    r = _rep(tmp_path, how)
    assert r["failure_kind"] == {"plaza_night": how} and not r["scenes"]["plaza_night"]["values"]
    assert r["mean"]["AUC@30"] > 0.99 and r["metric_gaps"]["AUC@30"] == ["plaza_night"]


def test_comparison_counts_failure_for_bounded_and_shares_scenes_for_errors(tmp_path):
    crash, good = _rep(tmp_path, "crash"), _rep(tmp_path, "none")
    c = compare_runs([crash, good])
    assert c["metric_scenes"]["AUC@30"] == ["plaza_day", "plaza_night", "plaza_rain"]
    assert c["metric_scenes"]["ATE"] == ["plaza_day", "plaza_rain"]
    assert c["runs"]["crash"]["mean"]["AUC@30"] < 0.7 < c["runs"]["none"]["mean"]["AUC@30"]


def test_metric_the_model_never_produces_is_not_penalised(tmp_path):
    """Derinlik vermeyen model bir sahnede çökerse Delta1=0 yazılmaz."""
    root = make(tmp_path / "d")
    for s in ("plaza_day", "plaza_night", "plaza_rain"):
        f = root / s / "transforms.json"
        t = json.loads(f.read_text(encoding="utf-8"))
        np.save(root / s / "d.npy", np.ones((64, 96), np.float32))
        for fr in t["frames"]:
            fr["depth"] = "d.npy"
        f.write_text(json.dumps(t), encoding="utf-8")
    cfg = _cfg(root, "nd", model={"name": "_fails", "how": "crash"}, metrics=["pose_auc", "depth"])
    r = evaluate_run(run_experiment(cfg, tmp_path / "r"))
    assert "Delta1" not in r["mean"] and r["scenes"]["plaza_night"]["values"]["AUC@30"] == 0


def test_partial_evaluation_does_not_overwrite_full_report(tmp_path):
    root = make(tmp_path / "d")
    d = run_experiment(_cfg(root), tmp_path / "r")
    evaluate_run(d), evaluate_run(d, scenes=["plaza_day"])
    assert len(json.loads((d / "metrics.json").read_text(encoding="utf-8"))["scenes"]) == 3
    assert (d / "metrics_partial.json").exists()


# ------------------------------------------------------------------ hizalama / veri
def test_cameras_on_the_wrong_side_of_a_statue_are_caught():
    """Sırasız 8 fotoğraf; model her kamerayı heykelin karşı tarafına koyuyor ama bakış yönünü koruyor."""
    a = np.random.default_rng(3).permutation(8) * np.pi / 4
    g = np.tile(np.eye(4), (8, 1, 1))
    g[:, 0, 3], g[:, 2, 3] = 5 * np.cos(a), 5 * np.sin(a)
    for i in range(8):
        f = -g[i, :3, 3] / 5
        g[i, :3, :3] = np.stack([np.cross([0, 1, 0], f), [0, 1, 0], f], 1)
    g[:, 1, 3] = np.random.default_rng(4).uniform(-1, 1, 8)
    q = g.copy()
    q[:, :3, 3] *= -1
    sc = Scene("s", [], np.zeros((8, 3, 3)), gt_poses=g)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        al = Aligner().align(Prediction(q, np.random.rand(50, 3).astype(np.float32), np.ones(50, np.float32)), sc)
    assert al.info["sim3_scale"] > 0 and al.info["orientation_conflict"] and w


def test_ate_does_not_depend_on_photo_order():
    rng = np.random.default_rng(0)
    g = np.tile(np.eye(4), (9, 1, 1))
    g[:, :3, 3] = rng.normal(size=(9, 3))
    p = g.copy()
    p[:, :3, 3] += rng.normal(size=(9, 3)) * .1
    ate = lambda ix: ATE().compute(Prediction(p[ix], np.zeros((1, 3), "f"), np.ones(1, "f")),
                                   Scene("s", [], np.zeros((9, 3, 3)), gt_poses=g[ix]))["ATE"]
    assert np.isclose(ate(np.arange(9)), ate(rng.permutation(9)))


def test_sideways_phone_photo_is_turned_upright_with_its_mask(tmp_path):
    for k in ("images", "masks"):
        (tmp_path / "s" / k).mkdir(parents=True)
    a = np.zeros((30, 40, 3), np.uint8)
    a[:, :8] = 255                                              # dosyada sol şerit
    im = Image.fromarray(a)
    ex = im.getexif()
    ex[0x0112] = 6
    im.save(tmp_path / "s" / "images" / "a.png", exif=ex)
    Image.fromarray(a[..., 0]).save(tmp_path / "s" / "masks" / "a.png")
    sc = RealSceneDataset(tmp_path).load("s")
    up = sc.load_image(0)
    assert up.shape == (40, 30, 3) and sc.current_size(0) == (30, 40)
    assert ((up[..., 0] > 0) == sc.load_mask(0)).all()


def test_non_rotation_pose_is_rejected():
    q = np.tile(np.eye(4), (3, 1, 1))
    q[:, :3, :3] *= 2
    with pytest.raises(AssertionError, match="dönme"):
        Prediction(q, np.zeros((1, 3), np.float32), np.ones(1, np.float32)).check()


def test_grouped_run_keeps_notes_and_pixel_map():
    from evalkit.steps import StitchGroups
    e = np.tile(np.eye(4), (5, 1, 1))
    e[:, :3, 3] = np.random.default_rng(0).normal(size=(5, 3))
    mk = lambda ix, n: Prediction(e[ix], np.random.rand(9, 3).astype("f"), np.ones(9, "f"), info={"note": n},
                                  depth=np.ones((4, 2, 2), "f"), pixel_map=np.array(ix)[:, None] * np.ones((1, 4)))
    g = [[0, 1, 2, 3], [1, 2, 3, 4]]
    out = StitchGroups().apply(Prediction.concat([mk(g[0], "a"), mk(g[1], "b")], g), Scene("s", [], np.zeros((5, 3, 3))))
    assert [x["note"] for x in out.info["groups"]] == ["a", "b"] and out.pixel_map[:, 0].tolist() == [0, 1, 2, 3, 4]
