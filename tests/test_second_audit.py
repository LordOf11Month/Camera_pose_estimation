"""İkinci denetim (10.12.2026): gökyüzü, değişen veri, Unity derinlik/maske denetimi, dosya biçimleri, EXIF, ceza ve klasörler."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image
from plaza import perfect_prediction, render

import evalkit  # noqa: F401
from evalkit.align import Aligner
from evalkit.data import DataError, Prediction, Scene
from evalkit.datasets import RealSceneDataset, UnitySyntheticDataset
from evalkit.evaluator import evaluate_run
from evalkit.metrics import Chamfer, DepthMetric
from evalkit.models.base import ModelAdapter
from evalkit.models.dummy import DummyAdapter
from evalkit.models.must3r_adapter import MUSt3RAdapter
from evalkit.registry import Registry, register
from evalkit.runner import run_experiment
from evalkit.steps import StitchGroups
from tools.check_unity_export import check_scene
from tools.make_fake_unity import make

ROOT = Path(__file__).resolve().parents[1]
ONE = (("s", "day", "clear"),)


def _cfg(root, run_id="x", model=None, post=None, metrics=None):
    return {"run_id": run_id, "dataset": {"name": "unity_synthetic", "root": str(root)}, "pre": [], "post": post or [],
            "model": model or {"name": "dummy", "n_points": 400},
            "metrics": metrics or ["rra_rta", "pose_auc", "ate", "rpe", "chamfer"], "aligner": {}}


def _filter(t):
    return [{"name": "confidence_filter", "threshold": t}]


def _edit(root, f, scene="s", enc="utf-8"):
    p = root / scene / "transforms.json"
    t = json.loads(p.read_text(encoding="utf-8"))
    f(t)
    p.write_text(json.dumps(t), encoding=enc)


# ------------------------------------------------------------------ gökyüzü
def _score(sc, pred, metric):
    return metric.compute(Aligner().align(pred, sc), sc)


@pytest.mark.parametrize("with_depth", [True, False], ids=["gt_depth", "points_only"])
def test_sky_does_not_change_chamfer(tmp_path, with_depth):
    sc = UnitySyntheticDataset(render(tmp_path)).load("p")
    preds = [perfect_prediction(sc, d) for d in (15, 100)]
    masked = perfect_prediction(sc, 30, use_masks=True)
    if not with_depth:
        sc.gt_depth = None
    near, far = (_score(sc, p, Chamfer()) for p in preds)
    raw = _score(sc, preds[1], Chamfer(ignore_sky=False))
    assert raw["Chamfer"] > 2 and near["Sky_point_frac"] > 0.05
    if not with_depth:                                                # yaklaşık yöntem: ufuk çizgisinde birkaç gökyüzü pikseli kalır
        assert far["Chamfer"] < 0.1 * raw["Chamfer"]
    else:
        assert far["Chamfer"] < 0.15 and abs(near["Chamfer"] - far["Chamfer"]) < 1e-3
        # maskelemenin etkisi artık görünüyor
        assert _score(sc, masked, Chamfer())["Chamfer_acc"] < 0.6 * near["Chamfer_acc"]


def test_perfect_model_gets_perfect_depth_even_if_sky_is_the_far_plane(tmp_path):
    sc = UnitySyntheticDataset(render(tmp_path, sky=999.9)).load("p")
    out = _score(sc, perfect_prediction(sc, 30), DepthMetric())
    assert out["AbsRel"] < 1e-4 and out["Delta1"] == 1.0


# ------------------------------------------------------------------ Unity derinlik / maske denetimi
def _ray(g, K):
    h, w = g.shape
    u, v = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5)
    return g * np.sqrt(1 + ((u - K[0, 2]) / K[0, 0]) ** 2 + ((v - K[1, 2]) / K[1, 1]) ** 2)


@pytest.mark.parametrize("name,depth,mask,word", [
    ("ok", None, None, None), ("ray", _ray, None, "ışın"), ("flip", lambda g, K: g[::-1], None, "baş aşağı"),
    ("cm", lambda g, K: g * 100, None, "birimi"), ("mask_flip", None, lambda m: m[::-1].copy(), "maske"),
    ("mask_inverted", None, lambda m: 255 - m, None), ("far", lambda g, K: np.where(g == 0, 499.5, g), None, "uzak düzlem")])
def test_checker_reads_depth_and_masks(tmp_path, name, depth, mask, word):
    ds = UnitySyntheticDataset(render(tmp_path))
    sc = ds.load("p")
    for i in range(len(sc)):
        if depth:
            np.save(sc.gt_depth[i], depth(np.load(sc.gt_depth[i]), sc.K[i]).astype(np.float32))
        if mask:
            Image.fromarray(mask(np.asarray(Image.open(sc.dynamic_masks[i])))).save(sc.dynamic_masks[i])
    problems, _ = check_scene(ds, "p")
    assert bool(problems) == (name != "ok"), problems
    if word:
        assert any(word in p for p in problems), problems


# ------------------------------------------------------------------ dosya biçimleri
def test_windows_paths_and_bom_are_read(tmp_path):
    root = make(tmp_path, scenes=ONE)
    _edit(root, lambda t: [f.update(file=f["file"].replace("/", "\\"), mask=f["mask"].replace("/", "\\")) for f in t["frames"]],
          enc="utf-8-sig")
    assert check_scene(UnitySyntheticDataset(root), "s")[0] == []


def test_decimal_comma_is_explained(tmp_path):
    root = make(tmp_path, scenes=ONE)
    _edit(root, lambda t: [f.update(c2w=f["c2w"] * 2) for f in t["frames"]])
    with pytest.raises(DataError, match="InvariantCulture"):
        UnitySyntheticDataset(root).load("s")


def test_log_file_in_western_encoding_does_not_crash(tmp_path):
    root = make(tmp_path / "d", scenes=ONE)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(_cfg(root)), encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="cp1252")
    for cmd in (["run.py", "--config", str(tmp_path / "c.yaml"), "--out", str(tmp_path / "r")], ["evaluate.py", str(tmp_path / "r/x")],
                ["tools/check_unity_export.py", str(root)]):
        assert subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, capture_output=True).returncode == 0


def test_metrics_json_is_valid_json(tmp_path):
    root = make(tmp_path / "d", scenes=ONE)
    _still(root, "s")
    d = run_experiment(_cfg(root), tmp_path / "r")
    evaluate_run(d)

    def no(x):
        raise ValueError(x)
    json.loads((d / "metrics.json").read_text(encoding="utf-8"), parse_constant=no)


# ------------------------------------------------------------------ değişen veri, yarıda kalan / başarısız koşular
def test_new_photos_in_same_folder_are_noticed(tmp_path):
    root, out = make(tmp_path / "d", scenes=ONE), tmp_path / "r"
    d = run_experiment(_cfg(root), out)
    make(root, scenes=ONE, seed=9)
    rep = evaluate_run(d)
    assert rep["failure_kind"] == {"s": "data"} and not rep["scenes"]["s"]["values"]         # eski tahmin yeni GT ile ölçülmez
    assert evaluate_run(run_experiment(_cfg(root), out))["mean"]["AUC@30"] > 0.99


if "_flaky" not in Registry.names("model"):
    @register("model", "_flaky")
    class _Flaky(ModelAdapter):
        plan, calls = {}, []

        def _predict(self, sc):
            _Flaky.calls.append(sc.name)
            e = _Flaky.plan.get(sc.name)
            if e is not None:
                raise e
            sc.materialize(Path(_Flaky.tmp) / "m")
            return DummyAdapter(n_points=200)._predict(sc)


def _flaky(tmp_path, **plan):
    _Flaky = Registry._store["model"]["_flaky"]
    _Flaky.plan, _Flaky.calls, _Flaky.tmp = plan, [], tmp_path
    return _Flaky


def test_errors_survive_a_killed_session(tmp_path):
    root = make(tmp_path / "d")
    _flaky(tmp_path, plaza_day=RuntimeError("boom"), plaza_night=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run_experiment(_cfg(root, model={"name": "_flaky"}), tmp_path / "r")
    rep = evaluate_run(tmp_path / "r" / "x")
    assert rep["failure_kind"]["plaza_day"] == "model" and rep["failure_kind"]["plaza_night"] == "not_run"


def test_failed_overwrite_keeps_the_earlier_result(tmp_path):
    root, cfg = make(tmp_path / "d", scenes=ONE), None
    cfg = _cfg(root, model={"name": "_flaky"})
    _flaky(tmp_path)
    run_experiment(cfg, tmp_path / "r")
    _flaky(tmp_path, s=RuntimeError("CUDA out of memory"))
    rep = evaluate_run(run_experiment(cfg, tmp_path / "r", overwrite=True))
    assert not rep["failed"] and any("önceki geçerli sonuç" in w for w in rep["scenes"]["s"]["warnings"])


def test_broken_photo_is_not_the_models_fault(tmp_path):
    root = make(tmp_path / "d")
    (root / "plaza_night" / "images" / "000003.png").write_bytes(b"not a png")
    _flaky(tmp_path)
    rep = evaluate_run(run_experiment(_cfg(root, model={"name": "_flaky"}), tmp_path / "r"))
    assert rep["failure_kind"] == {"plaza_night": "data"} and not rep["scenes"]["plaza_night"]["values"]


def test_chain_of_post_only_runs_never_reruns_the_model(tmp_path):
    root = make(tmp_path / "d")
    go = lambda t: run_experiment(_cfg(root, model={"name": "_flaky"}, post=_filter(t)), tmp_path / "r")
    _flaky(tmp_path, plaza_night=RuntimeError("CUDA out of memory"))
    go(.1)
    f = _flaky(tmp_path)
    go(.2)
    assert f.calls == ["plaza_night"]                                  # yalnız eksik olan
    f.calls = []
    d = go(.3)
    assert f.calls == [] and d.name == "x_2" and not evaluate_run(d, reprocess=True)["failed"]


# ------------------------------------------------------------------ sabit kamera: ceza ve etiket
def _still(root, scene):
    def f(t):
        for fr in t["frames"]:
            fr["c2w"][3], fr["c2w"][7], fr["c2w"][11] = 5, 1.5, 0
            fr.pop("check_points", None)
    _edit(root, f, scene)


def test_crash_on_still_camera_gets_no_zero_for_undefined_metrics(tmp_path):
    root = make(tmp_path / "d", scenes=(("a", "day", "clear"), ("still", "day", "clear")))
    _still(root, "still")
    _flaky(tmp_path, still=RuntimeError("boom"))
    v = evaluate_run(run_experiment(_cfg(root, model={"name": "_flaky"}), tmp_path / "r"))["scenes"]["still"]["values"]
    assert v["AUC@30"] == 0 and "F@0.05" not in v


def test_nearly_still_colmap_scene_does_not_blame_a_correct_model(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    g = np.tile(np.eye(4), (6, 1, 1))
    g[:, :3, 3] = rng.normal(size=(6, 3)) * .002                      # 5 m'lik sahnede 2 mm titreme
    root = make(tmp_path / "d", scenes=ONE, n_frames=6)
    real = UnitySyntheticDataset.load

    def colmap_like(self, name):
        sc = real(self, name)
        sc.gt_poses, sc.gt_points = g, None
        return sc
    monkeypatch.setattr(UnitySyntheticDataset, "load", colmap_like)
    monkeypatch.setattr(DummyAdapter, "_predict", lambda self, sc: Prediction(
        g.copy(), rng.uniform(-5, 5, (500, 3)).astype("f"), np.ones(500, "f")))
    e = evaluate_run(run_experiment(_cfg(root), tmp_path / "r"))["scenes"]["s"]
    assert not e["errors"] and "rpe" in e["skipped"] and e["values"]["ATE_norm"] < 1e-6


# ------------------------------------------------------------------ EXIF
@pytest.mark.parametrize("wh", [(40, 30), (40, 40)], ids=["rect", "square"])
@pytest.mark.parametrize("code", range(1, 9))
def test_mask_follows_photo_for_every_exif_code(tmp_path, code, wh):
    for k in ("images", "masks"):
        (tmp_path / "s" / k).mkdir(parents=True)
    a = np.zeros((wh[1], wh[0], 3), np.uint8)
    a[:8, :13] = 255
    im = Image.fromarray(a)
    ex = im.getexif()
    ex[0x0112] = code
    im.save(tmp_path / "s/images/a.png", exif=ex)
    Image.fromarray(a[..., 0]).save(tmp_path / "s/masks/a.png")
    sc = RealSceneDataset(tmp_path).load("s")
    assert ((sc.load_image(0)[..., 0] > 0) == sc.load_mask(0)).all()


def test_already_upright_mask_is_left_alone_and_wrong_shape_is_explained(tmp_path):
    for k in ("images", "masks"):
        (tmp_path / "s" / k).mkdir(parents=True)
    im = Image.fromarray(np.zeros((30, 40, 3), np.uint8))
    ex = im.getexif()
    ex[0x0112] = 6
    im.save(tmp_path / "s/images/a.png", exif=ex)                    # dik hali 30x40
    up = np.zeros((40, 30), np.uint8)
    up[:5] = 255
    Image.fromarray(up).save(tmp_path / "s/masks/a.png")
    sc = RealSceneDataset(tmp_path).load("s")
    assert (sc.load_mask(0) == (up > 0)).all()
    im.save(tmp_path / "s/images/a.png", exif=Image.Exif())          # EXIF yok, maske ters boyutlu
    with pytest.raises(DataError, match="ters"):
        RealSceneDataset(tmp_path).load("s").load_mask(0)


# ------------------------------------------------------------------ farklı boyutlu fotoğraflar: derinlik ve nokta kaynağı
def test_size_filler_is_not_counted_in_depth_valid_frac(tmp_path):
    np.save(tmp_path / "d.npy", np.full((60, 90), 2.0, np.float32))
    from evalkit.data.prediction import pad_stack
    d = pad_stack([np.full((40, 40), 2, "f"), np.full((40, 60), 2, "f")])      # ilk foto ortadan kare kırpılmış
    crop = [1 / 60, 1 / 6, 1 / 40, 0]
    sc = Scene("s", [], np.tile(np.eye(3), (2, 1, 1)), gt_depth=[tmp_path / "d.npy"] * 2)
    p = Prediction(np.tile(np.eye(4), (2, 1, 1)), np.zeros((1, 3), "f"), np.ones(1, "f"), depth=d,
                   pixel_map=np.array([crop, [1 / 60, 0, 1 / 40, 0]]))
    assert DepthMetric().compute(p, sc)["Depth_valid_frac"] == 1.0


def test_point_source_survives_grouping_with_different_padding():
    """Aynı fotoğraf iki grupta farklı dolgu alsa da noktası fotoğrafın aynı yerini gösterir."""
    g = np.tile(np.eye(4), (5, 1, 1))
    g[:, :3, 3] = np.random.default_rng(0).normal(size=(5, 3))

    def part(ix, hw, off):                                            # 8x8'lik fotoğraf, (off, off) kaydırılmış
        n, (h, w) = len(ix), hw
        src = np.array([k * h * w + (2 + off) * w + 5 + off for k in range(n)], np.uint32)     # foto pikseli v=2, u=5
        return Prediction(g[ix], np.zeros((n, 3), "f"), np.ones(n, "f"), depth=np.ones((n, h, w), "f"), point_src=src,
                          pixel_map=np.tile([1 / 8, -off / 8, 1 / 8, -off / 8], (n, 1)))
    ix = [[0, 1, 2, 3], [1, 2, 3, 4]]
    out = StitchGroups().apply(Prediction.concat([part(ix[0], (8, 8), 0), part(ix[1], (12, 12), 2)], ix), Scene("s", [], np.zeros((5, 3, 3))))
    H, W = out.depth.shape[1:]
    k, v, u = out.point_src.astype(int) // (H * W), out.point_src % (H * W) // W, out.point_src % W
    m = out.pixel_map[k]
    assert k.tolist() == ix[0] + ix[1]
    assert np.allclose(m[:, 0] * (u + .5) + m[:, 1], 5.5 / 8) and np.allclose(m[:, 2] * (v + .5) + m[:, 3], 2.5 / 8)


def test_must3r_point_source_follows_photo_names(tmp_path):
    names, order = ["0.png", "1.png", "2.png"], [0, 2, 1]             # dışa aktarılan sıra
    g = np.tile(np.eye(4), (3, 1, 1))
    g[:, 0, 3] = range(3)
    np.savez(tmp_path / "o.npz", names=[names[i] for i in order], poses=g[order], points=np.zeros((3, 3), "f"),
             depth=np.stack([np.full((2, 2), i + 1, "f") for i in order]), point_src=np.array([0, 4, 8], np.uint32))
    p = MUSt3RAdapter("x")._read(tmp_path / "o.npz", names)
    assert (p.point_src // 4).tolist() == order and p.depth[:, 0, 0].tolist() == [1, 2, 3]
