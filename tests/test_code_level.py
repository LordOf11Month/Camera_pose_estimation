"""Satır satır kod denetimi (10.12.2026): bulunan hatalar ve her zaman geçerli olması gereken iki kural."""
import json
import warnings
import weakref
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image
from plaza import perfect_prediction, render

import evalkit  # noqa: F401
import evalkit.runner as runner
from evalkit.align import Aligner, apply_sim3_to_points, apply_sim3_to_poses, ransac_fit_poses
from evalkit.data import Prediction, Scene
from evalkit.datasets import RealSceneDataset, UnitySyntheticDataset
from evalkit.evaluator import evaluate_run
from evalkit.metrics import ATE, RRA_RTA, Chamfer, DepthMetric, DynamicMetric, PoseAUC
from evalkit.models.base import ModelAdapter
from evalkit.registry import Registry, register
from evalkit.runner import run_experiment
from tools.check_unity_export import check_scene
from tools.make_fake_unity import make

ONE = (("s", "day", "clear"),)
METRICS = (RRA_RTA(), PoseAUC(), ATE(), Chamfer(max_points=10**9), DepthMetric(), DynamicMetric(max_points=10**9))


def _rot(rng):
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return Q * np.sign(np.linalg.det(Q))


def _score(pred, sc):
    al, out = Aligner().align(pred, sc), {}
    for m in METRICS:
        out.update(m.compute(al, sc))
    return out


@pytest.fixture(scope="module")
def noisy(tmp_path_factory):
    sc = UnitySyntheticDataset(render(tmp_path_factory.mktemp("p"))).load("p")
    p = perfect_prediction(sc, 30)
    q = p.poses.copy()
    q[:, :3, 3] += np.random.default_rng(1).normal(size=(len(q), 3)) * .1
    return sc, replace(p, poses=q)


# ------------------------------------------------------------------ değişmemesi gerekenler
def test_moving_rotating_scaling_the_output_changes_no_score(noisy):
    sc, p = noisy
    rng, base = np.random.default_rng(2), _score(p, sc)
    for _ in range(2):
        s, R, t = rng.uniform(.05, 20), _rot(rng), rng.normal(size=3) * 30
        o = _score(replace(p, poses=apply_sim3_to_poses(p.poses, s, R, t), points=apply_sim3_to_points(p.points, s, R, t),
                           depth=(p.depth * s).astype("f")), sc)
        assert max(abs(o[k] - base[k]) for k in base) < 1e-4


def test_photo_order_changes_no_score(noisy):
    sc, p = noisy
    ix = np.random.default_rng(3).permutation(len(sc))
    area, src = p.depth[0].size, p.point_src.astype(np.int64)
    q = replace(p, poses=p.poses[ix], depth=p.depth[ix], pixel_map=p.pixel_map[ix], K=None,
                point_src=(np.argsort(ix)[src // area] * area + src % area).astype(np.uint32))
    a, b = _score(p, sc), _score(q, sc.subset(ix))
    assert max(abs(a[k] - b[k]) for k in a) < 1e-4


def test_ransac_ignores_bad_cameras_whatever_the_order():
    rng = np.random.default_rng(5)
    g = np.tile(np.eye(4), (30, 1, 1))
    g[:, :3, 3] = rng.normal(size=(30, 3)) * 3
    for i in range(30):
        g[i, :3, :3] = _rot(rng)
    q = g.copy()
    q[:, :3, 3] += rng.normal(size=(30, 3)) * .05
    q[:9, :3, 3] += rng.normal(size=(9, 3)) * 4
    out = []
    for _ in range(5):
        ix = rng.permutation(30)
        s, R, t, _ = ransac_fit_poses(q[ix], g[ix], iters=300)
        out.append(apply_sim3_to_points([[5., 0, 0]], s, R, t)[0])
    assert np.abs(np.array(out) - [5, 0, 0]).max() < .1


# ------------------------------------------------------------------ hatalar
def test_nearly_still_unity_camera_does_not_shrink_the_scene():
    rng = np.random.default_rng(0)
    g = np.tile(np.eye(4), (8, 1, 1))
    g[:, :3, 3] = rng.normal(size=(8, 3)) * .002                       # GT 2 mm, tahmin 5 cm titriyor
    q = g.copy()
    q[:, :3, 3] += rng.normal(size=(8, 3)) * .05
    pts = rng.uniform(-5, 5, (2000, 3))
    sc = Scene("s", [], np.zeros((8, 3, 3)), gt_poses=g, gt_points=pts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        info = Aligner().align(Prediction(q, pts.astype("f"), np.ones(2000, "f")), sc).info
    assert info["scale_ambiguous"] and info["gt_static"] and info["sim3_scale"] == 1.0       # eskiden ölçek 0.01


def test_masks_are_found_for_names_with_dots(tmp_path):
    for k in ("images", "masks"):
        (tmp_path / "s" / k).mkdir(parents=True)
    for n in ("WhatsApp Image 2026-05-01 at 12.30.15", "WhatsApp Image 2026-05-01 at 12.30.48"):
        Image.new("RGB", (8, 6)).save(tmp_path / "s/images" / f"{n}.jpeg")
        Image.new("L", (8, 6), 255).save(tmp_path / "s/masks" / f"{n}.png")
    sc = RealSceneDataset(tmp_path).load("s")
    assert [m.name[:-4] for m in sc.dynamic_masks] == [p.name[:-5] for p in sc.image_paths]


def test_binary_colmap_result_is_not_silently_ignored(tmp_path):
    (tmp_path / "s/images").mkdir(parents=True)
    (tmp_path / "s/sparse/0").mkdir(parents=True)
    Image.new("RGB", (8, 6)).save(tmp_path / "s/images/a.png")
    (tmp_path / "s/sparse/0/images.bin").write_bytes(b"x")
    with pytest.warns(UserWarning, match="model_converter"):
        RealSceneDataset(tmp_path).load("s")


def test_one_missing_depth_file_is_reported(tmp_path):
    root = render(tmp_path)
    f = root / "p/transforms.json"
    t = json.loads(f.read_text(encoding="utf-8"))
    del t["frames"][0]["depth"]
    f.write_text(json.dumps(t), encoding="utf-8")
    ds = UnitySyntheticDataset(root)
    with pytest.warns(UserWarning, match="derinlik yok"):
        ds.load("p")
    assert any("depth" in p for p in check_scene(ds, "p")[0])


def _cfg(root, metrics, model="dummy"):
    return {"run_id": "x", "dataset": {"name": "unity_synthetic", "root": str(root)}, "model": {"name": model}, "metrics": metrics}


def test_typo_in_metric_name_stops_before_the_gpu_run(tmp_path):
    with pytest.raises(KeyError, match="chamferr"):
        run_experiment(_cfg(make(tmp_path / "d", scenes=ONE), ["chamferr"]), tmp_path / "r")
    assert not (tmp_path / "r").exists()


def test_single_photo_scene_is_skipped_without_errors(tmp_path):
    root = make(tmp_path / "d", scenes=ONE, n_frames=1)
    e = evaluate_run(run_experiment(_cfg(root, ["rra_rta", "pose_auc", "ate", "chamfer", "cost"]), tmp_path / "r"))["scenes"]["s"]
    assert not e["errors"] and {"pose_auc", "chamfer"} <= set(e["skipped"]) and "inference_s" in e["values"]


def test_failed_scene_releases_its_memory_before_cleanup(tmp_path, monkeypatch):
    class Tensor:
        pass
    refs, alive = [], []
    if "_leak" not in Registry.names("model"):
        @register("model", "_leak")
        class _Leak(ModelAdapter):
            def _predict(self, sc):
                big = Tensor()
                refs.append(weakref.ref(big))
                raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(runner, "_free_gpu", lambda: alive.append(refs[-1]() is not None))
    run_experiment(_cfg(make(tmp_path / "d", scenes=ONE), [], "_leak"), tmp_path / "r")
    assert alive == [False]
