"""10.12.2026 denetiminde bulunan hataların testleri: her biri denetlenen sürümde BAŞARISIZDI, düzeltmeyle geçer.
(test_10 yok: ondalık koşulların gruplanmaması hata değil, bilinçli karar — README bölüm 6.)
"""
import json
import warnings

import numpy as np
import pytest
import yaml
from PIL import Image

import evalkit  # noqa: F401
from evalkit.align import Aligner
from evalkit.data import Prediction, Scene
from evalkit.datasets import RealSceneDataset, UnitySyntheticDataset
from evalkit.evaluator import compare_runs, evaluate_run
from evalkit.metrics.depth import DepthMetric
from evalkit.metrics.pose import ATE
from evalkit.models.base import ModelAdapter
from evalkit.models.dummy import DummyAdapter
from evalkit.registry import Registry, register
from evalkit.runner import run_experiment
from evalkit.steps import StitchGroups
from tools.check_unity_export import check_scene
from tools.make_fake_unity import make


def _rot(rng, deg):
    v = rng.normal(size=3)
    k = v / np.linalg.norm(v)
    a = np.radians(deg)
    X = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * X + (1 - np.cos(a)) * X @ X


def _cams(rng, n=20, max_deg=40):
    T = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        T[i, :3, :3] = _rot(rng, rng.uniform(0, max_deg))
    T[:, :3, 3] = rng.normal(size=(n, 3)) * 3
    return T


def _pred(poses, pts=None):
    pts = np.random.default_rng(0).normal(size=(500, 3)) * 5 if pts is None else pts
    return Prediction(poses, np.asarray(pts, np.float32), np.ones(len(pts), np.float32))


def _scene(gt):
    return Scene("s", [], np.tile(np.eye(3), (len(gt), 1, 1)), gt_poses=gt)


def _cfg(root, run_id, model=None, post=None, scenes=None, pre=None):
    ds = {"name": "unity_synthetic", "root": str(root)}
    if scenes:
        ds["scenes"] = scenes
    return {"run_id": run_id, "dataset": ds, "pre": pre or [], "post": post or [],
            "model": model or {"name": "dummy", "n_points": 1000},
            "metrics": ["rra_rta", "pose_auc", "ate", "chamfer"], "aligner": {}}


def _filter(t):
    return [{"name": "confidence_filter", "threshold": t}]


# ---------------------------------------------------------------- alignment
@pytest.mark.parametrize("ransac", [False, True])
def test_01_reversed_trajectory_must_not_score_perfect_ate(ransac):
    gt = _cams(np.random.default_rng(0))
    rev = gt.copy()
    rev[:, :3, 3] *= -1
    al = Aligner(ransac=ransac).align(_pred(rev), _scene(gt))
    assert al.info["sim3_scale"] > 0, "negative scale mirrors the point cloud"
    assert ATE().compute(al, _scene(gt))["ATE_norm"] > 0.1


def test_02_ate_is_zero_when_camera_centres_are_perfect():
    rng = np.random.default_rng(1)
    gt = _cams(rng, max_deg=5)
    p = gt.copy()
    p[:, :3, :3] = p[:, :3, :3] @ _rot(rng, 10)          # only orientation is wrong
    al = Aligner().align(_pred(p), _scene(gt))
    assert ATE().compute(al, _scene(gt))["ATE_norm"] < 1e-3


def test_03_stitch_warns_when_shared_frames_barely_move():
    rng = np.random.default_rng(0)
    g = np.tile(np.eye(4), (12, 1, 1))
    g[:, 0, 3] = [0, 2, 4, 6, 6, 6, 6, 6, 8, 10, 12, 14]
    parts = []
    for idx in (range(0, 8), range(4, 12)):
        p = g[list(idx)].copy()
        p[:, :3, 3] += rng.normal(size=(8, 3)) * 1e-3
        parts.append(Prediction(p, (p[:, :3, 3] + [0, 0, 5]).astype(np.float32), np.ones(8, np.float32)))
    joined = Prediction.concat(parts, [np.arange(0, 8), np.arange(4, 12)])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        StitchGroups().apply(joined, _scene(g))
    assert w, "scale is pure noise here, but nothing is reported"


def test_04_scale_ambiguous_scene_is_not_averaged_into_chamfer(tmp_path):
    root = make(tmp_path / "d", scenes=(("a", "day", "clear"), ("tripod", "day", "clear")))
    f = root / "tripod" / "transforms.json"
    t = json.loads(f.read_text())
    for fr in t["frames"]:
        fr["c2w"][3], fr["c2w"][7], fr["c2w"][11] = 5, 1.5, 0
    f.write_text(json.dumps(t))
    rep = evaluate_run(run_experiment(_cfg(root, "r"), tmp_path / "r"))
    assert np.isclose(rep["mean"]["Chamfer"], rep["scenes"]["a"]["values"]["Chamfer"])


# ---------------------------------------------------------------- bookkeeping
def test_05_rerun_after_post_change_applies_it_or_warns(tmp_path):
    root = make(tmp_path / "d")
    run_experiment(_cfg(root, "x", post=_filter(0.3)), tmp_path / "r")
    d = run_experiment(_cfg(root, "x", post=_filter(0.8)), tmp_path / "r")
    rep = evaluate_run(d)
    n = len(Prediction.load(d / "plaza_day" / "prediction.npz").points)
    assert n < 300 or rep["scenes"]["plaza_day"]["warnings"]


def test_06_post_failure_keeps_raw_gpu_output(tmp_path, monkeypatch):
    root = make(tmp_path / "d", scenes=(("s", "day", "clear"),))

    def boom(self, pred, scene):
        raise RuntimeError("post bug")
    monkeypatch.setattr(Registry._store["post_step"]["confidence_filter"], "apply", boom)
    d = run_experiment(_cfg(root, "x", post=_filter(0.3)), tmp_path / "r")
    assert (d / "s" / "prediction_raw.npz").exists()


def test_07_reprocess_still_warns_about_stale_model_config(tmp_path):
    root = make(tmp_path / "d")
    d = run_experiment(_cfg(root, "x"), tmp_path / "r")
    other = _cfg(root, "x", model={"name": "dummy", "n_points": 1000, "trans_noise": 0.5})
    (d / "config.yaml").write_text(yaml.safe_dump(other))
    assert evaluate_run(d, reprocess=True)["scenes"]["plaza_day"]["warnings"]


if "_audit_night" not in Registry.names("model"):
    @register("model", "_audit_night")
    class _Night(ModelAdapter):
        """mode=empty: no points on the hard scene.  mode=bad: poor points on the hard scene."""

        def __init__(self, mode):
            self.mode = mode
            self.good = DummyAdapter(n_points=1000, point_noise=0.01)
            self.bad = DummyAdapter(n_points=1000, point_noise=0.5)

        def _predict(self, sc):
            if sc.name != "plaza_night":
                return self.good._predict(sc)
            p = self.bad._predict(sc)
            return p.select_points(np.zeros(len(p.points), bool)) if self.mode == "empty" else p


def test_08_compare_uses_same_scenes_for_every_metric(tmp_path):
    root = make(tmp_path / "d")
    a, b = (evaluate_run(run_experiment(_cfg(root, m, model={"name": "_audit_night", "mode": m}), tmp_path / "r"))
            for m in ("empty", "bad"))
    runs = compare_runs([a, b])["runs"]
    ca, cb = (runs[m]["mean"].get("Chamfer") for m in ("empty", "bad"))
    # 'empty' failed on the hard scene; that must not make it look better than 'bad'
    assert ca is None or cb is None or abs(ca - cb) < 0.05


def test_09_compare_keeps_runs_with_equal_run_id(tmp_path):
    root = make(tmp_path / "d")
    a = evaluate_run(run_experiment(_cfg(root, "same"), tmp_path / "r1"))
    b = evaluate_run(run_experiment(_cfg(root, "same"), tmp_path / "r2"))
    assert len(compare_runs([a, b])["runs"]) == 2


def test_11_scene_removed_from_config_is_not_averaged(tmp_path):
    root = make(tmp_path / "d")
    run_experiment(_cfg(root, "x"), tmp_path / "r")
    d = run_experiment(_cfg(root, "x", scenes=["plaza_day"]), tmp_path / "r")
    assert list(evaluate_run(d)["scenes"]) == ["plaza_day"]


# ---------------------------------------------------------------- data
@pytest.mark.parametrize("name,wrong", [
    ("cameraToWorldMatrix", lambda m: m @ np.diag([1, 1, -1, 1.0])),
    ("column_major", lambda m: m.T),
    ("world_to_camera", np.linalg.inv),
    ("mirrored", lambda m: m @ np.diag([-1, 1, 1, 1.0])),
])
def test_12_export_checker_catches_wrong_matrices(tmp_path, name, wrong):
    root = make(tmp_path / "d", scenes=(("s", "day", "clear"),))
    f = root / "s" / "transforms.json"
    t = json.loads(f.read_text())
    for fr in t["frames"]:
        fr["c2w"] = wrong(np.array(fr["c2w"]).reshape(4, 4)).ravel().tolist()
    f.write_text(json.dumps(t))
    assert check_scene(UnitySyntheticDataset(root), "s")[0]


def test_13_two_images_never_share_one_colmap_pose(tmp_path):
    r = tmp_path / "s"
    for c in ("cam1", "cam2"):
        (r / "images" / c).mkdir(parents=True)
        Image.new("RGB", (12, 8)).save(r / "images" / c / "0001.jpg")
    (r / "sparse" / "0").mkdir(parents=True)
    (r / "sparse" / "0" / "cameras.txt").write_text("1 PINHOLE 12 8 10 10 6 4\n")
    (r / "sparse" / "0" / "images.txt").write_text("1 1 0 0 0 5 0 0 1 0001.jpg\n\n")
    try:
        sc = RealSceneDataset(tmp_path).load("s")
    except RuntimeError:
        return                                            # refusing is fine too
    assert len(sc) <= 1


def test_14_depth_metric_accepts_patch_rounded_3_2_photo(tmp_path):
    np.save(tmp_path / "d.npy", np.full((1000, 1500), 2.0, np.float32))
    sc = Scene("s", [], np.eye(3)[None], gt_depth=[tmp_path / "d.npy"])
    p = _pred(np.eye(4)[None])
    p.depth = np.full((1, 336, 512), 2.0, np.float32)     # what VGGT-Omega's loader makes of 1500x1000
    assert DepthMetric().compute(p, sc)["AbsRel"] < 1e-6


def test_15_masks_line_up_when_photo_sizes_differ(tmp_path):
    """Needs torch and the vggt-omega repo (skipped otherwise). Uses its real loader with a stub network."""
    torch = pytest.importorskip("torch")
    enc = pytest.importorskip("vggt_omega.utils.pose_enc")
    from evalkit.data.conventions import invert_pose
    from evalkit.models.vggt_omega_adapter import VGGTOmegaAdapter
    ims, ms = [], []
    for i, (w, h) in enumerate([(800, 600), (600, 800), (960, 540)]):
        a = np.full((h, w, 3), (60, 160, 60), np.uint8)
        m = np.zeros((h, w), np.uint8)
        m[int(.3 * h):int(.8 * h), int(.1 * w):int(.3 * w)] = 255
        a[m > 0] = (255, 0, 0)                             # the 'person' is red
        Image.fromarray(a).save(tmp_path / f"i{i}.png")
        Image.fromarray(m).save(tmp_path / f"m{i}.png")
        ims.append(tmp_path / f"i{i}.png")
        ms.append(tmp_path / f"m{i}.png")
    g = np.tile(np.eye(4), (3, 1, 1))
    g[:, 0, 3] = range(3)
    sc = Scene("s", ims, np.tile(np.eye(3), (3, 1, 1)), gt_poses=g, dynamic_masks=ms)
    ad = VGGTOmegaAdapter("x", device="cpu", mode="max_size", point_stride=1)

    def net(im):
        S, _, H, W = im.shape
        K = torch.zeros(1, S, 3, 3)
        K[..., 0, 0] = K[..., 1, 1] = W
        K[..., 2, 2] = 1
        E = torch.from_numpy(invert_pose(g)[None, :, :3]).float()
        return {"pose_enc": enc.extri_intri_to_pose_encoding(E, K, (H, W)), "images": im[None],
                "depth": torch.full((1, S, H, W, 1), 10.0), "depth_conf": torch.ones(1, S, H, W)}
    ad.model, ad._loaded = net, True
    p = ad.predict(sc)
    c = p.colors.astype(int)
    red = (c[:, 0] > 150) & (c[:, 1] < 90)
    assert (c.min(1) >= 250).mean() < 0.01, "white padding became 3D points"
    assert (red != p.point_dynamic).mean() < 0.02, "dynamic mask is shifted relative to the image"
