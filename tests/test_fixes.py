"""Denetimde bulunan hataların düzeltmelerini doğrulayan testler."""
import json
import warnings

import numpy as np
import pytest
from PIL import Image

import evalkit  # noqa: F401
from evalkit.align import Aligner, apply_sim3_to_poses, apply_sim3_to_points
from evalkit.data import Prediction, Scene
from evalkit.data.conventions import invert_pose
from evalkit.evaluator import compare_runs, evaluate_run
from evalkit.metrics.pose import ATE, RPE, PoseAUC, RRA_RTA, pairwise_pose_errors
from evalkit.metrics.reconstruction import Chamfer, Cost
from evalkit.models.base import ModelAdapter
from evalkit.models.dummy import DummyAdapter
from evalkit.registry import register
from evalkit.runner import run_experiment
from tools.make_fake_unity import make


def _rot(rng, deg):
    v = rng.normal(size=3)
    v = v / np.linalg.norm(v) * np.radians(deg)
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def _rand_rot(rng):
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return Q * np.sign(np.linalg.det(Q))


def _road(rng, n=30, length=10.0, lat=0.0):
    """Düz yol: merkezler x ekseninde (yanal gürültü `lat`), kameralar ileri bakıyor + küçük yönelim oynaması."""
    P = np.tile(np.eye(4), (n, 1, 1))
    P[:, 0, 3] = np.linspace(0, length, n)
    P[:, 1:3, 3] = rng.normal(size=(n, 2)) * lat
    for i in range(n):
        P[i, :3, :3] = _rot(rng, 3.0)
    return P


def _scene(gt):
    return Scene("road", [], np.zeros((len(gt), 3, 3)), gt_poses=gt)


def _noisy_pred(rng, gt, c_noise=0.005, r_noise_deg=0.3):
    poses = gt.copy()
    for i in range(len(gt)):
        poses[i, :3, :3] = _rot(rng, r_noise_deg) @ poses[i, :3, :3]
    poses[:, :3, 3] += rng.normal(size=(len(gt), 3)) * c_noise
    s, R, t = rng.uniform(0.3, 3), _rand_rot(rng), rng.normal(size=3) * 5
    pts = rng.uniform(-1, 1, (500, 3)) * 5 + gt[:, :3, 3].mean(0)
    return Prediction(apply_sim3_to_poses(poses, s, R, t), apply_sim3_to_points(pts, s, R, t),
                      np.ones(500, np.float32)), (s, R, t)


# --------------------------------------------------------------------------- 1) hizalama
@pytest.mark.parametrize("lat", [0.0, 0.01])
def test_alignment_on_straight_road_recovers_roll(lat):
    """Merkezler (neredeyse) doğrusal: eski yalnız-merkez Umeyama 90° hata verirdi."""
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(20):
        gt = _road(rng, lat=lat)
        pred, _ = _noisy_pred(rng, gt)
        al = Aligner().align(pred, _scene(gt))
        Rp, Rg = al.poses[:, :3, :3], gt[:, :3, :3]
        cos = (np.trace(np.swapaxes(Rp, 1, 2) @ Rg, axis1=1, axis2=2) - 1) / 2
        errs.append(np.median(np.degrees(np.arccos(np.clip(cos, -1, 1)))))
    assert max(errs) < 2.0, errs
    assert not al.info["scale_ambiguous"]


def test_alignment_center_only_baseline_is_bad_on_straight_road():
    rng = np.random.default_rng(1)
    gt = _road(rng, lat=0.0)
    pred, _ = _noisy_pred(rng, gt, c_noise=0.0, r_noise_deg=0.0)
    ok = Aligner().align(pred, _scene(gt))
    assert np.sqrt(np.mean(((ok.poses[:, :3, 3] - gt[:, :3, 3]) ** 2).sum(1))) < 1e-6
    # rot_weight=0 -> yalnız merkez: doğrusal merkezlerde dönme belirsiz, kameralar yanlış yöne bakar
    bad = Aligner(rot_weight=0.0).align(pred, _scene(gt))
    cos = (np.trace(np.swapaxes(bad.poses[:, :3, :3], 1, 2) @ gt[:, :3, :3], axis1=1, axis2=2) - 1) / 2
    assert np.degrees(np.arccos(np.clip(cos, -1, 1))).max() > 10


def test_static_camera_warns_and_does_not_crash():
    rng = np.random.default_rng(2)
    gt = np.tile(np.eye(4), (6, 1, 1))
    for i in range(6):
        gt[i, :3, :3] = _rot(rng, 20)
    pred, _ = _noisy_pred(rng, gt, c_noise=0.0, r_noise_deg=0.0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        al = Aligner().align(pred, _scene(gt))
    assert al.info["scale_ambiguous"] and any("ölçek belirsiz" in str(x.message) for x in w)
    cos = (np.trace(np.swapaxes(al.poses[:, :3, :3], 1, 2) @ gt[:, :3, :3], axis1=1, axis2=2) - 1) / 2
    assert np.degrees(np.arccos(np.clip(cos, -1, 1))).max() < 1e-3        # dönme yine de bulunur


def test_ransac_aligner_uses_orientation_too():
    rng = np.random.default_rng(3)
    gt = _road(rng, lat=0.0, n=20)
    pred, _ = _noisy_pred(rng, gt, c_noise=0.0, r_noise_deg=0.0)
    al = Aligner(ransac=True).align(pred, _scene(gt))
    assert np.abs(al.poses[:, :3, 3] - gt[:, :3, 3]).max() < 1e-6


# --------------------------------------------------------------------------- 2) RTA
def test_static_gt_pairs_excluded_from_rta_and_auc():
    rng = np.random.default_rng(4)
    gt = np.tile(np.eye(4), (5, 1, 1))
    for i in range(5):
        gt[i, :3, :3] = _rot(rng, 10)
    pred = Prediction(gt.copy(), np.zeros((1, 3), np.float32), np.ones(1, np.float32))
    out = RRA_RTA().compute(pred, _scene(gt))
    assert out["RRA@5"] == 1.0 and np.isnan(out["RTA@30"]) and out["valid_pair_frac"] == 0.0
    assert PoseAUC().compute(pred, _scene(gt))["AUC@30"] > 0.99          # eskiden 0 çıkardı


def test_signed_rta_catches_reversed_trajectory():
    rng = np.random.default_rng(5)
    gt = np.tile(np.eye(4), (10, 1, 1))
    gt[:, :3, 3] = rng.normal(size=(10, 3))
    rev = gt.copy()
    rev[:, :3, 3] *= -1                                  # hareket yönü ters, yönelimler aynı
    out = RRA_RTA().compute(Prediction(rev, np.zeros((1, 3), np.float32), np.ones(1, np.float32)), _scene(gt))
    assert out["RTA@5"] == 1.0                           # VGGT geleneği işareti yok sayar
    assert out["RTA_signed@5"] == 0.0                    # işaretli yakalar
    auc = PoseAUC().compute(Prediction(rev, np.zeros((1, 3), np.float32), np.ones(1, np.float32)), _scene(gt))
    assert auc["AUC_signed@30"] < 0.1 < auc["AUC@30"]


# --------------------------------------------------------------------------- 3) Chamfer / F-score / görünürlük
def _fake_scene(tmp_path):
    from evalkit.datasets import UnitySyntheticDataset
    root = make(tmp_path / "d", scenes=(("s", "day", "clear"),))
    return UnitySyntheticDataset(root).load("s")


def test_chamfer_perfect_prediction_is_zero_even_with_large_clouds(tmp_path):
    sc = _fake_scene(tmp_path)
    rng = np.random.default_rng(0)
    sc.gt_points = rng.uniform(-1, 1, (3000, 3)) * [1.5, 0.5, 1.5]
    pred = Prediction(sc.gt_poses, sc.gt_points.astype(np.float32).copy(), np.ones(3000, np.float32))
    out = Chamfer(max_points=500, visible_only=False).compute(pred, sc)
    assert out["Chamfer"] < 1e-5 and out["F@0.05"] == 1.0           # eskiden 0.133 çıkıyordu


def test_chamfer_completeness_ignores_unseen_gt(tmp_path):
    sc = _fake_scene(tmp_path)
    seen = np.array([[0.0, 0.5, 0.0]] * 50) + np.random.default_rng(1).normal(size=(50, 3)) * 0.1
    behind = np.array([[0.0, 1000.0, 0.0]]) * np.ones((50, 1))      # hiçbir kameranın görüş açısında değil
    sc.gt_points = np.concatenate([seen, behind])
    pred = Prediction(sc.gt_poses, seen.astype(np.float32), np.ones(50, np.float32))
    full = Chamfer(visible_only=False).compute(pred, sc)
    vis = Chamfer().compute(pred, sc)
    assert vis["Chamfer_comp"] < 1e-6 < full["Chamfer_comp"] and vis["GT_visible_frac"] < 1


# --------------------------------------------------------------------------- 4) maske -> nokta yok
def test_masked_pixels_make_no_points_and_dynamic_flag():
    from evalkit.models.vggt_omega_adapter import VGGTOmegaAdapter
    rng = np.random.default_rng(6)
    S, H, W = 2, 8, 12
    c2w = np.tile(np.eye(4), (S, 1, 1))
    ext = invert_pose(c2w)[:, :3, :]
    K = np.tile(np.array([[10., 0, W / 2], [0, 10, H / 2], [0, 0, 1]]), (S, 1, 1))
    args = (ext, K, rng.uniform(1, 3, (S, H, W, 1)), np.ones((S, H, W)), rng.uniform(0, 1, (S, 3, H, W)))
    ad = VGGTOmegaAdapter("x", point_stride=1)
    dyn = np.zeros((S, H, W), bool)
    dyn[:, :4] = True
    masked = ad._postprocess(*args, valid=~dyn, dyn=np.zeros_like(dyn))
    assert len(masked.points) == S * H * W - dyn.sum() and not masked.point_dynamic.any()
    flagged = ad._postprocess(*args, dyn=dyn)                    # maske kapalı: nokta var ama işaretli
    assert len(flagged.points) == S * H * W and flagged.point_dynamic.sum() == dyn.sum()
    assert masked.depth.shape == (S, H, W)


def test_vggt_auto_convention_picks_w2c_vs_c2w():
    from evalkit.models.vggt_omega_adapter import VGGTOmegaAdapter
    rng = np.random.default_rng(7)
    S, H, W = 6, 4, 6
    c2w = np.tile(np.eye(4), (S, 1, 1))
    for i in range(S):
        c2w[i, :3, :3], c2w[i, :3, 3] = _rand_rot(rng), rng.normal(size=3) * 3
    K = np.tile(np.array([[5., 0, 3], [0, 5, 2], [0, 0, 1]]), (S, 1, 1))
    rest = (np.ones((S, H, W)) * 2, np.ones((S, H, W)), rng.uniform(0, 1, (S, 3, H, W)))
    for ext_is_w2c in (True, False):
        ext = (invert_pose(c2w) if ext_is_w2c else c2w)[:, :3, :]
        p = VGGTOmegaAdapter("x", extrinsics_are_w2c="auto")._postprocess(ext, K, *rest, gt_poses=c2w)
        assert np.allclose(p.poses, c2w) and p.info["extrinsics_are_w2c"] == ext_is_w2c
    with pytest.warns(UserWarning, match="şüpheli"):
        VGGTOmegaAdapter("x", extrinsics_are_w2c=False)._postprocess(
            invert_pose(c2w)[:, :3, :], K, *rest, gt_poses=c2w)


# --------------------------------------------------------------------------- 5/6) başarısız sahne, bayat tahmin
@register("model", "_test_fail")
class _FailModel(ModelAdapter):
    def __init__(self, fail_on=("plaza_night",), model_s=None, **kw):
        self.fail_on, self.model_s, self.inner = list(fail_on), model_s, DummyAdapter(**kw)

    def _predict(self, scene):
        if scene.name in self.fail_on:
            raise RuntimeError("boom")
        p = self.inner._predict(scene)
        if self.model_s is not None:
            p.timing.update(model_s=self.model_s, preprocess_s=9.0)
        return p


def _cfg(root, model, run_id, post=None):
    return {"run_id": run_id, "dataset": {"name": "unity_synthetic", "root": str(root)}, "pre": [],
            "post": post if post is not None else [], "model": model,
            "metrics": ["rra_rta", "pose_auc", "ate", "rpe", "chamfer", "cost"], "aligner": {}}


def test_failed_scenes_are_reported_and_common_set_is_used(tmp_path):
    root = make(tmp_path / "data")
    good = evaluate_run(run_experiment(_cfg(root, {"name": "dummy"}, "good"), tmp_path / "r"))
    bad = evaluate_run(run_experiment(_cfg(root, {"name": "_test_fail"}, "bad"), tmp_path / "r"))
    assert bad["coverage"]["n_failed"] == 1 and bad["coverage"]["failed"] == ["plaza_night"]
    assert "plaza_night" in bad["failed"] and "plaza_night" not in bad["mean"] and good["coverage"]["n_failed"] == 0
    cmp = compare_runs([good, bad])
    assert cmp["common_scenes"] == ["plaza_day", "plaza_rain"]
    assert cmp["runs"]["bad"]["n_failed"] == 1 and cmp["runs"]["good"]["n_excluded_for_others"] == 1


def test_unreadable_scene_does_not_crash_evaluation(tmp_path):
    root = make(tmp_path / "data")
    run_dir = run_experiment(_cfg(root, {"name": "dummy"}, "u"), tmp_path / "r")
    (root / "plaza_rain" / "transforms.json").write_text("{bozuk json")
    rep = evaluate_run(run_dir)
    assert "plaza_rain" in rep["failed"] and "ATE" in rep["scenes"]["plaza_day"]["values"]


def test_stale_prediction_is_recomputed_when_config_changes(tmp_path):
    root = make(tmp_path / "data")
    out = tmp_path / "r"
    cfg = _cfg(root, {"name": "dummy", "trans_noise": 0.0}, "x")
    run_dir = run_experiment(cfg, out)
    before = Prediction.load(run_dir / "plaza_day" / "prediction.npz")
    run_dir = run_experiment(cfg, out)                                    # aynı config: atlanır
    same = Prediction.load(run_dir / "plaza_day" / "prediction.npz")
    assert np.allclose(before.poses, same.poses)
    cfg2 = _cfg(root, {"name": "dummy", "trans_noise": 0.5}, "x")
    run_dir = run_experiment(cfg2, out)                                   # config değişti: yeniden hesaplanır
    after = Prediction.load(run_dir / "plaza_day" / "prediction.npz")
    assert not np.allclose(before.poses, after.poses)
    assert after.info["config_hash"] != before.info["config_hash"]
    # post değişikliği hash'i DEĞİŞTİRMEZ
    from evalkit.runner import config_hash
    assert config_hash(cfg) == config_hash(_cfg(root, {"name": "dummy", "trans_noise": 0.0}, "other", post=[{"name": "confidence_filter"}]))


def test_old_errors_json_is_removed_on_rerun(tmp_path):
    root = make(tmp_path / "data")
    out = tmp_path / "r"
    run_dir = run_experiment(_cfg(root, {"name": "_test_fail"}, "e"), out)
    assert (run_dir / "errors.json").exists()
    run_dir = run_experiment(_cfg(root, {"name": "_test_fail", "fail_on": []}, "e"), out)
    assert not (run_dir / "errors.json").exists()
    assert len(list(run_dir.glob("*/prediction.npz"))) == 3


# --------------------------------------------------------------------------- 7) gerçek veri yükleyici
def test_real_loader_natural_order_subfolders_and_spaces(tmp_path):
    from evalkit.datasets.real import RealSceneDataset
    d = tmp_path / "s" / "images"
    (d / "sub").mkdir(parents=True)
    names = ["1.png", "10.png", "2.png", "sub/a b.png"]
    for n in names:
        Image.fromarray(np.zeros((8, 12, 3), np.uint8)).save(d / n)
    sc = RealSceneDataset(tmp_path, use_colmap=False).load("s")
    assert [p.relative_to(d).as_posix() for p in sc.image_paths] == ["1.png", "2.png", "10.png", "sub/a b.png"]

    sp = tmp_path / "s" / "sparse" / "0"
    sp.mkdir(parents=True)
    (sp / "cameras.txt").write_text("1 PINHOLE 12 8 10 10 6 4\n")
    rows = ""
    for k, n in enumerate(["10.png", "sub/a b.png", "2.png"], 1):
        rows += f"{k} 1 0 0 0 {k} 0 0 1 {n}\n\n"
    (sp / "images.txt").write_text("# x\n" + rows)
    sc = RealSceneDataset(tmp_path).load("s")
    assert [p.relative_to(d).as_posix() for p in sc.image_paths] == ["2.png", "10.png", "sub/a b.png"]
    tx = {p.relative_to(d).as_posix(): sc.gt_poses[i, 0, 3] for i, p in enumerate(sc.image_paths)}
    assert np.isclose(abs(tx["10.png"]), 1) and np.isclose(abs(tx["sub/a b.png"]), 2) and np.isclose(abs(tx["2.png"]), 3)


# --------------------------------------------------------------------------- 8) dayanıklılık
def test_check_rejects_nan_points_and_confidence():
    base = dict(poses=np.tile(np.eye(4), (2, 1, 1)))
    with pytest.raises(AssertionError, match="points"):
        Prediction(points=np.array([[np.nan, 0, 0]], np.float32), confidence=np.ones(1, np.float32), **base).check()
    with pytest.raises(AssertionError, match="confidence"):
        Prediction(points=np.zeros((1, 3), np.float32), confidence=np.array([np.nan], np.float32), **base).check()


# --------------------------------------------------------------------------- 9) süre
def test_inference_time_is_model_only_when_adapter_reports_it(tmp_path):
    root = make(tmp_path / "data", scenes=(("s", "day", "clear"),))
    run_dir = run_experiment(_cfg(root, {"name": "_test_fail", "fail_on": [], "model_s": 0.25}, "t"), tmp_path / "r")
    t = json.loads((run_dir / "s" / "timing.json").read_text())
    assert t["inference_s"] == 0.25 and t["total_s"] >= 0 and t["preprocess_s"] == 9.0
    assert Cost().compute(Prediction.load(run_dir / "s" / "prediction.npz"), None)["inference_s"] == 0.25


# --------------------------------------------------------------------------- 10) ham tahmin + yeniden işleme
def test_raw_prediction_saved_and_post_can_be_reapplied(tmp_path):
    import yaml
    root = make(tmp_path / "data", scenes=(("s", "day", "clear"),))
    cfg = _cfg(root, {"name": "dummy", "n_points": 2000}, "p", post=[{"name": "confidence_filter", "threshold": 0.3}])
    run_dir = run_experiment(cfg, tmp_path / "r")
    raw = Prediction.load(run_dir / "s" / "prediction_raw.npz")
    assert len(raw.points) == 2000
    n30 = len(Prediction.load(run_dir / "s" / "prediction.npz").points)
    assert 1300 < n30 < 1500
    cfg["post"] = [{"name": "confidence_filter", "threshold": 0.8}]
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))               # yalnız post değişti: GPU yok
    rep = evaluate_run(run_dir, reprocess=True)
    n80 = len(Prediction.load(run_dir / "s" / "prediction.npz").points)
    assert 300 < n80 < 500 and not rep["failed"] and not rep["scenes"]["s"]["warnings"]


# --------------------------------------------------------------------------- 11) küçük hatalar
def test_sim3_scale_not_in_mean_and_resize_half_pixel(tmp_path):
    root = make(tmp_path / "data")
    rep = evaluate_run(run_experiment(_cfg(root, {"name": "dummy"}, "m"), tmp_path / "r"))
    assert "sim3_scale" not in rep["mean"] and "sim3_scale" in rep["scenes"]["plaza_day"]["diagnostics"]
    from evalkit.datasets import UnitySyntheticDataset
    from evalkit.steps import Resize
    sc = UnitySyntheticDataset(root).load("plaza_day")                   # 96x64, cx=48, cy=32
    r = Resize(48).apply(sc)                                              # ölçek 0.5
    assert np.isclose(r.K[0, 0, 2], (48 + 0.5) * 0.5 - 0.5) and np.isclose(r.K[0, 1, 2], (32 + 0.5) * 0.5 - 0.5)
    r2 = Resize(48).apply(Resize(60).apply(sc))                           # ara boyuttan geçmek sonucu değiştirmemeli
    assert np.allclose(r2.K, r.K)


# --------------------------------------------------------------------------- 14/15) yeni metrikler
def test_rpe_zero_for_perfect_and_positive_for_drift():
    rng = np.random.default_rng(8)
    gt = _road(rng)
    sc = _scene(gt)
    perfect = Prediction(gt.copy(), np.zeros((1, 3), np.float32), np.ones(1, np.float32))
    assert RPE().compute(perfect, sc)["RPE_trans"] < 1e-9
    drift = gt.copy()
    drift[:, 0, 3] *= 1.1
    assert RPE().compute(Prediction(drift, np.zeros((1, 3), np.float32), np.ones(1, np.float32)), sc)["RPE_trans"] > 0.01


def test_depth_metric_static_dynamic_split(tmp_path):
    from evalkit.metrics.depth import DepthMetric, DynamicMetric
    H, W = 6, 8
    gt = np.full((H, W), 2.0)
    np.save(tmp_path / "d0.npy", gt)
    Image.fromarray(np.zeros((H, W, 3), np.uint8)).save(tmp_path / "i0.png")
    m = np.zeros((H, W), np.uint8)
    m[:, :4] = 255                                                         # sol yarı dinamik
    Image.fromarray(m).save(tmp_path / "m0.png")
    sc = Scene("d", [tmp_path / "i0.png"], np.eye(3)[None], gt_depth=[tmp_path / "d0.npy"],
               dynamic_masks=[tmp_path / "m0.png"])
    pd = np.full((1, H, W), 2.0, np.float32)
    pd[0, :, :4] = 4.0                                                     # dinamik bölgede 2 kat hata
    out = DepthMetric().compute(Prediction(np.eye(4)[None], np.zeros((1, 3), np.float32), np.ones(1, np.float32), depth=pd), sc)
    assert np.isclose(out["AbsRel_static"], 0) and np.isclose(out["AbsRel_dynamic"], 1.0)
    assert out["Delta1_static"] == 1.0 and out["Delta1_dynamic"] == 0.0 and np.isclose(out["AbsRel"], 0.5)

    pts = np.array([[0, 0, 0], [5, 5, 5]], np.float32)
    sc2 = Scene("d", [], np.zeros((1, 3, 3)), gt_points=np.array([[0.0, 0, 0]]))
    p = Prediction(np.eye(4)[None], pts, np.ones(2, np.float32), point_dynamic=np.array([False, True]))
    o = DynamicMetric().compute(p, sc2)
    assert o["Dyn_point_frac"] == 0.5 and o["Acc_static_pts"] == 0 and o["Acc_dynamic_pts"] > 8


def test_group_stitch_on_straight_road_uses_orientation():
    from evalkit.steps import StitchGroups
    rng = np.random.default_rng(9)
    gt = _road(rng, n=12, lat=0.0)
    parts = []
    for idx in (list(range(0, 8)), list(range(4, 12))):
        s, R, t = rng.uniform(0.5, 2), _rand_rot(rng), rng.normal(size=3) * 3
        parts.append(Prediction(apply_sim3_to_poses(gt[idx], s, R, t), np.zeros((3, 3), np.float32), np.ones(3, np.float32)))
    pred = Prediction.concat(parts, [np.arange(0, 8), np.arange(4, 12)])
    out = StitchGroups().apply(pred, Scene("r", [], np.zeros((12, 3, 3))))
    # global çerçeve keyfi: tüm çift hataları (gruplar arası dahil) ~0 olmalı


    # grup içi ve gruplar arası tutarlılık: tüm çift hataları ~0
    r, t, ts, valid = pairwise_pose_errors(out.poses, gt)
    assert r.max() < 1e-4 and ts[valid].max() < 1e-3
