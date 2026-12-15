import numpy as np
import pytest

import evalkit  # noqa
from evalkit.align import Aligner, apply_sim3_to_poses, apply_sim3_to_points, umeyama
from evalkit.data import Prediction
from evalkit.data.conventions import colmap_to_c2w, invert_pose, unity_to_opencv_c2w
from evalkit.datasets.real import read_colmap_text
from evalkit.evaluator import evaluate_run
from evalkit.models.geometry import unproject_depth
from evalkit.pipeline import Pipeline
from evalkit.registry import Registry
from evalkit.runner import run_experiment
from tools.make_fake_unity import make, _look_at_unity


def _rand_rot(rng):
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return Q * np.sign(np.linalg.det(Q))


def test_umeyama_recovers_sim3():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(20, 3))
    R, t, s = _rand_rot(rng), rng.normal(size=3), 2.7
    dst = s * src @ R.T + t
    s2, R2, t2 = umeyama(src, dst)
    assert abs(s2 - s) < 1e-9 and np.allclose(R2, R) and np.allclose(t2, t)


def test_unity_conversion_camera_looks_at_target():
    pos = np.array([5.0, 1.5, 2.0]); target = np.array([0.0, 0.5, 0.0])
    c2w = unity_to_opencv_c2w(_look_at_unity(pos, target))[0]
    assert np.isclose(np.linalg.det(c2w[:3, :3]), 1.0)
    t_cv = target * [1, -1, 1]                        # nokta dönüşümü: y çevrilir
    p_cam = invert_pose(c2w) @ np.append(t_cv, 1)
    assert p_cam[2] > 0 and abs(p_cam[0]) < 1e-9 and abs(p_cam[1]) < 1e-9   # hedef tam önümüzde


def test_colmap_parse_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    c2w_true = []
    cams = "1 PINHOLE 100 80 90 91 50 40\n"
    imgs = ""
    for i in range(3):
        R, t = _rand_rot(rng), rng.normal(size=3)
        T = np.eye(4); T[:3, :3], T[:3, 3] = R, t
        c2w_true.append(T)
        w2c = invert_pose(T)
        from scipy.spatial.transform import Rotation
        x, y, z, w = Rotation.from_matrix(w2c[:3, :3]).as_quat()
        imgs += f"{i+1} {w} {x} {y} {z} {w2c[0,3]} {w2c[1,3]} {w2c[2,3]} 1 im{i}.jpg\n\n"   # boş 2D satırı
    (tmp_path / "cameras.txt").write_text("# c\n" + cams)
    (tmp_path / "images.txt").write_text("# i\n" + imgs)
    got = read_colmap_text(tmp_path)
    for i in range(3):
        c2w, K = got[f"im{i}.jpg"]
        assert np.allclose(c2w, c2w_true[i], atol=1e-9)
        assert np.isclose(K[0, 0], 90) and np.isclose(K[0, 2], 50)


def test_unproject_depth_reprojects():
    rng = np.random.default_rng(2)
    K = np.array([[[50., 0, 32], [0, 50, 24], [0, 0, 1]]])
    c2w = np.eye(4)[None]; c2w[0, :3, :3] = _rand_rot(rng); c2w[0, :3, 3] = [1, 2, 3]
    depth = rng.uniform(1, 5, (1, 48, 64))
    pts, _, _ = unproject_depth(depth, K, c2w, stride=4)
    cam = (pts - c2w[0, :3, 3]) @ c2w[0, :3, :3]       # dünya -> kamera
    uv = cam @ K[0].T
    uv = uv[:, :2] / uv[:, 2:3]
    vs, us = np.mgrid[0:48:4, 0:64:4]
    assert np.allclose(uv, np.stack([us.ravel(), vs.ravel()], 1), atol=1e-3)


def test_prediction_save_load(tmp_path):
    p = Prediction(np.tile(np.eye(4), (3, 1, 1)), np.random.rand(10, 3).astype(np.float32),
                   np.random.rand(10).astype(np.float32), timing={"inference_s": 1.5}, info={"a": 1})
    p.save(tmp_path / "p.npz")
    q = Prediction.load(tmp_path / "p.npz")
    assert np.allclose(q.poses, p.poses) and q.timing == {"inference_s": 1.5} and q.colors is None


def test_registry_unknown_name_is_helpful():
    with pytest.raises(KeyError, match="Mevcut"):
        Registry.build("model", "yok_boyle_model")


def _cfg(tmp_path, root, pre, post, model=None, ransac=False, run_id="t"):
    return {"run_id": run_id, "dataset": {"name": "unity_synthetic", "root": str(root)},
            "pre": pre, "post": post,
            "model": model or {"name": "dummy", "n_points": 3000},
            "metrics": ["rra_rta", "pose_auc", "ate", "chamfer", "cost"],
            "aligner": {"ransac": ransac}}


@pytest.mark.parametrize("ransac", [False, True])
def test_end_to_end_perfect_model(tmp_path, ransac):
    root = make(tmp_path / "data")
    cfg = _cfg(tmp_path, root, [{"name": "resize", "long_side": 64}, {"name": "mask_dynamic"}],
               [{"name": "confidence_filter", "threshold": 0.3}], ransac=ransac)
    run_dir = run_experiment(cfg, tmp_path / "res")
    rep = evaluate_run(run_dir)
    assert set(rep["scenes"]) == {"plaza_day", "plaza_night", "plaza_rain"}
    m = rep["mean"]
    assert m["RRA@5"] == 1.0 and m["RTA@5"] == 1.0 and m["AUC@30"] > 0.99
    assert m["ATE"] < 1e-6 and m["Chamfer_acc"] < 1e-4
    assert "lighting" in rep["by_condition"] and set(rep["by_condition"]["lighting"]) == {"day", "night"}
    assert all(not e["errors"] and not e["skipped"] for e in rep["scenes"].values())


def test_noisy_model_scores_worse(tmp_path):
    root = make(tmp_path / "data")
    good = evaluate_run(run_experiment(_cfg(tmp_path, root, [], [], run_id="g"), tmp_path / "res"))
    noisy_model = {"name": "dummy", "rot_noise_deg": 25, "trans_noise": 0.3, "point_noise": 0.3}
    bad = evaluate_run(run_experiment(_cfg(tmp_path, root, [], [], noisy_model, run_id="b"), tmp_path / "res"))
    assert bad["mean"]["ATE"] > good["mean"]["ATE"] and bad["mean"]["AUC@30"] < good["mean"]["AUC@30"]
    assert bad["mean"]["Chamfer"] > good["mean"]["Chamfer"]


def test_group_and_stitch_recovers_global_frame(tmp_path):
    """Her grup FARKLI rastgele Sim(3) ile geliyor; stitch sonrası tek tutarlı sahne olmalı."""
    root = make(tmp_path / "data", scenes=(("s", "day", "clear"),), n_frames=20)
    cfg = _cfg(tmp_path, root, [{"name": "group_frames", "size": 8, "overlap": 4}],
               [{"name": "stitch_groups"}])
    run_dir = run_experiment(cfg, tmp_path / "res")
    pred = Prediction.load(run_dir / "s" / "prediction.npz")
    assert pred.poses.shape[0] == 20 and pred.pose_group is None
    rep = evaluate_run(run_dir)
    assert rep["mean"]["ATE"] < 1e-6 and rep["mean"]["RRA@5"] == 1.0


def test_groups_without_stitch_is_rejected(tmp_path):
    root = make(tmp_path / "data", scenes=(("s", "day", "clear"),), n_frames=20)
    cfg = _cfg(tmp_path, root, [{"name": "group_frames", "size": 8, "overlap": 4}], [])
    pipe = Pipeline.from_config(cfg)
    from evalkit.datasets import UnitySyntheticDataset
    with pytest.raises(ValueError, match="stitch_groups"):
        pipe.run(UnitySyntheticDataset(root).load("s"))


def test_resize_scales_K_and_masking_changes_pixels(tmp_path):
    from evalkit.datasets import UnitySyntheticDataset
    from evalkit.steps import Resize, MaskDynamic
    sc = UnitySyntheticDataset(make(tmp_path / "d")).load("plaza_day")
    r = Resize(48).apply(sc)
    assert r.load_image(0).shape[:2] == (32, 48) and np.isclose(r.K[0, 0, 0], sc.K[0, 0, 0] * 0.5)
    r2 = Resize(24).apply(r)                                    # art arda resize bileşik olmalı
    assert np.isclose(r2.K[0, 0, 0], sc.K[0, 0, 0] * 0.25)
    masked = MaskDynamic(fill=0).apply(sc)
    mask = sc.load_mask(0)
    assert (masked.load_image(0)[mask] == 0).all() and (sc.load_image(0)[mask] != 0).any()


def test_missing_gt_skips_metrics_gracefully(tmp_path):
    import shutil
    root = make(tmp_path / "data", scenes=(("s", "day", "clear"),))
    cfg = _cfg(tmp_path, root, [], [])
    run_dir = run_experiment(cfg, tmp_path / "res")
    (root / "s" / "points.npy").unlink()                          # GT noktaları yok
    rep = evaluate_run(run_dir)["scenes"]["s"]
    assert "chamfer" in rep["skipped"] and "ATE" in rep["values"]


def test_vggt_postprocess_conventions():
    """Adaptörün saf-numpy kısmı: w2c extrinsics -> c2w, derinlik -> nokta."""
    from evalkit.models.vggt_omega_adapter import VGGTOmegaAdapter
    rng = np.random.default_rng(3)
    S, H, W = 2, 14, 28
    c2w = np.tile(np.eye(4), (S, 1, 1))
    for i in range(S):
        c2w[i, :3, :3], c2w[i, :3, 3] = _rand_rot(rng), rng.normal(size=3)
    ext = invert_pose(c2w)[:, :3, :]
    K = np.tile(np.array([[30., 0, W / 2], [0, 30, H / 2], [0, 0, 1]]), (S, 1, 1))
    pred = VGGTOmegaAdapter("x", point_stride=1)._postprocess(
        ext, K, rng.uniform(1, 3, (S, H, W, 1)), np.ones((S, H, W)), rng.uniform(0, 1, (S, 3, H, W)))
    assert np.allclose(pred.poses, c2w) and pred.points.shape == (S * H * W, 3) and pred.colors.dtype == np.uint8
    pred.check()
