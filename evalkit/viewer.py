"""3B görüntüleyici (viser). Tahmin (hizalanmış) ve GT kameraları + nokta bulutlarını birlikte gösterir.
Uzak makinede çalıştırıyorsan:  ssh -L 8080:localhost:8080 kullanici@makine  ->  http://localhost:8080"""
from __future__ import annotations

import time

import numpy as np
from scipy.spatial.transform import Rotation

from .data import Prediction, Scene

PRED_COLOR, GT_COLOR = (40, 110, 255), (30, 190, 80)


def _wxyz(R):
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return (w, x, y, z)


def show(pred: Prediction, scene: Scene, port: int = 8080, max_points: int = 300_000, block: bool = True):
    try:
        import viser
    except ImportError as e:
        raise SystemExit("viser kurulu değil:  pip install viser") from e

    server = viser.ViserServer(port=port)
    server.scene.set_up_direction("-y")          # OpenCV: y aşağı

    centers = [pred.poses[:, :3, 3]] + ([scene.gt_poses[:, :3, 3]] if scene.gt_poses is not None else [])
    extent = float(np.ptp(np.concatenate(centers), axis=0).max()) or 1.0
    scale = 0.04 * extent

    def add_cams(prefix, poses, K, color):
        hs = []
        for i, T in enumerate(poses):
            fy, cy = K[i][1, 1], K[i][1, 2]
            h = server.scene.add_camera_frustum(
                f"/{prefix}/cam_{i}", fov=float(2 * np.arctan(cy / fy)),
                aspect=float(K[i][0, 2] / cy), scale=scale, color=color,
                wxyz=_wxyz(T[:3, :3]), position=tuple(T[:3, 3]))
            hs.append(h)
        return hs

    pred_K = pred.K if pred.K is not None else scene.K
    cams = {"Tahmin kameraları": add_cams("pred", pred.poses, pred_K, PRED_COLOR)}
    if scene.gt_poses is not None:
        cams["GT kameraları"] = add_cams("gt", scene.gt_poses, scene.K, GT_COLOR)

    cloud = {}  # ad -> handle

    def _sub(n):
        return np.random.default_rng(0).choice(n, max_points, replace=False) if n > max_points else slice(None)

    def draw_pred(_=None):
        if "pred" in cloud:
            cloud["pred"].remove()
        thr = np.percentile(pred.confidence, conf_pct.value) if len(pred.points) else 0
        keep = np.where(pred.confidence >= thr)[0]
        keep = keep[_sub(len(keep))]
        col = pred.colors[keep] if pred.colors is not None else np.tile(PRED_COLOR, (len(keep), 1))
        cloud["pred"] = server.scene.add_point_cloud(
            "/pred/points", points=pred.points[keep], colors=col.astype(np.uint8),
            point_size=size.value, visible=show_pred.value)

    def draw_gt():
        if scene.gt_points is None:
            return
        idx = _sub(len(scene.gt_points))
        cloud["gt"] = server.scene.add_point_cloud(
            "/gt/points", points=scene.gt_points[idx].astype(np.float32),
            colors=np.tile(GT_COLOR, (len(scene.gt_points[idx]), 1)).astype(np.uint8),
            point_size=size.value, visible=show_gt.value)

    with server.gui.add_folder("Göster"):
        show_pred = server.gui.add_checkbox("Tahmin noktaları", True)
        show_gt = server.gui.add_checkbox("GT noktaları", scene.gt_points is not None)
        cam_boxes = {k: server.gui.add_checkbox(k, True) for k in cams}
        conf_pct = server.gui.add_slider("Düşük güveni gizle (%)", 0, 99, 1, 0)
        size = server.gui.add_slider("Nokta boyutu", 0.001, 0.1, 0.001, 0.01)

    conf_pct.on_update(draw_pred)
    size.on_update(lambda _: (draw_pred(), draw_gt()))
    show_pred.on_update(lambda _: cloud["pred"].__setattr__("visible", show_pred.value))
    show_gt.on_update(lambda _: "gt" in cloud and cloud["gt"].__setattr__("visible", show_gt.value))
    for k, box in cam_boxes.items():
        def _toggle(_, k=k, box=box):
            for h in cams[k]:
                h.visible = box.value
        box.on_update(_toggle)

    draw_pred()
    draw_gt()
    print(f"viser çalışıyor: http://localhost:{port}   (mavi=tahmin, yeşil=GT)")
    while block:
        time.sleep(1)
    return server
