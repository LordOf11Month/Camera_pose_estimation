"""MUSt3R -> evalkit export. MUSt3R'nin kurulu olduğu ortamda çalışır; normalde `must3r` adaptörü çağırır.

    python tools/must3r_export.py --images KLASOR --probes KLASOR --out out.npz --weights MUSt3R_512.pth \
        [--retrieval MUSt3R_512_retrieval_trainingfree.pth] [--must3r-repo /yol/must3r]

Çıktı biçimi: evalkit/models/must3r_adapter.py başı. Bu ortamda evalkit için yalnız numpy, scipy ve pillow gerekir.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--probes", help="adaptörün yazdığı sonda görüntüleri: {black,white,mask}/<ad>.png")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--retrieval", default=None, help="retrieval ağırlığı; verilirse anahtar kareler benzerliğe göre seçilir "
                                                      "(sırasız fotoğraflar için önerilir). asmk ve codebook dosyası ister")
    ap.add_argument("--must3r-repo", default=None, help="must3r pip ile kurulu değilse repo klasörü")
    ap.add_argument("--image-size", type=int, default=512)
    ap.add_argument("--point-stride", type=int, default=2, help="VGGT-Omega'nın point_stride değeriyle aynı olsun")
    ap.add_argument("--num-mem-images", type=int, default=50)
    ap.add_argument("--max-bs", type=int, default=1)
    ap.add_argument("--amp", default="", choices=["", "fp16", "bf16"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if a.must3r_repo:
        sys.path.insert(0, a.must3r_repo)
    retrieval = None if a.retrieval in (None, "", "None") else a.retrieval

    import torch
    import must3r.demo.inference as M
    from must3r.model import load_model
    from evalkit.console import safe_console
    from evalkit.data.conventions import orthonormalize
    from evalkit.data.prediction import pad_stack
    from evalkit.models.geometry import flatten_pointmaps
    from evalkit.models.pixelmap import KINDS, read_probes

    safe_console()
    files = sorted(str(p) for p in Path(a.images).iterdir() if p.is_file())
    model = load_model(a.weights, device=a.device, img_size=a.image_size)
    patch = model[0].patch_size
    cuda = a.device.startswith("cuda") and torch.cuda.is_available()

    # model süresi = must3r_inference − (fotoğraf okuma + retrieval ağırlığı/codebook yükleme)
    real_load, load_s = M.load_images, [0.0]

    def timed(fn):
        def run(*args, **kw):
            t = time.perf_counter()
            try:
                return fn(*args, **kw)
            finally:
                if cuda:
                    torch.cuda.synchronize()
                load_s[0] += time.perf_counter() - t
        return run
    M.load_images, M.MUSt3R_Retriever = timed(real_load), timed(M.MUSt3R_Retriever)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad():
        scene = M.must3r_inference(model, retrieval, a.device, a.image_size, a.amp or False, files,
                                   min(a.num_mem_images, len(files)), a.max_bs, init_num_images=min(2, len(files)),
                                   batch_num_views=1, render_once=False, is_sequence=retrieval is None, verbose=False)
    if cuda:
        torch.cuda.synchronize()
    model_s = time.perf_counter() - t0 - load_s[0]
    M.load_images = real_load

    names = [Path(f).name for f in scene.image_list]              # MUSt3R'nin DÖNDÜRDÜĞÜ sıra
    host = lambda t: t.detach().float().cpu().numpy()             # MUSt3R çıktıyı zaten CPU'ya taşıyor; ileride değişirse de çalışsın
    arr = lambda k: [host(x[k]) for x in scene.x_out]
    pts, conf, local = arr("pts3d"), arr("conf"), arr("pts3d_local")
    colors = [(np.clip(np.asarray(im), 0, 1) * 255).astype(np.uint8) for im in scene.imgs]
    sizes = [c.shape for c in conf]
    f = np.maximum(np.asarray(scene.focals, np.float64), 1e-6)
    K = np.stack([[[fi, 0, w / 2], [0, fi, h / 2], [0, 0, 1]] for fi, (h, w) in zip(f, sizes)])
    out = dict(names=np.array(names), poses=np.stack([host(c) for c in scene.cams2world]).astype(np.float64), K=K,
               model_s=model_s)
    out["poses"][:, :3, :3] = orthonormalize(out["poses"][:, :3, :3])   # float32 yuvarlaması; yansıma üretmez

    valid = dyn = None
    if a.probes:                                                  # maske/kırpma: MUSt3R'nin kendi yükleyicisinden
        pr = {k: [v["img"].numpy() for v in real_load([str(Path(a.probes) / k / n) for n in names], size=a.image_size,
                                                      patch_size=patch, verbose=False)] for k in KINDS}
        pm = read_probes(pr["black"], pr["white"], pr["mask"], has_masks=True)
        if [p.shape for p in pm.pad] != sizes:
            raise RuntimeError("sonda görüntüleri ile model çıktısının boyutları farklı")
        valid, dyn = [~p for p in pm.pad], pm.dyn
        out.update(pixel_map=pm.to_input, dynamic_map=pad_stack(dyn, False))
    p, c, l, d, src = flatten_pointmaps(pts, conf, colors, valid, dyn, a.point_stride)
    out.update(points=p, confidence=c, colors=l, point_src=src)
    if d is not None:
        out["point_dynamic"] = d
    z = [np.where(np.isfinite(m[..., 2]), m[..., 2], 0).astype(np.float32) for m in local]
    out["depth"] = pad_stack(z if valid is None else [np.where(v, m, 0).astype(np.float32) for v, m in zip(valid, z)])
    if cuda:
        out["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
    np.savez(a.out, **out)
    print(f"yazıldı: {a.out} ({len(names)} fotoğraf, {len(p)} nokta, model {model_s:.1f} sn)")


if __name__ == "__main__":
    main()
