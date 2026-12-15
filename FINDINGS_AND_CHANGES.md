# evalkit: what we found and what changed

10 December 2026. Starting point: the `evalkit.zip` uploaded that day (37 tests, all passing).

## How it was tested

- 132 tests now: your original 37, unchanged, plus 95 new ones (44, 41 and 10 from the three audits).
- A small synthetic scene with exactly known answers runs through the metrics. A perfect model gets ATE 0, AUC 1.00 and a depth error of 0.01%.
- Two rules are tested: moving, rotating or scaling the model's output changes no score, and neither does the photo order (except RPE).
- The real VGGT-Omega network and the real MUSt3R code ran through the adapters on a CPU with **random weights**. This checks shapes, photo order, masks and file formats. It says nothing about accuracy.
- AUC@30 still equals the official VGGT-Omega metric code exactly (20 random scenes).

### Not tested yet

- **Real model weights on a GPU.** Start with one small scene.
- **MUSt3R's retrieval mode, which exp03 uses by default.** It needs `asmk` and `faiss` in the MUSt3R environment, and the `..._codebook.pkl` file next to the retrieval weights. To run without it, delete `--retrieval {retrieval}` from the `command` line in exp03.
- **The Unity C# snippet** in README section 5. It was written without access to Unity.

## Bugs that gave wrong numbers

| # | What was wrong | What changed | Where |
|---|---|---|---|
| 1 | If the model put every camera on the opposite side of the scene, alignment used a negative scale: ATE was 0 and the point cloud came out inside out. | The scale is always positive. When positions contradict orientations, alignment uses positions only and warns. The same test now gives ATE 3.92. | `align.py` |
| 2 | ATE changed when only the camera orientation was wrong (about 6% of the camera spread for a 5 degree error). | ATE does its own positions-only alignment, the standard definition. Point cloud, depth and RPE still use positions and orientations. | `metrics/pose.py` |
| 3 | With mixed photo sizes, 31% of the 3D points came from the white bars VGGT-Omega adds, and 12% of person pixels escaped the mask. | Black, white and mask images go through the model's own loader, which shows where the bars and people are. Both are now 0%. Works for any model. | `models/pixelmap.py` (new) |
| 4 | The depth metric refused 3:2 photos, and 16:9 and 4:3 photos at resolution 416. | Ground-truth depth gets the same crop and bars as the photo. | `metrics/depth.py` |
| 5 | MUSt3R returns photos in a different order, so poses were compared with the wrong photo (AUC 0.01 instead of 1.00 with 60 photos). | Every pose must arrive with its file name, and is matched by it. | `models/must3r_adapter.py` |
| 6 | With `mask_dynamic`, masked people would still make points in MUSt3R runs. | Those points are dropped. An export without this information is refused. | same |

## Results that did not match their label

| # | What was wrong | What changed |
|---|---|---|
| 7 | Changing the confidence threshold and rerunning kept the old result under the new config. | A changed setting gets its own folder: `exp01`, `exp01_1`, `exp01_2`. The `run_id` in its config matches. If only `post` changed, the model is not run again. The same settings resume in their own folder. |
| 8 | If one metric failed on a scene, that scene was left out of the average and the report said 0 failures. | If the model failed, metrics that run from 0 to 1 score 0. Every metric that does not cover all scenes is listed. |
| 9 | Two models could be averaged over different scenes. | Each metric is compared over the same scenes for all runs, and the number of scenes is shown. |
| 10 | Raw GPU output was deleted when a post step failed. | It is kept, and the next run continues from it. |
| 11 | `--reprocess` hid the "old config" warning and did nothing, silently, when the raw file was missing. | Both cases now warn. |
| 12 | Scenes removed from the config were still averaged if their files were on disk. | They are ignored and listed. |
| 13 | Two runs with the same name overwrote each other in the comparison. | The folder name tells them apart. |
| 14 | When the real camera does not move, the scale is unknown, but metre-based results were averaged anyway. | Those metrics are skipped for that scene. |
| 15 | `--scenes` overwrote the full report. | It writes `metrics_partial.json`. |

Only a model failure scores 0. Running out of memory, setup errors, post-step errors, unreadable data and scenes not run yet are labelled separately and not penalised. Memory is a limit of the hardware, not a mistake by the model, so a scene that runs out of memory is left out of the averages instead of scoring 0.

## Data loading

| # | What was wrong | What changed |
|---|---|---|
| 16 | The Unity checker said "ok" to four wrong matrix formats. | It checks the raw matrix, each camera separately, and known points (`check_points`). It catches all 7 wrong exports tried. The loader also refuses mirrored or column-order matrices. |
| 17 | Two photos with the same file name in different folders could get the same COLMAP pose. | Neither is used, with a warning. |
| 18 | Phone photos saved sideways were given to the model sideways. | They are turned upright. With COLMAP poses they are not, because the poses belong to the sideways image; you get a warning. |

## Smaller changes

- `extrinsics_are_w2c` is now `true` in exp01 and exp02, confirmed in the VGGT-Omega source. `auto` looked at ground truth and could choose wrongly.
- Group stitching warns when the shared photos barely move or disagree. It cannot repair the scale in that case.
- MUSt3R reports its own model time and GPU memory. Before, the time included loading the weights and the memory was measured in the wrong process.
- exp03 uses the same `point_stride` as exp01 and exp02, because a denser cloud gets a better Chamfer and F-score. The comparison warns when point counts differ by more than 2x.
- Masked runs no longer count depth on blacked-out pixels. Compare exp01 and exp02 on `AbsRel_static`.
- RANSAC reports how many cameras it used. Poses that are not valid rotations are rejected. Grouped runs keep their notes.
- All text files are read and written as UTF-8, so Turkish characters are safe on Windows.
- **New:** `tools/must3r_export.py`, the script exp03 was missing.

## Second audit, same day

Two lists were merged: ten issues Claude found in the fixed version, and six from `bulunan_hatalar.md`. Every item was reproduced before it was changed.

### Wrong numbers

| # | What was wrong | What changed |
|---|---|---|
| 19 | Points on the sky counted as reconstruction error. For the same perfect model, Chamfer went from 0.23 to 5.71 depending only on how far away it put the sky. It also hid the effect of masking people (0.719 against 0.715). | Points that look at no real surface are left out, judged from ground truth only. Chamfer no longer depends on the sky, and the same comparison is now 0.053 against 0.031. |
| 20 | If Unity wrote the far plane (999.9 m) for sky, a perfect model got a 12% depth error. | Anything beyond 99% of the far plane counts as sky. The checker reports far planes below that. |
| 21 | New photos in the same folder were scored with old predictions, without a warning. | Photos and masks have a fingerprint. `run.py` runs again, and `evaluate.py` refuses the old prediction. |
| 22 | A model that crashed on a still-camera scene got 0 for metrics nobody can measure there. (list item 3) | No penalty for those metrics. |
| 23 | A missing or broken photo was blamed on the model, which then scored 0. | It is labelled as a data problem and not penalised. |
| 24 | Masks did not turn with photos stored upside down, mirrored, or square and sideways. A mask with swapped width and height crashed. (list item 4) | All 8 EXIF codes work. A wrong shape gives a clear message. |
| 25 | With cropped photos of different sizes, MUSt3R's `Depth_valid_frac` was too low. (list item 6) | Filler pixels are marked and not counted. |
| 26 | On a COLMAP scene with an almost still camera, a correct model was labelled as failed. (list item 2) | RPE is skipped there. The old label was wrong, but no zeros were ever written. |

### Running and files

| # | What was wrong | What changed |
|---|---|---|
| 27 | The Unity checker did not look at depth values or mask positions. | It compares them with the true points. It catches upside-down depth or masks, distance along the ray, wrong units, and sky written as the far plane. |
| 28 | Windows paths failed on Kaggle, files with a BOM did not load, and decimal commas loaded 24 cameras for 12 photos. | The first two are read correctly. The third stops with an explanation. |
| 29 | If Kaggle stopped mid-run, earlier failures were forgotten. | They are saved after every scene. |
| 30 | A failed `--overwrite` deleted the earlier good result. | It is kept, with a warning. |
| 31 | After several `post`-only changes, the model ran again for scenes that already had raw output. (list item 5) | All numbered folders of the experiment are searched. |
| 32 | MUSt3R's model time included loading the retrieval weights. (list item 1, in part) | That time is subtracted. |
| 33 | Output sent to a file could crash on Western European Windows. `metrics.json` could contain `NaN`. Depth scores disappeared when photo groups had different sizes. | All three fixed. |

### List item 1: the GPU crash does not happen, but the safeguards were added

The list says `tools/must3r_export.py` would crash on a GPU because `.cpu()` is missing.

**Why it is not a bug.** `must3r_inference` moves everything our script reads to the CPU before returning it (`must3r/demo/inference.py`, lines 227-233 in commit `efc5b08`). This was checked in two ways:

- Reading the code. Both modes, with and without retrieval, end in the same lines.
- A trace that marks every tensor passing through MUSt3R's own `.cpu()` step. `pts3d`, `pts3d_local`, `conf`, `focal`, `c2w` and `cams2world` were all marked. The focal lengths, images and file names come back as plain Python or NumPy values.

Only `true_shape` stays on the GPU, and our script does not use it. The trace ran on a CPU without retrieval. A real GPU run has not been done yet.

**What was changed anyway.** The suggested `.detach().float().cpu().numpy()` is in the script, so it keeps working if MUSt3R changes this later. The rotation clean-up can no longer return a mirrored rotation either. MUSt3R's pose solver never returned one in 2,000 deliberately bad cases. The retrieval timing in the same list item was a real bug (row 32).

## Third audit: code level, same day

Every file was read line by line, with static analysis and a list of the lines no test had run.

| # | What was wrong | What changed |
|---|---|---|
| 34 | When the Unity camera moved only millimetres and the model's cameras jittered by centimetres, the whole scene was shrunk to fit (scale 0.01, Chamfer 9.9 for a correct cloud). | The camera counts as still, and metre-based metrics are skipped for that scene. |
| 35 | Masks were silently not found for photo names with dots, such as `WhatsApp Image ... at 12.30.15.jpeg`. | They are found. |
| 36 | COLMAP results in the default `.bin` format were silently ignored, so the scene had no ground truth. | There is a warning with the command that converts them. They are still not read directly. |
| 37 | If one photo had no depth entry, depth was silently dropped for the whole scene. | The loader warns, and the Unity checker reports it. |
| 38 | A typo in a metric name was only found after the GPU run. | `run.py` stops before it starts. |
| 39 | GPU memory was cleaned up too early after a failure, while the failed scene still held it. | The cleanup runs after that memory is released. Checked on a CPU with a stand-in object. |
| 40 | With RANSAC on and noisy cameras, the alignment could move a point 5 m away by up to 20 cm depending only on the photo order. | More attempts and a refinement step bring that down to 5 cm. With low noise it is zero. |
| 41 | Scenes with one photo filled the report with errors. | The metrics are listed as skipped. |

## Deliberately not changed

These are in README section 6: the 512 checkpoint, crowd density as text (`"25%"`), RPE, no penalty for ATE, Chamfer and AbsRel, mixed photo sizes, and Kaggle storage.

- `rpe` is still listed in the exp configs. Delete it there if your photos are unordered.
- Decimal conditions being skipped is a choice, not a bug. An earlier version of the audit called it one.

## Things to know

- Predictions made with the old code are recomputed automatically, because the adapters changed.
- A folder created by a `post`-only change reads the raw predictions from the earlier folders. Keep them.
- Chamfer and F-score are not comparable with numbers from before the second audit, because sky points are now left out. `ignore_sky: false` on the `chamfer` metric restores the old behaviour.
- Without depth files, the sky is found from `points.npy`. That is approximate: a few sky pixels remain along the horizon. Export depth, with 0 for sky, if you can.
- For upside-down, mirrored and square photos, evalkit assumes the mask was drawn on the photo as stored in the file. Nothing in the files can confirm this.
- If all cameras stand on one straight line, ATE alone cannot show that their order is reversed. `RTA_signed` and `AUC_signed` can.
