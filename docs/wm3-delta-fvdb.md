# WorldMirror 3 / Delta3R → direct fVDB mesh (experimental)

Two alternative front ends, not three models to run in sequence. Both output a depth field and a camera per RGB frame: no Gaussian fit, training, Gaussian PLY or COLMAP solve is needed. Input prediction contract and CPU tests verified; actual PRO 6000 network inference and mesh acceptance remain separate gates.

## Reproducible handoff

Use upstream [bd53ee7](https://github.com/Wang-pengfei/WorldMirror-3/tree/bd53ee7d7c2c3f686139675b4e5182374fce0831). Pass `--export-format frames` to either model and wait for successful completion. For an unordered photo collection choose WorldMirror 3; for Delta3R use an ordered video or a verified capture-order sequence, not an arbitrary directory sorted by name. For an A/B, use the same 16 frames at the same calibrated resolution. Per-model autofocus/crop preprocessing can differ: do not compare by raw pixel coordinates without accounting for the preprocessor. Do not fit a separate per-frame scale.

```sh
python -m fvdb_mesh.prediction_frames RESULTS OUTPUT
python -m fvdb_mesh.direct OUTPUT/scene.npz OUTPUT/mesh.ply
```

The first command is CPU-only. The second uses the same fVDB CUDA direct TSDF + Marching Cubes helpers as the verified WM2 experiment; it does **not** call the WM2 A/B benchmark (that CLI requires Gaussian PLY). Output is a vertex-colored triangle mesh in relative scene units, not a metric map or a validated collision/navigation surface.

* Schema 1 `cameras.npz` contains OpenCV c2w, intrinsics, filenames, width/height and time. Frame `frames/000000.npz` et seq. contains RGB, camera-axis Z and confidence on the **processed** pixel grid. No inversion, Euclidean-range conversion or GL transform on this path.
* Map validity is finite positive Z and finite confidence; confidence is not a calibrated probability. Set a per-model `--min-conf` if validated. Optional `--masks DIR` reads aligned per-frame bool arrays `000000.npy`, True=retain. Official WM3 sky/edge and visibility filtering on the point cloud is **not stored** as a dense frame mask. Without an external mask we do not claim sky removal, and lack of a surface does not mean free space.
* This prototype is deliberately limited to 2–64 frames and at most 64 Mi pixels. KV's bounded model state does not imply a bounded volume or unbounded ingestion. After Delta3R VO loop closure, rebuild this small TSDF from the finalized poses and scale-corrected depths; never integrate both old and new estimates for the same observations.
* Use an independent held-out view or known synthetic scene geometry for validation. Verify positive depths, coverage after masking, nonempty finite mesh, reprojection and proportions, and avoid describing same-input reprojection as ground truth.

## GPU gate and rights

* Official pyproject pins Python 3.11, torch 2.7.1+cu126 and torchvision 0.22.1+cu126. Its optional SM90 wheels are not Blackwell wheels. On PRO 6000 SM120, first test a Blackwell-capable matched torch/torchvision wheel pair in an isolated environment, `WM_BACKEND=torch` (also `DELTA3R_BACKEND=torch` where explicitly set). FDA has a non-native PyTorch path; upstream calls non-Hopper Delta3R experimental. No forced Hopper kernel, source build or CPU fallback masquerading as GPU inference. Check real BF16 GPU calls and zero silent fallback. Build on CPU first, reuse the separate fVDB 0.7.0 / torch 2.14.1+cu130 working image for fusion if ABI requirements do not match.
* CPU-stage only the pinned inference weights; no training auxiliaries. Upstream pins WM3 HF commit b74bbf7a835b70f58b1a5287170463f69bd1c26b and Delta3R aecfa713ec6a3b72de876486ab6862c2661fcf8e (model.safetensors sha256 e0279b9938bd33db40596873541f1b549f6ea4d34a41484d170cb1eac5de5917).
* Upstream code is Apache-2.0. The [WM3 HF repository](https://huggingface.co/wangpengfeiatpolyu/WorldMirror-3/tree/main) did not list a model license in its card metadata or provide a separate license file on 2026-12-31; do not infer redistribution or commercial rights. [Delta3R weights](https://huggingface.co/TeslaYang123/Delta3R/blob/main/License.txt) have Tencent community terms expressly excluding EU/UK/South Korea. Review rights before use or publishing an endpoint; outputs and code are different from weights. No weights in this repo.
* Proposed private test only after rights and dependency gates: one card, cumulative 900 GPU seconds for both models plus both fusions, no retries, stop at first incompatible operator, scale to zero. At $0.000942/s, GPU ceiling ~$0.85; compute, cache/storage and transfer are separate. This is a budget guard, **not** a measured or promised runtime. Record actual card, backend, versions, weights, startup/inference/fusion/IO times, peak memory, output hash, geometric QA and clean shutdown.

