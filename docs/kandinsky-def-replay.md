# Kandinsky DEF capture/replay contract (offline candidate)

## Existing real runs cannot be replayed

Readback of the exact two already-existing runs in the private
`kandinsky3d-store-v2` Volume confirmed these files only:

| Run | geometry.glb | textured.glb | receipt.json |
|---|---:|---:|---:|
| PRO6000 `73cd80b4486740e4a8df92ef23853b2a` | 2,700,824 B | 5,713,884 B | 2,052 B |
| L40S `7140335994fd4d8fb73e6fb72524df6c` | 2,700,824 B | 5,309,724 B | 8,708 B |

The corresponding local downloads additionally have lifecycle and, for L40S,
CPU-gate/image identity receipts. Neither run saved the six neural predicted
view maps, camera conditioning arrays, raw bake buffers, or actual UV/DEF
NPZs. `CpuStage.close()` deleted the private temporary working directory;
the receipt preserves hashes, byte counts and validation metrics, not the
payload arrays. Final GLB textures do not uniquely determine original view
predictions or observed texels. **No historical real 2K same-buffer A/B is
possible; do not substitute rendered GLB textures or invent missing inputs.**

## Optional future capture

The standalone `kandinsky3d_lane/def_replay.py` implements a local codec and
CPU replay. It is not imported by the normal Modal runner and does not
change PRO6000 baseline or current L40S candidate settings.

At the exact `texmod.run_def(prepared_mesh, views, rendered, resolution, ...)`
entry in a separately approved real GPU request, an explicit opt-in capture
could write these private per-run files before their buffers are lost:

| Artifact | Exact contents |
|---|---|
| `input.npz` / `input.json` | Prepared vertices/faces/UV and vertex normals, validated normalized geometry, six original predicted five-channel view maps (RGB/roughness/metallic), each view's exact position/depth/cosine/world-to-camera arrays, render/input shapes and dtypes, 2K UV resolution, view weights, conflict threshold and ownership factors, explicit original device and capture provenance, pinned upstream commit, SHA-256. |
| Optional `uv.npz/json`, `def.npz/json` | Exact stage artifacts copied while the CPU subprocess directory still exists, not regenerated and labeled as original. Validate each digest, prepared surface identity, resolution and UV→DEF binding. |
| `output.npz` / `output.json` | Raw upstream `uint8[H,W,5]` baked output and boolean observed mask **before** any PNG or GLB material packing. Bind to input digest. |
| Existing invocation receipt | Exact source and weight revisions, device/precision, seed/global RNG, image digest, GPU metrics and lifecycle. |

Call `capture_inputs(...,kind="actual_model_prediction",source_device="cuda:0")`
with the true run_def arguments, and `capture_outputs(...,baked,observed)`
with its actual return. If the overlap path is used, copy actual
`capture_stage_artifacts(...,cpu_stage.directory)` before `CpuStage.close`.
A capture is opt-in only because it adds CPU serialization, disk/Volume
I/O and storage; estimate ~0.3–0.4 GB per 2K/SIX×512 capture including
the optional large stage NPZs, depending on dtypes/mesh and without
guaranteeing size. Use the existing private per-run directory, commit
its complete artifact manifest last, and never publish user assets.
No actual model capture or cloud run has been started.

For replay, always keep the prepared atlas fixed (do not rerun xatlas).
Verify the input/captured output/optional stage hashes and exact
normalized geometry. Run upstream DEF on CPU and the candidate's same
cached raster/F2 context/Dijkstra binder on CPU, passing identical
captured predicted views and conditioning arrays. Compare five raw PBR
channels element-by-element, observation mask, and original captured
output. For original **GPU** capture, comparing its final result with
CPU replay is diagnostic (CUDA/CPU arithmetic can differ); the equal
CPU-device baseline/candidate outputs are the controlled comparison.
If exact stage artifacts were intentionally omitted, recompute CPU
preparation from the exact captured mesh and label it as offline
recomputed, not historical stage evidence. Corrupt or incomplete captured
stage sets fail rather than silently substitute.

Keep precomputation/artifact-read time separate from baseline and
precomputed candidate DEF time. The latter excludes the preparation
which overlaps model loading/diffusion in a live GPU request.

## Offline synthetic evidence

A CPU-only test using pinned upstream code, actual xatlas and Blender
5.3.1 CPU AOVs, 1,292-face two-piece synthetic mesh, and **intentionally
synthetic** view textures created an immutable 128² capture, then replayed
it in a separate local process. Both original/captured CPU baseline and
precomputed candidate produced 10,254 directly observed texels, zero
observed-mask differences and five raw PBR channel max errors `[0,0,0,0,0]`.
Raw output SHA-256 for both:
`0bfe6f71d897ade684122f8b99d8a5709d31f91580409490a794ac142dcfb9c2`.
The captured and replayed CPU baseline also matched exactly. Input
SHA-256 `4159a99ffbf466782f63ca3392fbf44b6d12182abd0fed274a3e721453d7db12`;
two Dijkstra reuses. The final independent replay verified all five surface arrays, six F2
context arrays, adjacency graph, patch/graph/raster statistics exactly.
Baseline DEF 0.3426 s, candidate preloaded DEF 0.1141 s, input read
0.0552 s, stage read 0.0338 s, equality check 0.0011 s. On a copy of
the same synthetic capture with no stage NPZs, offline precompute
0.1661 s also yielded exactly matching raw outputs/observations, with
provenance explicitly `recomputed_offline_from_exact_prepared_mesh`.
These small fixture timings are not overall or GPU latency.

A second **synthetic** capture exercised the full 2048² UV and all six
actual 512² Blender CPU conditioning views with synthetic five-channel
view maps. The mesh remained the same 1,292-face fixture (not a
historical real prediction). All eight capture files total
281,380,617 bytes, including input.npz 63,025,162 B, output.npz
25,166,336 B and exact def.npz 193,102,684 B. Independently replayed
fixed inputs, SHA-256 `2a05199aafb11342e21ca154406d2b8dc869ba22cda30811ee9e584a48578f48`:

| Full-size synthetic replay check | Outcome |
|---|---|
| Raster valid/face ID/barycentric/position/normal arrays | Exact |
| F2 faces/vertices/UV/domain/labels/stats/graph/patch/raster stats | Exact |
| Directly observed texels | 2,705,320 |
| Observed-mask differences | 0 |
| RGB, roughness, metallic max errors | 0, 0, 0, 0, 0 |
| Original raw capture vs rerun CPU baseline | Exact |
| Dijkstra reused | 2 |
| Raw PBR hash (both implementations) | `2c45ae970f436613781219358e487b4d5ef62050204c7752d0149ef782c5f5b0` |
| Observed-mask hash | `2807a40f9e3d851a08fbebd018602622693354dbc4fa0103182220a4c27101e1` |
| Baseline CPU DEF / preloaded candidate CPU DEF | 13.4631 s / 12.0405 s |
| Input read / actual stage read / equality check | 0.4764 s / 1.5626 s / 0.0225 s |

Full-size synthetic local replay had controller peak 3,281,661,952 B
and replay-process kernel RSS high-water 2,751,672,320 B; not added
together. The controller scope was visible v2, limit null. Neither
result is a real neural 2K model-view quality comparison or a GPU
throughput measurement.

The optional local replay host snapshot reuses the Direct3D sampler's
v2/v1 controller + process `VmRSS/VmHWM` separation. It explicitly finds
the process cgroup or mounted controller where visible, reports current
and kernel peak separately, and reports null for missing controller
fields. On local WSL, the synthetic 128² replay observed v2 current
~1.49–1.50 GB and kernel peak 1.572 GB, while process live RSS was
~0.30–0.34 GB; the cgroup limit was null. The snapshots and kernel
high-water evidence are not summed and not an estimate of whole-run
GPU worker memory or billing. Missing/v1/v2 tests pass. It is not wired
into the accepted GPU worker.

35 local regression tests passed, including the existing 31 and capture
integrity/missing-input, raw-channel mismatch and memory-controller
fallback checks. The accepted GPU calibration has not been rerun.

Reproduce offline (the paths below must point to the pinned upstream
checkout and the verified Blender binary; output directory must not exist):

```sh
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python tests/probe_kandinsky_cpu_overlap.py \
  --upstream /path/to/pinned/Kandinsky3D/kandinsky3d \
  --blender /path/to/blender-5.3.1-linux-x64/blender \
  --uv-resolution 128 --render-resolution 128 \
  --capture /tmp/def-fixture --out /tmp/def-fixture-report.json
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python tests/replay_kandinsky_def_capture.py \
  --capture /tmp/def-fixture \
  --upstream /path/to/pinned/Kandinsky3D/kandinsky3d \
  --out /tmp/def-replay-report.json
```

For full atlas coverage on the same synthetic fixture replace the two
resolutions with `--uv-resolution 2048 --render-resolution 512`. For a raw
capture integrity replay use the saved capture from the exact run, not a
new independently generated sample.
