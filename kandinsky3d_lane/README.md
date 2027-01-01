# Kandinsky3D: geometry → texture

**Experimental candidate; end-to-end single-GPU smoke acceptance passed on 2027-01-01.** The first approved attempt stopped at Blender 4.1.1 before weight loading. The independently approved retest with Blender 5.3.1 completed geometry and texture, producing two verified 150,000-triangle GLBs (the textured GLB contains two embedded 2K PBR textures). This is a one-input, private compatibility acceptance, not a production rollout or a visual-quality/speed ranking. Each new GPU attempt still requires separate authorization and the CLI requires explicit `--candidate`. This isolated lane does not change a deployed ComfyUI App. `geo` directly calls the authors' [LoadKandinsky3D and GenerateKandinsky3DMesh node implementations](https://github.com/ai-forever/Kandinsky3D/tree/9e93523d15308afc4dfe6a247b8640a82958b531/comfyui). `tex` calls their [native BF16 texture pipeline](https://github.com/ai-forever/Kandinsky3D/blob/9e93523d15308afc4dfe6a247b8640a82958b531/generate_texture.py), **not an official texture node**. `both` passes the in-memory mesh between them and checkpoints geometry before texturing. No ComfyUI Server or Sandbox is required. `geometry-api.json` is an optional ComfyUI API-format geometry graph. Headless acceptance does not certify a live ComfyUI frontend.

| Stage | Revision | Required bytes |
|---|---|---:|
| [Geometry](https://huggingface.co/ai-forever/Kandinsky3D-geo) | a01e741b | 14,668,358,738 |
| [DINOv3 ViT-H+](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m) | c807c9ee (upstream pin) | 3,362,434,129 |
| [Texture](https://huggingface.co/ai-forever/Kandinsky3D-tex) | 2dfe28d9 | 27,105,193,078 |

45,135,985,945 bytes total (~42.04 GiB), excluding image, compiler caches and outputs. Geo/tex model cards declare Apache-2.0; DINOv3 has separate gated terms and requires an approved account/credential. Do not assume terms based on PC location or another profile. No credentials enter the GPU worker. Use a genuine foreground RGBA cutout. No BRIA model, no remote code, and no pretending opaque RGB is a cutout. Texture-only does not download geometry/DINO or require the secret. Maintain upstream [third-party notices](https://github.com/ai-forever/Kandinsky3D/blob/9e93523d15308afc4dfe6a247b8640a82958b531/THIRD_PARTY_NOTICES.md); do not redistribute gated weights.

## Terra: one bounded acceptance

Run at repository root with project Python 3.12, Modal 1.7.1, Pillow (local test extras: pytest). Example: `uv run --with pillow python -m kandinsky3d_lane ...`. Use the intended **already active** CLI profile; no silent account switch. Example fixture from Terra: `D:\tmp\model3d-acceptance-0101\robot-reference.png` SHA-256 `1e284ff23629428940c5095cac4dbe8ffa161f748e3c71ecddf6984e01728535`. This is a compatibility test, not a visual-quality benchmark.

```powershell
python -m kandinsky3d_lane plan --mode both                   # offline; safe at any time
python -m pytest -q tests/test_kandinsky3d_lane.py            # offline
# Only after current workspace, cost and license have been approved:
python -m modal profile current
python -m modal app list --env main --json
python -m modal container list --env main --json
python -m modal volume list --env main --json
python -m kandinsky3d_lane prepare --mode both --profile yuqueaaa
python -m kandinsky3d_lane build-check --mode both --profile yuqueaaa
# Do not run unless a new GPU attempt has been approved:
python -m kandinsky3d_lane run --candidate --mode both --profile yuqueaaa --image D:\tmp\model3d-acceptance-0101\robot-reference.png
```

**Stop at first failure.** Each phase is an attached ephemeral App. `prepare` only: gated HEAD first, then allowlisted snapshots, validate LFS SHA-256 and config Git blob ID before commit to a private Volume V2. `build-check` only: build/cache the executable image on CPU, validate four native imports, both pipelines, five native ELF/SM120 cubins, local wheel checksums, weight receipts and the official node source contracts. Comfy Kitchen/Triton 3.3.1 cannot initialize its CUDA autotuner on a CPU-only container; no fake CUDA driver is used. The actual two Comfy node schemas and four small CUDA kernel fixtures run first inside the single approved GPU call, before loading model weights. `run` repeats the cheap CPU readiness gate first. One physical SM120 RTX PRO 6000, no compute-region pin, no automatic retries, min/buffer 0, max 1, single-use; startup 150s, execution 900s. Memory `(16384,65536)` refers to requested/maximum **MiB of system RAM on the GPU worker**. App and call IDs are written to the local receipt; on errors cancel/terminate the call, stop this exact App, then check `app info` is stopped AND its container list is empty. Never stop other workloads. If interrupted during provisioning and the CLI cannot confirm release, check these two API results independently before any retry. No detached jobs.

**Budget estimate, not billing receipt:** at $3.39/GPU-hour, 900s of compute ≈$0.85; with 150s of startup ≈$0.99, plus CPU/RAM (4 cores, 16–64 GiB), build, transfer, storage. Illustrative GPU-phase envelope ≈$1.20, **not a hard dollar cap**. First CPU image build and weight staging billed separately; isolated native build layers are bounded at FlexGEMM 10 min, Kandinsky ops 25 min, package 90 s, installation 150 s (other dependency/Blender layers separately bounded), preparation function 30 min. Verify current prices/quota. Existing matching image layers and intact model cache are reused.

## Expected output and limitations

* Geo-only: checkpoint defaults (coarse + detail, 2048 grid, no quality reduction for timing). Both: explicitly request 150,000 target faces before cleanup to bound UV work; do not report this as the unrestricted geometry benchmark. Tex-only: pass `--mesh path/to/mesh.glb` in addition to the RGBA PNG. Refuse external references, >150k faces, invalid coordinates/indices or empty geometry.
* Image build: upstream Python 3.12 / torch 2.7.1+cu128 / torchvision 0.22.1+cu128, SM120. Third-party deps use pinned binary wheels. No compatible published official Linux custom ops wheel was found at the inspected release; CPU image build creates a FlexGEMM wheel and the four Kandinsky ops in one separate native wheel, plus the pure-Python package. Dependencies and each source build have separate image layers. The CPU compiler/linker is explicitly GCC/G++, avoiding the missing clang++ inherited from the Modal Python distribution. No fallback to rebuilding C++/CUDA extensions on a paid GPU. Triton-generated kernels may compile on first use; namespaced Triton and FlexGEMM tuning caches are on the volume. This is not a promise of zero JIT.
* **Blender 5.3.1 candidate:** the latest stable Linux x64 release in the [official 5.3 release directory](https://download.blender.org/release/Blender5.3/) as checked 2027-01-01 (405,880,728 bytes; SHA-256 `32949925325bb85ee4273ea4c05841aa7abad81c5549c1543409f6824bc182fe`) contains a precompiled `kernel_sm_120.cubin.zst`. Its Linux binary and bundled ELF shared-library requirements are GLIBC ≤2.28 and GLIBCXX ≤3.4.22, within the CUDA base's Ubuntu 22.04 ABI. The replacement is a final image layer after existing verified native wheels. Blender [4.4 introduced Blackwell support](https://developer.blender.org/docs/release_notes/4.4/cycles/), and [4.2 renamed the AOV property](https://developer.blender.org/docs/release_notes/4.2/python_api/). The [5.0 compositor migration](https://developer.blender.org/docs/release_notes/5.0/migration/compositor_migration/) removed `Scene.node_tree` and changed file output APIs. The renderer uses the new standalone compositor node group, explicit individual-image EXR media type, named file outputs, and the original pass-prefix contract. Retain Cycles, upstream one sample / zero bounces, the six trained views, and output precision. Explicitly select the unique RTX PRO 6000 CUDA device for Cycles ray tracing; never silently fall back to CPU for that stage. Keep the four-pass file compositor on CPU as in the older renderer: Blender 5.3 changes the compositor default to GPU, which would otherwise create a second, headless graphics context. The model and Cycles rendering remain GPU-based. Stream Blender phase logs, limit discovery to 30 s and probe to 90 s, preserve full-render 180 s deadline, terminate the isolated process group on timeout, and reject blank normal/cosine AOVs. CPU `build-check` runs the same six-view fixture at 32 px with explicit CPU rendering and no CUDA claim; the unique GPU probe must still pass before loading weights. Both the six-view CUDA fixture and the actual model conditioning render passed on the approved 5.3.1 GPU retest below.
* GPU receives no HF token and runs the pipelines from pinned local files. Geometry disables default pageable CPU stage offload and keeps its modules on the 96 GiB GPU during the geometry stage; the separate texture pipeline is loaded after geometry weights are released. Use default texture diffusion steps, BF16 and checkpoint resolution (default UV 2048, **not 4K**). Record load, geo, UV, render, diffusion, bake, export separately; sampled device peak includes Blender and allocator peak is separately labeled. GPU result paths (in `kandinsky3d-store-v2`): `/kandinsky3d/outputs/<run_id>/`. Driver saves and independently revalidates delivered GLBs and their embedded material textures in `outputs/kandinsky3d/<run_id>/`. A successful mesh/export does not establish render fidelity, collision suitability or watertightness.
* Acceptance requires a same-input smoke run with two GLBs, embedded decodable base-color + packed metallic/roughness textures and matching digests, measured VRAM/time, plus a stopped App and zero owned containers. The retest below meets these compatibility criteria. Geometry-only is not geo+tex acceptance. The CLI planning status remains experimental; this record does not enable deployment.

## Acceptance record (2027-01-01)

The original CPU preparation on the private V2 cache validated **45,135,985,945 bytes** of weights. The CPU image built 101 binary dependencies and five SM120 native extensions; imports and cubin inspection passed. The approved single RTX PRO 6000 Blackwell Server Edition inference attempt used commit `f159fbc87a735aea22fa43a8a3fb59bb35278b3a`.

| Phase | Actual outcome |
|---|---|
| Native CUDA micro-fixtures (pcd_knn, voxels_from_points, SwiGLU, boundary_edges) | Passed, 14.8705 s |
| Official ComfyUI node schema import | Passed, 0.5481 s |
| Blender 4.1.1 32 px six-view cube probe | **Timed out**, 60.524 s |
| Total measured GPU compute | 76.4894 s |
| Peak sampled GPU memory | 1259 MiB |
| Geo/tex inference, GLB/PBR output | **Not reached; zero artifacts** |
| Release | Confirmed stopped App and zero owned containers |

The old subprocess bridge discarded buffered diagnostics on timeout, so the precise internal stall is unknown. Blender 4.1.1 predates Blackwell and its script did not explicitly activate the intended CUDA device; device probing or kernel load/compile is a plausible bottleneck, not a confirmed root cause.

The local Linux CPU-only A/B validated both official binaries on the identical asymmetric cuboid. The first 4.5.18 render had zero normal/cosine AOVs because the old script used the renamed AOV property. The compatibility fix, plus the new process supervisor, was verified with the following final comparison:

| Six-view CPU fixture | Blender 4.1.1 | Blender 4.5.18 LTS | Equality |
|---|---:|---:|---|
| 32 × 32 | 1.511 s | 1.403 s | 6/6 views, all passes exact |
| 512 × 512 | 1.528 s | 1.622 s | 6/6 views, all passes exact |

All position, normalized normal, depth, cosine and world-to-camera arrays were equal element-by-element in all 12 views; mask IoU 1.0. The 4.5.18 archive SHA-256 was `1109ac2261edee8d1074283ddefc6f150a7590e1d6c73ac00144ce64cc81ffad`; its evidence and candidate are retained at commit `603551f4e93a5c68975d919475a4a01cbd48e41d`.

The latest stable 5.3.1 initially failed on the removed compositor API and then on the new multi-layer EXR default. The two compatibility changes retain the same raw single-layer EXR outputs. Final CPU comparison against the same 4.1.1 baseline:

| Six-view CPU fixture | Blender 4.1.1 | Blender 5.3.1 | Max position difference | Other passes |
|---|---:|---:|---:|---|
| 32 × 32 | 0.616 s | 1.501 s | 0.00003052 (23 coordinates) | Exact |
| 512 × 512 | 1.645 s | 1.717 s | 0.00000191 (386 coordinates) | Exact |

Mask IoU 1.0, all position P95 errors zero, and normal, depth, cosine and camera arrays equal element-by-element at both resolutions. Both comparisons pass the tighter synthetic fixture gate (maximum per-pass absolute error ≤0.001 and mask IoU ≥0.999). 5.3.1 became the pinned candidate with no silent renderer fallback. These small CPU fixture timings are not GPU inference benchmarks. The then-current local 21-test suite passed, including timeout process-tree cleanup, preservation of an independent process, blank-AOV rejection and the candidate opt-in. This CPU-only phase used no cloud resources. The next incremental CPU build and separately authorized GPU retest are recorded below.

The subsequent Modal CPU incremental build reused every native wheel layer and produced six 5.3.1 render passes, but the EXR reader executed stale wheel bytecode despite patched source. The traceback used the original source line numbers, reproducing the unchecked-hash bytecode risk. The position pass is RGBA with vector coordinates stored as R→X, G→Y, B→Z, already verified against 4.1.1 in the CPU A/B. A separate small final image layer regenerates checked-hash bytecode and the live bridge must expose the patch marker; the test recreates unchecked-cache behavior. This avoids rebuilding or redownloading the Blender layer.

The final checked-hash bytecode layer passed 23 targeted local tests. The subsequent authorized Modal CPU preflight passed in 76.59 s, including a 1.812 s Blender 5.3.1 six-view CPU fixture. It reused the existing 45.14 GB weight cache and native image layers; the new bytecode repair layer took 6.14 s. The CPU receipt records image `im-RBUv63PYZiZAx2ILagHc0I`, four native imports, two pipeline imports, five SM120 native ELFs and two official node source contracts. The actual GPU image ID was not separately captured. CPU preflight still does not certify CUDA kernels; that gate ran on the retest.

### End-to-end approved GPU retest: Blender 5.3.1

Verified execution commit: `f7af504b1542d47d37b72113bb0bd2366f9d7586`. Run ID: `73cd80b4486740e4a8df92ef23853b2a`.

- One actual **NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120)**, Torch 2.7.1+cu128. Global scheduling (no compute-region pin); actual placement not measured.
- Same original synthetic robot PNG (1024² RGBA; SHA-256 `1e284ff23629428940c5095cac4dbe8ffa161f748e3c71ecddf6984e01728535`), seed 42. Pinned revisions and model digests from `models.lock.json`; geometry FP16, texture BF16, default checkpoint diffusion settings, geometry explicitly limited to 150,000 faces for texture UV budget, two 2048² PBR maps.
- Geometry GPU-resident during generation; its weights released before loading texture. No model download or native source build in the measured GPU inference. The four real CUDA microfixtures, two dynamic official Comfy node schemas, Blender CUDA probe, and six production conditioning views passed. Whole GPU process completed successfully.
- Result receipts are `result.json`, `infer-lifecycle.json`, `preflight-lifecycle.json` under local `outputs/kandinsky3d/<run_id>/`. Terra independently checked the two returned GLBs, their texture contents and lifecycle. Both preflight and inference Apps are stopped with zero owned containers; GPU App lifetime was 13:06:59–13:12:02 local time (303 s, not equivalent to billed GPU seconds). No new GPU work is needed to inspect and revalidate the delivered artifacts locally.

| Measured stage (CUDA-synchronized) | Seconds |
|---|---:|
| Four CUDA kernel fixtures | 15.3987 |
| Two Comfy node schemas | 0.5091 |
| Blender CUDA six-view 32 px probe | 1.8152 |
| Geometry model load | 15.6892 |
| Geometry generation | 143.8661 |
| Geometry GLB export | 0.0379 |
| Texture model load | 21.0285 |
| UV preparation | 25.0402 |
| Actual six-view conditioning render | 2.1018 |
| Texture diffusion | 20.1266 |
| Texture bake | 21.8468 |
| Textured GLB export | 0.3436 |
| **Measured compute wall** | **269.8689** |

The sum of the synchronized named stages is 267.8037 s; compute wall also includes uninstrumented intervals such as the geometry checkpoint, cleanup and supervision within its measured boundary. It excludes GPU provisioning/startup before that boundary and local artifact transfer. Device peak via 500 ms `nvidia-smi` samples was **30,475 MiB (29.7607 GiB)**, including Blender; PyTorch allocator peaks were 30,726,821,376 bytes allocated (28.6166 GiB) and 31,188,844,544 bytes reserved (29.0469 GiB). These are separate measurements, not additive. Exact billing and system RAM peak were not established by this receipt.

| GLB (independently checked) | Triangles | Bytes | SHA-256 |
|---|---:|---:|---|
| geometry.glb | 150,000 | 2,700,824 | `5cb3159434146001a7ddb7f7abd123935cec678478157897c9968913242054ef` |
| textured.glb | 150,000 | 5,713,884 | `3e98a51c60c79de6fcab5e5b0ef0d7d576a166dbde8952a81d92790097133fc6` |

The textured GLB's `TEXCOORD_0`, referenced base-color and metallic/roughness material slots, and both embedded RGB PNG images (2048×2048 each) passed range, digest and image-decode checks. The geometry export has no texture material. These checks establish valid outputs and PBR packaging, not texture faithfulness, physical topology, unrestricted geometry quality, actual per-face correspondence, Blender UI integration or thermally steady inference. The outputs remain in the user's private cache/local directory; no model or generated assets are published in this repository. The candidate remains opt-in and is not added to existing workflows or deployment catalog.

Reproduce the CPU-only A/B with verified local Blender installations and a checkout of the pinned source, then compare generated JSON:

```sh
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python tests/probe_kandinsky_blender.py \
  --upstream /path/to/Kandinsky3D/kandinsky3d/rendering \
  --baseline /path/to/blender-4.1.1-linux-x64/blender \
  --candidate /path/to/blender-5.3.1-linux-x64/blender \
  --resolution 512 --out compare.json
```

## Opt-in L40S and exact CPU overlap (2027-01-01 candidate)

The previously accepted SM120/PRO6000 `baseline` remains the default. The
new SM89/L40S + `cpu-overlap` path passed the separately approved end-to-end
single-input GPU smoke test below. It remains an opt-in experimental lane,
not a production default or a general quality benchmark. No deployment or
GPU is started by `plan`.

| Target | CUDA native build | Geometry attention | Blender CUDA cubin |
|---|---|---|---|
| RTX PRO 6000 | SM120 (unchanged validated layers) | upstream Kandinsky backend | SM120 |
| L40S | SM89, separate wheel/image and tuning cache | official FlashAttention2 | SM86 compatible with Ada SM89 |

The SM89 image forks **after** the same pinned source and 101 binary-wheel
layers. It compiles only the unavoidable FlexGEMM and four Kandinsky custom
ops for its actual architecture in CPU image layers; the SM120 build script,
wheel lock, renderer and build sequence remain unchanged. The first SM89
image needs those separate native/renderer layers; subsequent requests reuse
them. Both use Torch 2.7.1+cu128, Python 3.12, C++11 ABI1, the same pinned
45,135,985,945 bytes of model weights, and distinct SM89/SM120 Triton and
FlexGEMM cache namespaces. No architecture substitution or runtime native
source compilation. L40S additionally uses the upstream
[FlashAttention 2.8.3.post1 release](https://github.com/Dao-AILab/flash-attention/releases/expanded_assets/v2.8.3.post1)
binary `flash_attn-2.8.3.post1+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl`
(SHA-256 `f87164bb919f5597cb94f7485196be6ac7842b71d7bf8e9f8e9133b9045ab5ea`).
The CPU gate verifies imports, wheel manifest and actual cubins for the
selected profile; the L40S CUDA gate also runs FP16 and BF16 ragged FA2
attention against an FP32 reference before checkpoint loading.

Blender 5.3.1's verified release contains SM86 and SM120 cubins, **not SM89**.
[NVIDIA's Ada compatibility guidance](https://docs.nvidia.com/cuda/ada-compatibility-guide/)
allows SM86 cubins on SM89. The separate SM89 overlay explicitly selects
one L40S Cycles device (never CPU fallback); actual CUDA rendering passed
the six-view GPU gate on the accepted L40S request. A prior PRO6000 peak of 29.76 GiB makes the
48 GB L40S plausible, not guaranteed: geometry attention kernels and
workspaces differ. The actual one-input run measured 30.02 GiB peak GPU
memory on the L40S; other geometry sizes/inputs remain untested. We reject
the wrong GPU/name/compute capability or an unexpectedly small device.

### Exact CPU→GPU overlap

The measured preceding PRO6000 geometry generation took 143.87 s; UV took
25.04 s and DEF bake 21.85 s. The six-view CUDA render was already 2.10 s.
The new implementation targets the CPU stages without reducing denoising
steps, precision, 150k-face budget, 2K texture resolution, UV checks, or
material channels:

```text
GPU: geometry stage → release geo → load BF16 texture ─┐
CPU:                         xatlas + validated UV ───┘
GPU:                                      render → texture diffusion → inverse projection
CPU:                                      exact UV raster + F2 context ───────────┘
CPU:                                                    original F2 fill / one shared Dijkstra
                                                                → same GLB export
```

A private CPU subprocess inside the **same** GPU container starts after the
geometry checkpoint (or supplied texture-only mesh). This avoids an
additional GPU startup or Modal Function hop. It publishes the validated UV
mesh and then the exact upstream raster/graph as atomically written,
SHA-256-bound NPZ + JSON artifacts. The parent checks source/atlas identity,
triangle preservation, resolution and exact normalized positions/normals
before diffusion, and verifies those again when consuming DEF. No pickle,
cross-request artifact reuse or quality-changing GPU atlas substitute. Files
live only in a private per-request temporary directory, removed on close;
the final result contains their hashes, timings, validation, CPU peak RSS,
and reuse counters. F2 still uses the authors' OpenCV inpaint and weighted
Dijkstra; only the identical shortest-path result for RGB, roughness and
metallic is reused. The original inverse projection and ownership calculations
run unchanged. Two independent graph calls are saved; no seed/tie-breaking
approximation.

The CPU worker gets an empty CUDA device list, a new process group, bounded
UV 150 s (the author's xatlas limit remains 120 s) and remaining DEF prep
180 s. Failure propagates at phase boundaries and during each diffusion step;
the isolated process group is terminated and the owning App's existing
cancel/stop + release verification applies. A request still has only one
GPU, 900 s inference deadline, 150 s startup, retries=0, min/buffer=0,
max=1, 4 CPU cores, **16 GiB requested system RAM with 64 GiB burst ceiling**.
No extra CPU App is needed for each mesh; the GPU is nevertheless billed
while present even if it waits on CPU. This is overlap, not a promise of
independent CPU-only billing. The new receipt reports per-phase process/child
RSS, cgroup current/peak memory (when exposed, with scope), 500 ms sampled
cgroup peak, and the CPU subprocess peak separately, not added to VRAM.

### Local CPU evidence

Using pinned upstream `9e93523d...` and official Blender 5.3.1:
- On a 1,292-face asymmetric two-piece fixture with 128² UV, independent
  xatlas results matched; all six views' position/normal/depth/cosine and
  camera arrays were exactly equal between the PRO6000 and L40S renderer
  script CPU paths. Actual upstream inverse projection and F2 on five
  synthetic view channels yielded zero different values across RGB,
  roughness and metallic, 10,254 directly observed texels, exact raster/graph,
  and two Dijkstra reuses. Baseline DEF 0.3901 s vs precomputed candidate
  DEF 0.1347 s, **excluding** earlier CPU work. The tiny fixture's CPU
  subprocess UV wait was 2.07 s vs 0.254 s direct; this is deliberately not
  a claim of overall speedup on small meshes.
- Real previous 150k-face geometry artifact (same GLB SHA recorded above),
  full 2048² UV: independent xatlas atlases were identical; 75,002 source
  vertices → 88,283 seam vertices, 150,000 triangles preserved, area
  ratio 1.0. Upstream direct UV 40.81 s on local PC2 CPU vs candidate
  45.55 s wait **without concurrent model load**. In the candidate's
  UV phase, xatlas 42.1803 s, atlas validation 1.0188 s, surface equivalence
  0.2478 s (43.4725 s total). Direct raster+context 24.0452 s;
  separately computed raster position/normal/face ID/barycentric/valid arrays
  and F2 context array fields were exactly equal. This is a CPU preparation
  measurement, not end-to-end cloud GPU performance or 2K PBR visual quality.
  Final revised 150k/2K worker repeated successfully: 42.946 s UV
  (41.761 s xatlas), 0.083 s normalization, 6.5727 s UV raster,
  13.3930 s F2 context, 0.1077 s graph packing. DEF prepared NPZ
  210,983,196 bytes; child maxRSS 907.57 MiB including Python/CPU Torch.
  Exact parent normalization passed, 88,283 graph vertices and 2,781,014
  covered texels. Local no-overlap UV wait 45.68 s, DEF wait 20.50 s.
  These are PC2 CPU numbers; the earlier direct array A/B and final
  bounded-worker checks are separate runs.
- 31 local Linux tests pass. The actual synthetic CPU gate included in the
  new Modal image also passed locally (64², 1,944 observed texels, all five
  channels exact). The following real Modal CPU and GPU receipts validate
  the pinned implementation; local fixture timings are not cloud throughput.

To independently reproduce the small full CPU fixture:

```sh
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python tests/probe_kandinsky_cpu_overlap.py \
  --upstream /path/to/pinned/Kandinsky3D/kandinsky3d \
  --blender /path/to/blender-5.3.1-linux-x64/blender \
  --uv-resolution 128 --render-resolution 128 --out cpu-overlap-fixture.json
```

Use the same command's `--mesh <saved-geometry.glb> --uv-resolution 2048
--prepare-only` for a large CPU preparation comparison; use the same fixed
mesh for DEF comparisons so packing variations cannot bias the result.

### Acceptance commands and cost envelope

Only `plan` is free/offline. Confirm the intended active Modal CLI profile
and separate paid CPU/GPU approval before the subsequent steps; never
automatically retry failed GPU jobs.

```powershell
python -m kandinsky3d_lane plan --mode both --gpu L40S --optimization cpu-overlap
python -m kandinsky3d_lane build-check --mode both --gpu L40S --optimization cpu-overlap --profile yuqueaaa
python -m kandinsky3d_lane run --candidate --mode both --gpu L40S --optimization cpu-overlap --profile yuqueaaa --image D:\tmp\model3d-acceptance-0101\robot-reference.png --reproducible
```

`prepare` uses the same private Volume V2 receipts; do not re-download intact
weights. Smoke test one L40S call first and inspect actual GPU, FA2 errors,
renderer, outputs, stage timings, RAM/VRAM and exact App release. A fair
subsequent A/B needs an explicitly approved run for each configuration: same
`--gpu`, same `--mode tex --mesh <same geometry.glb>`, same RGBA input,
seed, revision and quality; compare `--optimization baseline` against
`--optimization cpu-overlap`. `--reproducible` also seeds the global texture
VAE RNG, which the upstream posterior sampling otherwise uses separately
from the diffusion generator; default behavior is unchanged. Test PRO6000
with the same commands using `--gpu RTX-PRO-6000`. Do not interpret
different GPU/attention backends as a strict numerical A/B. The first
GPU run for a new architecture includes warmup/JIT; compare separately.

Illustrative list prices from [Modal pricing](https://modal.com/pricing) on
2027-01-01: L40S $0.000553/s ($1.9908/h) vs PRO6000 $0.000942/s ($3.3912/h).
GPU-only L40S can be ~1.703× slower and still equal cost; assuming the same
4 CPU cores and 16 GiB minimum-request memory, that becomes ~1.607×.
At the previous PRO6000 measured compute wall 269.87 s, break-even GPU-only
L40S compute is ~459.7 s. At 1,050 s (900 s execution + 150 s startup),
L40S GPU-only envelope is ~$0.581, vs PRO6000 ~$0.989. Under nominal 4
cores / 64 GiB entire duration, add ~$0.204 (L40S ~$0.785, PRO6000 ~$1.193).
These are estimates, not hard spend caps or billing receipts: CPU image
build/download/storage/transfer, metered actual usage, region premiums and
startup may differ. The measured cloud results appear below. They do not isolate the effect of
CPU overlap, and aggregate cgroup RAM/Billing were unavailable. Keep the current
default until a controlled same-device A/B and workload-quality comparison.

### Approved Modal SM89 CPU and L40S GPU acceptance (2027-01-01)

Execution source: `4880236e301312b451b61fff7aab52ca3e5cd94f`.
The separately approved CPU-only preparation used precisely the existing
45,135,985,945-byte pinned Volume V2 weight cache, built the SM89-specific
image, and passed the real final-image CPU gate. End-to-end local CLI wall
(including image build, control plane and stop verification) **443.873 s**.
The CPU App stopped at 20:07:42 CST with zero owned containers; it was never
assigned a GPU. Its final image was `im-6vVSZirFiPKa2VBTn8bOAq`, and the
subsequent GPU runner explicitly verified that exact hydrated image before
spawning once. It reused the validated CPU receipt instead of running a
second CPU preflight. No native extension was rebuilt on the GPU.

| First SM89 CPU image layer (actual image build times) | Seconds |
|---|---:|
| FlexGEMM wheel | 69.43 |
| Four native Kandinsky ops in one SM89 wheel | 166.57 |
| Pure-Python package wheel | 4.59 |
| Wheel install and dependency check | 8.38 |
| Official Blender 5.3.1 archive, patch and extraction | 29.99 |
| Official FlashAttention 2.8.3.post1 verified wheel | 13.09 |
| Final package COPY | 3.46 |

These named layers are not the total CPU wall: additional small image
layers, packaging, provisioning and independent release checks are included
in 443.873 s. The already cached source/dependency layers did not need a new
weight download. All five native ELFs contain SM89 kernels; the CPU gate
verified four native imports, two pipeline imports, the two pinned Comfy
schemas at source-contract level, and six nonblank Blender 5.3.1 AOV views.
The real 64² CPU overlap fixture verified RGB/roughness/metallic pixel max
absolute errors `[0,0,0,0,0]`, 1,944 observed texels and two Dijkstra reuses.
The two CPU Blender subprocesses took 2.114 s and 1.209 s. The CPU child's
reported maxRSS was 5,717.70 MiB; unlike the small local fixture, the actual
image imports the full CUDA-enabled Torch package even in a CPU process.

CPU receipts (private local output `outputs/kandinsky3d/7799d7e4f23b4e65b4a9040288269049/`):
`result.json` SHA-256 `d9f93222732a6768871bd805a0f5906e0d9131c27fd7ce8d7ef099e06e8e9aa8`;
`preflight-lifecycle.json` SHA-256 `6ea737c66065c911c596b42a8fe016149956173da5c640e5b89480f1b7709c88`.
The generated wheel manifest and raw image-build logs are retained there.
The final image compiled the pinned native ops against Torch 2.7.1+cu128,
CPython 3.12/ABI1/SM89, and the official FA2 wheel matched its pinned SHA.
CPU readiness is not itself a GPU numerical acceptance.

**True GPU request:** run `7140335994fd4d8fb73e6fb72524df6c`,
one actual NVIDIA L40S (SM89; CUDA-reported memory 47,719,186,432 bytes =
44.442 GiB), CUDA 12.8/Torch 2.7.1+cu128, global scheduling (actual region not
measured), same 1024² RGBA robot PNG SHA as the earlier PRO6000, seed 42.
FP16 geo + BF16 tex; same upstream steps, 150k-face target, xatlas and UV
validation, two 2048² PBR textures. The L40S run used `--reproducible`
(global texture seed 42), FA2 instead of SM120 Kandinsky attention, and
`--optimization cpu-overlap`. Four actual CUDA microfixtures and two
runtime Comfy node contracts passed; actual FlashAttention varlen and
QKV-packed FP16/BF16 CUDA probes passed against FP32, maximum absolute
differences 0.00020638 and 0.00165072 respectively. Six CUDA fixture and
six production conditioning views passed. The GPU App was independently
verified stopped with no owned containers; no retries or extra GPU attempt.

| Stage (seconds, CUDA-synchronized) | PRO6000 previous baseline | L40S + CPU overlap |
|---|---:|---:|
| Four native CUDA fixtures | 15.3987 | 0.6525 |
| FA2 probe | — | 0.0400 |
| Comfy runtime schemas | 0.5091 | 0.6446 |
| Blender CUDA fixture | 1.8152 | 1.8340 |
| Geometry load | 15.6892 | 16.6981 |
| Geometry generation | 143.8661 | 253.3595 |
| Geometry GLB export | 0.0379 | 0.0423 |
| Texture load | 21.0285 | 20.7649 |
| UV on the main execution path | 25.0402 | 10.9607 |
| Six-view render | 2.1018 | 2.3628 |
| Texture diffusion | 20.1266 | 36.6097 |
| DEF bake on main execution path | 21.8468 | 7.0521 |
| Textured GLB export | 0.3436 | 0.4103 |
| **Compute wall** | **269.8689** | **353.4650** |
| **Sampled peak GPU memory** | **29.7607 GiB** | **30.0234 GiB** |

This is a cross-hardware, different-geometry and different global RNG/
attention implementation comparison, **not** a causal same-hardware A/B.
L40S geo generation (including hybrid DiT 198.09 s per raw log) is now
the main bottleneck. The L40S named stages sum to 351.4315 s; the compute
wall includes remaining uninstrumented intervals but not provisioning
before the timer or local artifact transfer. Stage numbers for the
optimized UV and bake include only the time on the parent critical path,
not the CPU preparation happening concurrently.

The actual L40S CPU worker used 28.0597 s xatlas, 0.9112 s UV validation,
0.2785 s surface equivalence (29.2818 s full UV stage), while the main
GPU path loaded texture for 20.7649 s and spent 10.9607 s in UV after
load (10.8641 s artifact wait/read). The difference, 18.3211 s of the
measured UV computation not visible in the parent UV stage, demonstrates
real overlap, not an isolated speedup estimate. CPU DEF prepared exact UV
raster (6.3579 s), F2 topology context (13.2772 s), and graph packing
(0.1331 s) concurrently with the render/diffusion. The 210,103,164-byte DEF
artifact cost 0.2277 s of parent wait/read at bake time. Upstream Dijkstra
ran once (0.2166 s) and was reused twice; the parent bake took 7.0521 s.
The actual 150,000 triangles and geometric surface area were preserved
(area ratio 1.0, 75,002 source → 82,021 seam vertices, exact normalized
geometry). UV validation reported 149,917 nondegenerate and **83
degenerate UV triangles** (0.0553%); rasterized UV eligibility coverage
**70.1213%** (2,941,100 texels). The stricter texel-center DEF raster
occupancy was 69.2584% (2,904,907 texels). These are UV area/coverage
measures, not claims of zero UV overlap or watertight geometry. No quality
gate or sampling setting was weakened.

**Memory:** GPU 500 ms peak 30,744 MiB (30.0234 GiB), PyTorch
allocated/reserved peaks 31,145,320,960/31,671,189,504 bytes
(29.0063/29.4961 GiB). Host request 16,384 MiB, burst ceiling 65,536 MiB,
four CPU cores. The process lifetime maxRSS reached 30,609,866,752 bytes
(28.5077 GiB) during texture loading; the subprocess receipt reported
26,163.24 MiB maxRSS (25.5500 GiB), and `RUSAGE_CHILDREN` is a separate
historical high-water mark. These process counters can include shared
pages and inherited lifetime peaks after process creation, are **not
additive**, and do not prove simultaneous aggregate memory. All cgroup
current/peak fields were null on this worker. We therefore cannot claim
actual total peak RAM or calculate memory billing from these values;
a 16 GiB hard cap would not be justified.

| L40S GLB (read back and SHA checked) | Faces | Bytes | SHA-256 |
|---|---:|---:|---|
| geometry.glb | 150,000 | 2,700,824 | `c717956701f33aadb195548ea440ea015a79111bcefd0f47568d11dc6296a9d9` |
| textured.glb | 150,000 | 5,309,724 | `9be22f9ea8c9ece7af2bc12bfe51c4b8830028075e0d8f3677cf6079c46af2db` |

Both GLBs have finite indexed triangles and no repeated-index triangle
degenerates in the independent check. The textured GLB contains finite
UVs, referenced base-color RGB and packed roughness/metallic textures,
both embedded PNGs independently decoded at 2048². No external GLB
payload; geometry-only GLB has no texture material. This proves the
pipeline delivered valid PBR assets; it does not establish the absence of
zero-area geometry, watertightness, collision readiness, or universally
better appearance.

**Visual and geometry comparison, not a controlled quality A/B:** Independent
four-view CPU triangle-z-buffer previews at front, 35°, 90° and 180°
(with per-model orthographic auto-fit, approximate material/normal lighting)
show the same recognizable robot silhouette. Both samples have visibly
unnatural feet stretching forward in the side/oblique views. PRO6000's
golden arm/chest/foot panels are closer to the input colors; the L40S
sample's corresponding panels and torso are markedly darker and more gray.
The unlit base-color-only preview preserves that difference, so it is not
just the preview lighting. The preview files remain private
(`preview-kandi-pro-l40s.png` SHA-256
`0a5e088916f7685428b869f9cdd325e40113b4341a4c35eb56b696abf3493757`;
unlit `preview-kandi-pro-l40s-unlit.png` SHA-256
`512776bd7c6058dc2c11be4aa7caadfbfc539ad72b11e49af9c591f4dd85567a`).
The prior PRO6000 VAE posterior global RNG was not fixed; this L40S run
fixed it to 42. Geometry is generated before CPU UV overlap, and the
geometry/attention implementation and hardware also differ. These
observations cannot attribute a fidelity difference to CPU overlap.

Independent area-weighted 100,000-sample surface nearest-neighbor checks
on each generated mesh, using a CPU KD-tree, native coordinates without
alignment, and normalizing by the old PRO6000 AABB diagonal 2.31067:
PRO→L40S mean 1.275%, P95 3.208%; L40S→PRO mean 1.459%, P95 3.397%,
with 41.09% / 36.54% of samples respectively within 1%. The independent
sample-to-sample P95 on the same PRO mesh was 0.3065%. This supports that
the generated geometries are not identical, but is **not** reference
accuracy (the input has no true 3D geometry), and includes any coordinate
scale/translation difference. The exact five-channel CPU fixture only
proves algorithm preservation on fixed synthetic inputs; real end-to-end
outputs demonstrably differ. Keep the current production default and
use a fixed-mesh, globally seeded same-device texture-only baseline/
overlap A/B before any claim of end-to-end quality equivalence.

At the list rates linked above, comparing measured GPU **compute-wall
only**, PRO6000 269.8689 s × $0.000942/s ≈ **$0.2542**, versus L40S
353.4650 s × $0.000553/s ≈ **$0.1955** (23.1% lower despite 31.0% longer
compute wall). This excludes CPU/RAM, initialization before the measured
boundary, one-time native image build, storage, and transfer. It is not
a total metered billing receipt, not a throughput claim, and cannot
attribute the difference solely to CPU overlap.

Final private GPU `result.json` SHA-256
`85263808954f3a9f77724cc516f24caa116691d2cbfc6ec71861abbb4df51e5b`;
`infer-lifecycle.json` and `image-identity.json` record verified release
and the matching CPU/GPU image ID. The full generated assets remain in the
user's private local/cloud cache, not this repository. Both device paths
remain explicit candidates; retain the validated PRO6000 baseline default,
and do not automatically start GPU or change the production catalog.

Optional offline follow-up: [exact DEF capture/replay contract](../docs/kandinsky-def-replay.md). Historical real run buffers were not persisted; the utility is not wired into the normal GPU runner. The same-buffer synthetic 2K replay is not a claim of historical real-model quality equivalence.

### Fixed-mesh texture diagnostic (independent candidate)

See [the fixed-color diagnostic and real acceptance](../docs/kandinsky-fixed-color-diagnostic.md) for the opt-in `fixed_color_cli` with one separately approved CPU preparation and one authorized texture-only L40S evaluation. On a fixed mesh, cached DEF and upstream DEF returned identical full PBR and observed arrays (8.23 s vs 29.02 s; the 94.52 s CPU preparation is separate). The dark-color defect was already present in actual raw predicted views. This historical receipt is bound to the exact tested commit/image; no normal inference default or quality setting has changed.
