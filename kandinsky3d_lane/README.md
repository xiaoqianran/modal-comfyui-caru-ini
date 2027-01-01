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

The previously accepted SM120/PRO6000 `baseline` remains the default. The new
SM89 and `cpu-overlap` paths are **local CPU/static candidates**, not cloud/GPU
acceptances. No deployment or GPU is started by `plan`.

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
one L40S Cycles device (never CPU fallback); actual CUDA rendering still has
to pass the six-view GPU gate. A prior PRO6000 peak of 29.76 GiB makes the
48 GB L40S plausible, not guaranteed: geometry attention kernels and
workspaces differ. We reject the wrong GPU/name/compute capability or an
unexpectedly small device.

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
  channels exact). Actual Modal SM89 compilation, CUDA kernels and complete
  L40S inference, and end-to-end overlap speed/host-memory remain unverified.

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
startup may differ. The unverified optimized cloud stage total and L40S
memory use must be measured before changing the default.
