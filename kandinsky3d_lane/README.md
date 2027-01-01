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
