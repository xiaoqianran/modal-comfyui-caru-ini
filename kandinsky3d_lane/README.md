# Kandinsky3D: geometry → texture

**Implemented, not yet GPU-accepted.** This isolated lane does not change a deployed ComfyUI App. `geo` directly calls the authors' [LoadKandinsky3D and GenerateKandinsky3DMesh node implementations](https://github.com/ai-forever/Kandinsky3D/tree/9e93523d15308afc4dfe6a247b8640a82958b531/comfyui). `tex` calls their [native BF16 texture pipeline](https://github.com/ai-forever/Kandinsky3D/blob/9e93523d15308afc4dfe6a247b8640a82958b531/generate_texture.py), **not an official texture node**. `both` passes the in-memory mesh between them and checkpoints geometry before texturing. No ComfyUI Server or Sandbox is required. `geometry-api.json` is an optional ComfyUI API-format geometry graph. Headless acceptance does not certify a live ComfyUI frontend.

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
python -m kandinsky3d_lane run --mode both --profile yuqueaaa --image D:\tmp\model3d-acceptance-0101\robot-reference.png
```

**Stop at first failure.** Each phase is an attached ephemeral App. `prepare` only: gated HEAD first, then allowlisted snapshots, validate LFS SHA-256 and config Git blob ID before commit to a private Volume V2. `build-check` only: build/cache the executable image on CPU, validate four native imports, both pipelines, five native ELF/SM120 cubins, local wheel checksums, weight receipts and the official node source contracts. Comfy Kitchen/Triton 3.3.1 cannot initialize its CUDA autotuner on a CPU-only container; no fake CUDA driver is used. The actual two Comfy node schemas and four small CUDA kernel fixtures run first inside the single approved GPU call, before loading model weights. `run` repeats the cheap CPU readiness gate first. One physical SM120 RTX PRO 6000, no compute-region pin, no automatic retries, min/buffer 0, max 1, single-use; startup 150s, execution 900s. Memory `(16384,65536)` refers to requested/maximum **MiB of system RAM on the GPU worker**. App and call IDs are written to the local receipt; on errors cancel/terminate the call, stop this exact App, then check `app info` is stopped AND its container list is empty. Never stop other workloads. If interrupted during provisioning and the CLI cannot confirm release, check these two API results independently before any retry. No detached jobs.

**Budget estimate, not billing receipt:** at $3.39/GPU-hour, 900s of compute ≈$0.85; with 150s of startup ≈$0.99, plus CPU/RAM (4 cores, 16–64 GiB), build, transfer, storage. Illustrative GPU-phase envelope ≈$1.20, **not a hard dollar cap**. First CPU image build and weight staging billed separately; isolated native build layers are bounded at FlexGEMM 10 min, Kandinsky ops 25 min, package 90 s, installation 150 s (other dependency/Blender layers separately bounded), preparation function 30 min. Verify current prices/quota. Existing matching image layers and intact model cache are reused.

## Expected output and limitations

* Geo-only: checkpoint defaults (coarse + detail, 2048 grid, no quality reduction for timing). Both: explicitly request 150,000 target faces before cleanup to bound UV work; do not report this as the unrestricted geometry benchmark. Tex-only: pass `--mesh path/to/mesh.glb` in addition to the RGBA PNG. Refuse external references, >150k faces, invalid coordinates/indices or empty geometry.
* Image build: upstream Python 3.12 / torch 2.7.1+cu128 / torchvision 0.22.1+cu128, SM120. Third-party deps use pinned binary wheels. No compatible published official Linux custom ops wheel was found at the inspected release; CPU image build creates a FlexGEMM wheel and the four Kandinsky ops in one separate native wheel, plus the pure-Python package. Dependencies and each source build have separate image layers. The CPU compiler/linker is explicitly GCC/G++, avoiding the missing clang++ inherited from the Modal Python distribution. No fallback to rebuilding C++/CUDA extensions on a paid GPU. Triton-generated kernels may compile on first use; namespaced Triton and FlexGEMM tuning caches are on the volume. This is not a promise of zero JIT.
* Blender 4.1.1 Linux x64 (297,954,552 bytes, verified against the Blender release SHA-256) renders six views on the texture path. Patch the pinned upstream six-view helper for the Blender 4.1.1 render-settings RNA property and support both XYZ and RGB vector EXR channel layouts. A tiny six-view GPU probe fails fast before loading the models if the old Blender and current driver do not work together. Actual rendering/device compatibility is unverified.
* GPU receives no HF token and runs the pipelines from pinned local files. Geometry disables default pageable CPU stage offload and keeps its modules on the 96 GiB GPU during the geometry stage; the separate texture pipeline is loaded after geometry weights are released. Use default texture diffusion steps, BF16 and checkpoint resolution (default UV 2048, **not 4K**). Record load, geo, UV, render, diffusion, bake, export separately; sampled device peak includes Blender and allocator peak is separately labeled. GPU result paths (in `kandinsky3d-store-v2`): `/kandinsky3d/outputs/<run_id>/`. Driver saves and independently revalidates delivered GLBs and their embedded material textures in `outputs/kandinsky3d/<run_id>/`. A successful mesh/export does not establish render fidelity, collision suitability or watertightness.
* No supported cloud result until a same-input smoke run has two GLBs, embedded decodable base-color + packed metallic/roughness textures and matching digests, measured VRAM/time, plus a stopped App and zero owned containers. Geometry-only is not geo+tex acceptance.
