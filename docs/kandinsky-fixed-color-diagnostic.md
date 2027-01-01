# Kandinsky3D fixed-mesh color diagnostic

This opt-in diagnostic separates texture diffusion from material projection. It is not a new default inference entrypoint or a cross-GPU image quality benchmark. The existing PRO6000 path and its quality defaults are unchanged.

## Identity and resources

- Image: original 1024脳1024 robot RGBA, SHA256 `1e284ff23629428940c5095cac4dbe8ffa161f748e3c71ecddf6984e01728535`.
- Mesh: original PRO6000 150,000-face geometry-only GLB, SHA256 `5cb3159434146001a7ddb7f7abd123935cec678478157897c9968913242054ef`.
- Pinned native Kandinsky texture weights and existing SM89 image. Texture transformer BF16, seed 42 (global RNG and explicit generator). Original 1536脳1024 six-view canvas, 20 steps, guidance 2.5 / material guidance 1.5, aligned input, PBR start, 512 render resolution and 2048 atlas. No geometry model invocation or color adjustment.
- One CPU prepare request: four cores, 8 GiB request, 32 GiB maximum, 240 s execution plus 150 s startup. One L40S diagnostic request: four cores, 16 GiB request, 64 GiB maximum, 300 s execution plus 150 s startup. Global placement, zero retries, minimum zero and maximum one container. The runner binds exact clean commit and actual CPU image identity, verifies CPU App shutdown before one GPU request, and verifies GPU shutdown before streaming captures back. CPU and GPU preparation reuse the same precompiled engine image and private Volume V2. No weight download in either command.

## Flow

1. CPU: validate exact immutable input bytes, build/read known precompiled image, verify the actual SM89 ELF/ABI and Blender AOV/DEF fixture, run the pinned xatlas normalization and raster/context preparation on the fixed mesh. Publish one SHA256-bound atlas / DEF context artifact to the private volume; read the CPU receipt back before GPU. No CUDA is allocated to this CPU stage.
2. GPU: load that exact atlas and its CPU context (verify geometry, UV, normalizations, artifact hashes); use the validated native renderer and one BF16 material diffusion. Capture exactly what the pipeline receives and predicts, including aligned RGBA, actual six-view position and normal maps, actual six VAE posterior samples, global CUDA/CPU and explicit generator states, initial noise, post-material-override initial denoiser latents, scheduler timesteps and sigmas. Encoder/noise/step call counts are checked. No artificial noise or gamma substitution.
3. Project/bake identical captured views twice on the same L40S, once with cached CPU context/Dijkstra reuse and once with native upstream DEF. Compare raw uint8 RGB/roughness/metallic, the observed mask, the pre-F2 maps/mask and rejection/calibration metadata. The cached texture model is released before the second bake. Output arrays and hashes鈥攏ot compressed GLB byte equality鈥攁re the material parity test. Decode GLB embedded PNGs and verify baseColor RGB and metallicRoughness G/B exactly match baked arrays (glTF sRGB baseColor / linear MR, factors 1). A mismatch is reported as diagnostic evidence, not hidden or brightened.
4. Persist SHA256/byte manifests for private artifacts; deduplicate the baseline payload only when its arrays and observed mask match exactly. Transfer after App release. Local replay of these same buffers does not require a second diffusion or cloud call.

`capture/input.npz` (and JSON) contains raw six five-channel predicted views, actual render AOVs, exact prepared mesh/UV and view weights/calibration inputs. `diffusion.safetensors` / JSON contain aligned RGBA, normal maps (position maps already present in input), posterior samples, noise, initial latents, scheduler metadata and observed RNG states. `prefill.npz` / JSON capture post-ownership quantized PBR values before F2 fill. `output.npz` / JSON contain the final raw cached bake and observed mask. Baseline `baseline.npz` and `baseline-prefill.npz` (plus JSON) are present only when not exact duplicates; the receipt identifies the comparison and deduplicated payload. The four independently SHA-checked CPU preparation files are downloaded alongside the capture. Do not publish these fixtures or results without separate permission.

## Invocation

The offline plan cannot contact Modal:

```powershell
python -m kandinsky3d_lane.fixed_color_cli plan
```

The following two separate actions require explicit approval. Supply the exact fixed image and mesh paths. The GPU action accepts a completed CPU result directory, not an arbitrary App or partial receipt.

```powershell
python -m kandinsky3d_lane.fixed_color_cli prepare --profile yuqueaaa --approve-cpu --mesh $mesh --image $image
python -m kandinsky3d_lane.fixed_color_cli run --profile yuqueaaa --approve-once --mesh $mesh --image $image --prep-dir $cpuReceiptDirectory
```

A GPU attempt consumes its one-shot lock; failure is not retried automatically. Runtime failures stop the App and verify its owned containers are gone. The estimate at L40S $0.000553/s is about $0.249 GPU-only over the 450 s execution/startup allowance, or about $0.336 with the maximum nominal host CPU/RAM allowance. CPU prep nominal maximum is about $0.048 at four cores and 32 GiB; image-build/storage/transfer rates and billing lag are separate. These are estimates, not a strict invoice cap.

## Local acceptance and interpretation

The isolated WSL CPU tests cover immutable inputs/receipt/image identity, bounded streaming readback, VAE/noise capture (including the in-place PBR latent override), F2 prefill and GLB image/channel verification, as well as earlier native/DEF contracts. The 2K synthetic 1,292-face fixture replay produced exact raw five channels, prefill channels, 2,705,320 observed texels, matching projection statistics and lossless GLB packing. Synthetic CPU parity is not evidence of real GPU parity or visual accuracy.

The historical PRO/L40S geometry outputs have different surface shapes, model RNG history and CUDA attention kernels, and their true prediction buffers were not stored. The fixed-input experiment does not fabricate those missing views. If same-input bakes match, it rules out a material-processing difference for **this** fixed buffer only. The actual aligned image and original pre-bake views can reveal darkening already present before baking. For the original GLB +Z front, inspect the corresponding Blender -Y view (view 3), not whichever view minimizes error. Compare agreed foreground regions and observed texels, not background or unobserved fill. To isolate differences in prediction between architectures would require separately approved PRO6000 diffusion replay with the same fixed prepared mesh, conditioning, posterior samples and initial latents. No second GPU run is part of this diagnostic.

Local fixed-geometry preparation also used the actual old 150k-face PRO GLB: 94.59 s (xatlas 55.64 s, raster 10.28 s, F2 context 18.94 s); exact triangle geometry and area ratio 1.0, 282 degenerate UV faces, upstream UV validation passed, raster coverage 66.30%. Prepared mesh/UV SHA256 `bd71b71f8d3449165ecfcf4aaece3e8712fcfd81e524b4aaca1bdd734022b6fc`. CPU preparation files totaled 220,236,763 bytes; all verified by reopening and checking normalization. This WSL timing is not a cloud measurement.

## Cancelled first CPU preparation and image reuse

The first CPU attempt (App `ap-72hI76RRcte3PwAe6zhXa4`, 21:54:53–21:56:07 China time) entered an unplanned FlexGEMM rebuild before the preparation function was invoked. It was stopped; the exact owned builder container was stopped and a separate CLI check returned no containers. No GPU was allocated. The Git blob for `arch_adapter.py` was unchanged, but a Windows checkout converted LF to CRLF: old validated worktree SHA256 `c65f167a34dafe3bf2b927be14a1472aa385892455f3b8cdcca1ba8b39decf71`, new CRLF SHA256 `fa0ea3d6658b23087155b53fa9501161ca8aabe3b00ac33aa0826951d4ba5dd9`. Thus the copied build input changed and invalidated its dependent native layer. Git attributes now force LF for the lane.

The diagnostic is explicitly bound to the already verified yuqueaaa/main SM89 image `im-6vVSZirFiPKa2VBTn8bOAq`. The installed Modal 1.7.1 SDK supports `Image.from_id(...).add_local_dir(..., copy=True)`; a read-only lookup returned that exact base ID. Only a source overlay is constructed, excluding local bytecode. There is no native build fallback and no weight re-download. CPU and GPU must hydrate the same child image; additionally the actual package source SHA256 map must match the clean local commit at both gates. A renewed CPU attempt requires renewed approval; do not resume the failed preparation.
