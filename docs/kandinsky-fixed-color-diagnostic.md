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

## 2027-01-01 real fixed-input acceptance (China time)

All measurements use the exact tested commit `e71b84003a380fa994dd3eaf0574d4cad3156463`, one fixed input image and one fixed pre-existing 150,000-triangle geometry GLB, not a new geometry generation. After the cancelled first attempt, repaired CPU App `ap-0EDyfzxbzNoOf9A83NfjFI` (call `fc-01MB8S1Q05KE0WKNVDY8NRT2N7`, prep `01ffd0f48fcd487e82b3aa55755b53b3`) built only `FROM base` and source `COPY`: **3.47 s**. The actual child image was `im-ds8nah5AwX3nrxK8UoXoSL`, later exactly matched on GPU. No recompilation or model download.

The CPU passed four compiled-extension imports, five SM89 ELF checks, all four existing wheel hashes, six actual Blender AOV views and a separate native/saved CPU DEF equivalence fixture (all five channel differences zero, 1,944 observations, Dijkstra reuse twice). CPU fixed mesh preparation took **94.51541 s**, including native xatlas 51.63388 s, raster 12.97687 s and F2 context 21.97655 s. The 150k mesh triangle geometry and surface area were exactly preserved (area ratio 1.0). Native xatlas validated its UV, with 282 degenerate UV faces and 66.30% raster-context coverage; this is not a claim of perfect UV. Both full NPZ hashes matched independent local CPU preparation byte for byte:

- Prepared mesh/UV SHA256 `bd71b71f8d3449165ecfcf4aaece3e8712fcfd81e524b4aaca1bdd734022b6fc`
- UV NPZ SHA256 `bcd2c2caa73b1eb87f798af4ae2e9fa6d7dfb2b4ae69f38f542958c133e6105e`
- DEF context NPZ SHA256 `b4f0b7e1345674c2c5dcadca167625cf8d7c321bae6b49c6851a0955d981c7a5`
- CPU preparation receipt SHA256 `b6a6fe9787d038cc6e0b0b2ae4612ffff315436cce4e49abfd0a71f0f9a2c115`

The CPU runner completed in 184.554 s including orchestration and release verification; App stopped 22:06:43 with zero owned containers. CPU prep is not included in the GPU-stage result.

The one authorized GPU App `ap-UZ2JcTJXIlopLMCnxxxQh9` (call `fc-01MB8S9AMXNP10E0FKBEZ3F4KJ`, run `4e887789ef894f459643696468322817`) received one actual NVIDIA L40S SM89. It executed one material diffusion (BF16, seed 42 and actual VAE posterior/initial latents recorded, 20 steps, original 1536×1024 canvas, six 512×512 views, 2048×2048 atlas). App stopped 22:10:27, independent owned-container list empty, runner exit 0 and all private artifact hashes verified. The capture remains private; no externally published model or texture assets.

| Stage | Seconds |
|---|---:|
| Read verified CPU-prepared UV/DEF | 1.81868 |
| Small CUDA renderer fixture | 1.83360 |
| Texture model load | 14.86459 |
| Real six-view conditioning render | 2.24890 |
| Single actual BF16 material diffusion | 37.27953 |
| Capture input | 0.19287 |
| Cached DEF bake | **8.22797** |
| Capture cached output | 0.07179 |
| Textured GLB export and PNG verification | 0.53310 |
| Native upstream DEF on exact same views and atlas | **29.02092** |
| Capture/deduplicate baseline result | 0.00001 |
| GPU compute wall including both bakes | **98.03433** |

The cached-bake stage was 3.53× faster (71.65% less wall time) on this one fixed actual buffer, with CPU preprocess already available. This is a controlled same-input bake comparison, **not** an end-to-end 3.53× acceleration claim: it excludes the separate 94.52 s CPU preparation and actual diagnostic includes both bakes, capture and loading. No inference quality setting was reduced. The candidate cannot eliminate native CPU preprocessing for a new mesh; benefits depend on reuse or overlapping/scheduling that work.

Raw final 2048²×5 PBR maps: maximum absolute delta [0,0,0,0,0], zero differing values; 2,424,978 observed texels, zero observed-mask differences. Prefill maps (before F2) and projection rejection/calibration metadata also matched exactly. BaseColor RGB PNG and MR G/B packing equal the raw bake (sRGB baseColor, linear MR, factors 1). Baseline duplicate arrays were deduplicated only after checking exact equality.

- Raw PBR array SHA256 `fdb793bbc029d389d1079df5f45a09d0fb7bec25b0c2bb8baf7ce8ef80745fbd`
- Prefill PBR array SHA256 `8c0f456d932a3613cc635d5801605623541b365001893e3ac1f7ada0a5ae122c`
- Observed mask SHA256 `0757bf8619d17ba51c0ab63974c730a9a4d276ab7d8052a429b183ab572065f9`
- Actual input capture NPZ SHA256 `caa19eb6087c1f654fd4c60979f5a25a6a998b21555a0088d142dce1af631f1a`
- Exact diffusion state capture SHA256 `03105171686b731ac158ca3f8af713561696fd74a6fdbfde5001a476c76f8c13`
- Dual-2K textured GLB, 150,000 triangles, 5,495,452 bytes, SHA256 `e89ed5b58e4d4a23e1b82e5ee4e9ba8e8e4cf80e8735923ddcdd7d70390f7423`
- Local GPU result JSON SHA256 `65867b78fdb7b10873e9baf00b18b0cb8b52dae624cd07b3ea5ecd419129dc41`

Observed peak NVML 25,433 MiB (500 ms polling, GPU memory—not a hard peak), PyTorch peak allocated 24,583,702,016 B and reserved 26,113,736,704 B. The v1 cgroup's sampled current maximum was 27,136,200,704 B (25.27 GiB), while the main process's kernel HWM was 26,341,695,488 B (24.53 GiB). The cgroup kernel peak was unavailable; do not call the sampled peak or one process's HWM the exact whole-container peak. Requested host RAM 16 GiB, maximum 64 GiB; real use exceeded the request.

Durable checkout guidance: committed Git attributes force LF for the complete textual lane. New checkouts honor this. An existing mixed-EOL checkout may retain unchanged files' old CRLF after a merge; inspect `git ls-files --eol kandinsky3d_lane` and use a fresh clean worktree (or normalize only known-clean tracked lane files) before building. Never blindly normalize a user's dirty workspace. Rebuilds should be keyed by actual copied bytes, not just Git-blob sameness, and installed native artifacts should reuse exact verified image identity where the authorized workspace provides it. The source-only overlay uses an account-scoped tested image, not a portable promise that any account can access that image. No production default or existing normal image recipe was changed.

### Independent diagnosis of the dark material color

Using the actual aligned RGBA conditioning (not an independently chosen image) and the camera corresponding to original glTF +Z, i.e. Blender -Y/front view 3, Terra selected an inner common-foreground mask: 104,559 pixels, 93.94% of reference alpha foreground. No color remapping was applied. The median normalized sRGB luma and linear-light luminance were:

| Reference region | Pixels | sRGB luma, aligned reference → raw prediction | Linear luminance, reference → raw |
|---|---:|---:|---:|
| Inner common front foreground | 104,559 | 0.44423 → 0.11968 | 0.17981 → 0.01546 |
| Gold reference color | 27,431 | 0.71150 → 0.09749 | 0.48219 → 0.01147 |
| Blue reference color | 73,366 | 0.44423 → 0.13236 | 0.17981 → 0.01893 |

Gold median RGB changed from [0.88627, 0.69020, 0.40784] to [0.00586, 0.11328, 0.20898] **in the model's raw predicted front view, before projection**. This is clear evidence of dark blue color already arising in the texture generation stage for this fixed input.

Independent CPU projection of that exact front view onto the same UV found 602,937 confident observed texels (confidence threshold 0.25). Median sRGB luma was 0.11947 projected raw → 0.11678 after ownership/merge → 0.11678 after F2. The projected-to-merge per-channel mean absolute RGB differences were [0.00359, 0.00319, 0.00301]; median signed luma delta -0.00234. The complete 2,424,978 observed texels were exactly unchanged by F2 (all five channel differences zero). Both GPU baked variants' whole output arrays match, and the decoded GLB texture channels exactly equal the baked raw arrays.

Therefore neither cached-CPU optimization nor its repeated DEF bake, F2 observed-pixel fill, nor GLB encoding explains this case's major darkening: it is already present at raw material prediction. This does **not** establish that L40S is intrinsically inaccurate, that PRO6000 necessarily avoids the problem, or that the VAE/diffusion itself is the precise underlying cause. The historical full PRO/L40S generations differed in mesh, RNG and attention implementation and archived no true prediction buffers; this experiment fixes the mesh and generates one actual prediction, not a cross-device inference A/B. The source is stylized RGBA, not measured material reflectance; source/mesh alignment is approximate, UV samples are not equal surface area, and unobserved regions/other views have no independent reference. A controlled second-architecture diffusion with the same capture buffers and initial latents would require separate authorization. No gamma, brightening or material-factor workaround was introduced.

The private same-camera triangle-z-buffer preview of the fixed mesh/texture was checked against captured Blender depth visibility (mask IoU 0.99997344). It shows aligned input versus raw prediction versus final unlit base-color output, which remains dark blue. Private three-column preview SHA256 `9ce4197b79b671a236336503cd0e892430048af936d251b51bc031df0d281c4c`; six raw-albedo views preview SHA256 `b4d966fd823edc379753076411122965853d596ee7b2ac54397d171046363d31`; metrics JSON SHA256 `2bc7f49c28e27e2b335c8220d72780b5a2bea5dd127ea6f58f2eb2efdff0200d`. These are diagnostic previews, not a reference 3D photometric benchmark. All private capture files, prepared buffers and GLB were streamed back and independently SHA256-checked; GPU runner total including post-release readback was 205.91 s.

### Offline replay of the actual GPU prediction

Terra also reopened the **actual** captured GPU buffers, not synthetic substitutes, and independently replayed both upstream and cached DEF on PC2 WSL CPU. All five surface arrays and all ten normalized context/graph/raster invariants matched exactly. Same-device CPU baseline DEF 36.18927 s versus cached/preloaded DEF 15.51457 s (stage read 1.47995 s, separate preparation excluded). The two CPU bakes had zero differences in all five final channels and the observed mask. Comparing the already-captured GPU result against the independent CPU baseline also found zero differing values and mask differences (2,424,978 observed texels), on this one actual input; this is not a general guarantee of CPU/GPU numerical equivalence. The CPU replay's v2 process cgroup kernel peak was 3,421,847,552 B (3.19 GiB), and process HWM 2,816,765,952 B (2.62 GiB), distinct from the GPU container's memory metrics. No additional cloud call or GPU request was used for that replay.

The independently generated actual-capture CPU replay JSON SHA256 is e3a34165f40add391505a05229f9d6dc95ccbcebb927c7d172357de27cbf85a6. Its raw byte hash and the fixed-color dtype/shape-bound array hash use different serialization conventions; numerical equality is established by the actual elementwise comparison, not by comparing those hash conventions.
