# Kandinsky3D texture prediction audit (2027-01-01)

Scope: fixed original PRO geometry, 150k faces; same 1024² synthetic robot RGBA;
previous L40S fixed-grid private real capture. No GPU, Modal allocation, weights
download, or change to production defaults during this audit. This is diagnosis,
not proof that an edited sampler improves appearance.

## Evidence

- Official [texture model card](https://huggingface.co/ai-forever/Kandinsky3D-tex)
  and [upstream code](https://github.com/ai-forever/Kandinsky3D/tree/9e93523d15308afc4dfe6a247b8640a82958b531):
  CogView4-derived 6B image+geometry-conditioned multi-view albedo/material
  diffusion, CogView4 VAE, six orthographic views. Model index at texture
  revision `2dfe28d9346aa33184d0e73b3971548b7834427e` fixes 1536x1024,
  20 steps, CFG 2.5 and material CFG 1.5, align=true/pbr_start=true. Exact
  checkpoint configs say VAE 16 latent channels, scaling_factor=1.0 and
  shift_factor=0.0; DiT 64 input/32 output channels, patch size 2.
- Source RGB is zeroed outside binary alpha >128/255, then encoded [-1,1];
  separate alpha conditioning is [0,1]. Normal AOVs are Blender true world
  normals mapped to positive RGB, normalized in stored FP16, then converted
  into the signed input; position AOVs are raw normalized world positions.
  This unusual positive-RGB normalization before remap is pinned upstream,
  not physical unit-normal encoding. Actual normals matched independent local
  position derivatives' normalized positive RGB with per-view median vector
  error 0.00011–0.00789. Remapped physical directions differ (median cosine
  0.863–0.925), so test alternative encoding only as an experiment until training
  convention is confirmed. Dark output is not evidence to silently change units.
- Actual six GPU VAE input fingerprints, including unused canvas, reference
  RGB, mask, position, normal and material-start canvas, reproduced byte-for-byte
  on CPU (6/6). Normal nonzero mask matched depth>0 on all six images exactly.
- The recorded initial 32-channel latent is exact first 16 BF16 noise channels
  and last 16 VAE material-start channels. The latter is neutral metallic and
  roughness=1 before inference; output channel mapping is correct. Schedule:
  raw integer steps 1000→1 exact; linear shift with sequence 6144 and mu=3.9242346
  reproduced 21 sigmas within 5.96e-8. VAE scaling and sampler defaults are not
  accidentally different in the audited path.
- Independent CPU reprojection rendered the **real same prepared 150k mesh** in
  Blender 4.1.1 versus 5.3.1. Six mask IoU=1.0; camera/normal/cosine exact;
  position max difference 1.91e-6, depth max 4.61e-4. Existing 5.3.1 L40S CUDA
  capture vs 5.3.1 CPU had mask IoU=1.0, camera exact; all six position,
  cosine, depth P99 absolute error zero, normals P99 max 1.19e-7. Sparse
  extreme errors normal .0190 and cosine .0288 only, not proof of global
  material darkening. CPU rendering itself ~2.9s/version; local machine, not
  cloud timing. Full private numerical report remains on PC2. Upstream
  supported version 4.1.1 and our compatibility shim are not a likely cause.
- Original raw aligned high-confidence front (104,559 pixels): RGB appearance
  MAE 0.32250. Trying a linear→sRGB transform improves to 0.20406, still does
  not recover gold-to-blue substitution; swapping channels, reverse transfer or
  inversion also cannot repair it. Don't brighten or gamma-adjust production.
- `generate_texture_maps` runs with **separate global VAE RNG and explicit
  DiT generator**. Old PRO run did not lock VAE global RNG; L40S full run and
  fixed capture did use global seed42. Old PRO vs L40S cannot establish a
  hardware effect. The external FA2/FA3 adapters are for the geometry network,
  not this texture DiT: [Diffusers v0.35.1 CogView4 processor](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/models/transformers/transformer_cogview4.py)
  calls PyTorch scaled_dot_product_attention. PyTorch may dispatch different
  SDPA kernels across SM89/120; that remains an untested hardware variable.
- Model output color is already incorrect before DEF/UV/export. Earlier CPU
  and GPU observed bake parity rules out the downstream optimization for the
  exact buffer; the output alone cannot distinguish insufficient conditioning
  strength from latent/posterior/backend/checkpoint behavior. Existing
  capture lacks the final DiT latent, so cannot isolate VAE decoding alone.
- [Official issues](https://github.com/ai-forever/Kandinsky3D/issues) read on
  Jan 1: no matching dark texture report/confirmed fix among the eight open
  issues. No upstream issue was opened or external contact made.

## Next controlled experiment: exact captured latent replay + CFG

`kandinsky3d_lane.texture_ab` reads and validates the existing actual private
capture locally. CLI only validates CPU data:

```
python -m kandinsky3d_lane.texture_ab <capture> --input-sha256 <input.npz SHA> --trace-sha256 <diffusion.safetensors SHA>
```

The helper `replay_guidance_pair(pipe, module, trace)` is opt-in, separate from
normal worker or persistent deployment. A bounded one-shot CLI below wraps it. Once a separately approved worker has loaded
the already pinned BF16 pipeline, it performs exactly two DiT calls, sharing
actual VAE posteriors, initial noise, source/position/normal tensors and schedule;
one CFG=2.5 baseline, one CFG=4.0 (candidate), material CFG held at 1.5. Hook
failures stop; no silent fallback. Both final latent and raw albedo/MR maps are
returned. Coupled predictions can change MR even with identical material CFG.
Only compare candidate if its baseline agrees with the same captured raw
prediction. `guidance_metrics` reports source-visible appearance error and all
six views/5 channels; no claim of physical albedo ground truth or promotion.
If baseline matches and CFG materially improves, next evaluate diverse
references, physical PBR under relighting, and multiview agreement before bake.

No new GPU approval inferred: recommend **one L40S** using prior validated
SM89 precompiled image, existing V2 capture+weights, 4 CPU cores, 16 GiB RAM
request with 64 GiB cap, 240s execution +150s startup, min=0/max=1/retries=0.
Historical diffusion time was 37.28s including six VAE calls, loading 14.86s;
two DiT-only calls should fit but are unmeasured. GPU-only ceiling estimate
390s×$0.000553/s=$0.216, plus CPU/RAM, build/transfer/storage as applicable.
Stop exact App on any failure; no retries. Verify stopped and container list.
The dedicated wrapper uses the existing verified V2 capture+weights, source-only
overlay of the exact verified base image, and rejects old capture/source or active
container mismatch. Baseline is checkpointed first; candidate is blocked if
any visible view/channel MAE exceeds .01 or P99 exceeds .05. Both raw views
and final latents are privately persisted; release and independent App/container
inspection precede streaming readback. Exactly one L40S job, no separate cloud
CPU application. The CLI requires explicit approval and an immutable one-shot
lock adjacent to the approved capture. No retry or new weights.

```
python -m kandinsky3d_lane.texture_ab_cli plan
python -m kandinsky3d_lane.texture_ab_cli run --profile yuqueaaa --env main --capture <approved capture directory> --approve-once
```


Alternative encoding test would need a different normal VAE posterior with
the same underlying epsilon, currently not captured. Deterministic posterior
means in both branches are a different experiment; never label it same latent.
If CFG fails, isolate raw post-denoise latent with BF16 vs FP32 VAE decode on
same GPU; if those match, try same exact conditioning and latent on PRO6000,
with SDPA dispatch fingerprint and fixed attention backend if supported.

## 2027-01-01 approved single-L40S CFG A/B result

One separate user-approved bounded Modal invocation completed; no extra CPU
cloud App, geometry inference, UV bake, weights download or GPU retry. Source
commit `b67cb2a3d56925e10c3927326c38628dabf69624` passed 58 local CPU tests
and exact actual input SHA gate before the single cloud call.

- Profile yuqueaaa/main; app `ap-lGSwKsbK9f7khAmtHWzqjv`, call
  `fc-01MB8WSCMF23XNPR7F76WC6FZ9`, run
  `0efee0a045554d8d9d33bcba2bad7e23`; actual GPU NVIDIA L40S.
  Precompiled base `im-6vVSZirFiPKa2VBTn8bOAq` reused via source-only child
  `im-ArjjhPWpF6SG01VLqrGOlX`.
- App created 23:09:35 UTC+8, owned container started 23:09:46, App stopped
  23:11:30. Both exact App owned containers and account-wide containers
  independently read back empty. No further work allocated. Compute wall
  94.703s; capture verification 1.704s, load 21.217s, baseline DiT 35.366s,
  candidate DiT 35.196s. NVML sampled max 25,413MiB (~24.82GiB), sampled
  aggregate host cgroup usage peak 26,354,864,128 bytes (~24.54GiB),
  torch peak allocated 24,583,702,016 and reserved 26,092,765,184 bytes.
  GPU-only estimate at $0.000553/s for the <=104s observed container-to-App-stop
  interval is ~$0.0575; CPU/RAM/build/storage/transfer and billing lag separate.
- **Baseline exact**: Every float32 value in all six 512² raw predicted PBR
  view arrays (all 5 channels including metallic/roughness) was identical to
  the earlier dark L40S output. Independent PC2 CPU readback also verified
  element-wise parity with the original actual prediction. This removes
  replay noise/seed ambiguity for this experiment, not a cross-GPU inference
  equivalence proof.
- Only controlled setting changed from baseline to candidate: albedo CFG
  2.5→4.0; common actual six VAE posteriors, initial noise, PBR start,
  deterministic timesteps, attention backend/environment, geometry and camera
  maps, material CFG=1.5.

| visible metric (appearance, not physical truth) | original/CFG 2.5 | CFG 4.0 |
|---|---:|---:|
| reference front sRGB RGB MAE (104,559 pixels) | 0.3225010 | 0.2348199 |
| gold-colored reference-region RGB MAE (27,338 pixels) | 0.5587963 | 0.3807056 |
| front median sRGB luma | 0.1196781 | 0.1429680 |
| aligned reference median sRGB luma | 0.4442259 | 0.4442259 |

Front RGB MAE improved 27.2%, gold-region 31.9%; non-front five-view
foreground brightness remains roughly .099. Stronger CFG responds to the
conditioning but does **not** restore the actual color of the whole model.
Raw candidate-minus-baseline MAE per all pixels, by [R,G,B,roughness,metallic],
was [0.0110733,0.0097137,0.0123852,0.0008271,0.00004790]. Even fixed material
CFG does not imply fixed material because the coupled DiT channels interact.
CPU readback found final BF16 latent MAE 0.0631620 albedo / 0.00985887 material.
This is a controlled evidence point, not a conclusive internal model defect
classification or a general model-quality guarantee. CFG 4.0 remains opt-in;
no production default is changed.

Private captured files (both 33,030,320 bytes, including six five-channel
raw view arrays and final BF16 32-channel latent):
- baseline.safetensors SHA256 `3ba98d9c84060f7e5ebff9c91dabca2e323a05a435380d350d4c26922812fd95`
- candidate.safetensors SHA256 `e29f566abae4a097bd604df102a77d4a85b642ab95b13e364e92e7f4a4fd094f`
- result.json SHA256 `630a812d02a791d014ebbacacd95f686fa6d83bec7b60dc4013f6be55c054618`

Both artifact hashes, tensor shape/dtype/finite data, and baseline prior
element-wise parity were independently checked after readback. Private
same-mesh raw-view comparison PNG (not relighting or baked mesh) SHA256
`972246cddea0e86dce9cecf60dd06f23bafcc0f4a0942557abb360a2e1c9c83e`.
No private raw assets are committed to Git. Preserve final latents for the
next optional isolated decoder test: identical latent / BF16 vs FP32 VAE.
No additional GPU allocation inferred from this result.
