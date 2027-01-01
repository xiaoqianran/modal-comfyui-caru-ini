# Ming Image 0.2 Design → Design-Layer

A dedicated ComfyUI workflow using the author-native BF16 engine, not a new
inference implementation and not a claim that ComfyUI kernels are faster.

Recovery 2027-01-01: the historical graph and GPU receipts are retained.
The ordinary runtime is configured for the historical ComfyUI v0.50.0.
The PRO 6000 image is the cu130/Torch 2.14.1 family used in the earlier
acceptance. The ordinary B200/B300 selection instead uses cu134/Torch
2.15.0; it is not the exact historical private benchmark image.
A locally verified deployment option must not be cited as a new GPU
or public endpoint acceptance. New cloud validation is separate.

```text
Prompt → Ming02DesignBF16 (2048², 12 steps, CFG 1)
               ├── Save original PNG
               └── Ming02DesignLayerBF16 (1024 native working bucket,
                                          12 steps, CFG 2, 4 layers)
                                  └── Save 4 RGBA PNG in original layer order
```

- Default: one RTX PRO 6000, original checkpoint precision BF16, no quantization,
  no approximation or sampling-step reduction. The original source image and
  all 4 separate PNG layers are saved. The layer model's native working bucket
  is 1024, and its author-defined output resize preserves the **aspect ratio**
  within that working bucket, not the source's absolute dimensions. A 2048²
  source therefore produces native 1024² layers. Non-square outputs follow
  `bailingmm_utils.process_ratio`'s resize size in H,W order. No additional
  upscale is applied; 2K-aligned layers would require an explicit separate
  alpha-aware resample and must not be presented as native 2K.
- The upstream Layer API returns a reconstructed composite followed by N layers.
  The node discards only that composite, verifies length/order, RGBA mode and
  author-native expected dimensions, then emits a 4-channel IMAGE batch. The SaveImage node
  writes one PNG per batch element in order. Missing alpha, wrong dimensions or
  missing layers fail rather than fabricating results.
- The two original checkpoint packages have different parameter sets and are
  too large to blindly keep both resident on 96GB (52.9 + 65.2 GB of weights
  excluding activations). A single-active-model cache keeps repeated calls to
  one checkpoint warm and releases it before loading the other. No arbitrary
  compatibility claim for cross-checkpoint encoders. In the combined chain each
  switch reloads the next checkpoint. Disk downloads remain CPU-only and
  reusable from the existing ComfyUI shared Volume V2 cache. The old
  modal-vllm-sglang cache uses a different layout; do not assume zero-copy reuse
  until verified. A local ephemeral lossless PNG feeds the author's filename
  processor; no intermediate encode/upload/decode across GPU containers.
- Snapshot off (first test); minimum containers 0; batch idle 60s; no automatic
  GPU retries; small host memory request 8 GiB with explicit 128 GiB burst
  ceiling. Original author engine uses eager attention by default. Dedicated
  image pins author commit and its compatible Python dependencies; Torch and
  TorchVision are constrained to the installed CUDA wheels, no source builds.
  The author reference torch 2.4.0 is not the Blackwell runtime used in our
  repository; actual compatibility is pending GPU smoke. CPU import gate in
  the image verifies the author API before allocating GPU. Transformer Engine
  is optional in the pinned source and is not installed or compiled. The
  explicit Pillow, Transformers, Diffusers, etc. pins affect only this image.

## Why not the stock ComfyUI workflow?

[Comfy-Org's weights at 6d403d8](https://huggingface.co/Comfy-Org/Ming-Image/tree/6d403d8d73dcad7de33d60c856ceeb1e6a90e591)
include 0.2 BF16 diffusion weights and 0.2 Layer BF16 text encoder, but not the
0.2 Design BF16 text encoder (only INT8/W4A8). The current official
[workflow catalog](https://github.com/Comfy-Org/workflow_templates/tree/0b7d926a3ea5e40a26e930dae06813d79c572b45/templates)
offers Design T2I and editing, not a dedicated Layer graph. Mixing 0.1 BF16
encoder or changing precision would not be a valid same-checkpoint quality
comparison. A separate native Comfy quantized experiment may be added later;
it is not part of this quality workflow.

Weights are the same source revisions as the prior SGLang deployments:
[Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design/tree/3538f4c311cf8f5256d631ddb7f47793f741aa2e),
[Design-Layer](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer/tree/8cee63bf56703672f8a3a3b0a92fb34b9424d1ec).
Every needed source shard and configuration file is individually pinned in
`models.json`. Source: [inclusionAI native inference 041945f](https://github.com/inclusionAI/Ming-Image/blob/041945f5c36d20cbf0fc6debc0a810a747e19644/infer.py).

## Commands (explicit approval before cloud work)

```powershell
$env:WORKFLOW='custom-ming-design-layer'
# CPU download only, after approval:
uv run modal run download-models.py --ensure
# Deploy only after approval:
uv run modal deploy comfyui.py
# Add the verified deployed address as "ming" in your endpoints.json.
uv run python batch_run.py --task tasks/026-002-20261230-ming-design-layer.json
```

No fake endpoint is committed. Graphs are API JSON, importable by the existing
Task Runner. `ming_design_api.json` and `ming_layer_api.json` also allow
stage-wise processing and warmer batching; for standalone Layer upload or
provide `reference.png` via the existing upload path. The standalone graph passes the native inverse-alpha MASK as well as RGB so uploaded alpha is preserved.

## Acceptance scope

PC2 local acceptance: 153 repository unittest cases (152 passed, one optional
Pillow test skipped in the main environment); 11/11 dedicated tests using the
existing Pillow-enabled environment, including a synthesized four-layer PNG
roundtrip and a mock HTTP native collection of five artifacts. Local Modal 1.7.1
App declaration and runner --help succeeded. The exact pinned author infer.py
--validate-only with the real downloaded checkpoint configs reports Design
generation_edit / zero_masked, 2048², 12 steps/CFG1 and Layer layer_decompose /
learned padding / multi_frame_output=true, working 1024, 12 steps/CFG2; these
are CPU configuration validations, not weight or engine execution.
Offline tests establish graph links, exact revision and file layout, existing
Task Runner plan, one-active-model eviction/retry semantics, layer-count and
RGBA/author-native-size gates. They are not neural inference tests.

### First single-card cloud acceptance (2026-12-30)

- Model cache: 66/66 files verified, 118,072,755,162 bytes, 278.388s
  modal-benchmark download/verification, 318.6s including existing downloader
  manifest publication and remote cache verification (371 MB/s aggregate).
- Private CPU image build/author import gate and actual Comfy server node
  registration passed (ComfyUI 0.50.0, Python 3.11.17, Torch 2.14.1+cu130).
  Two initial harness-only CPU failures (source hydration and temporary
  user-directory existence) were corrected without any GPU use.
- One private RTX PRO 6000 Blackwell Server Edition run, no GPU retry.
  66 verified model links 11.071s; ComfyUI startup 11.017s; Design load
  45.445s and 2K BF16 generation 43.863s (12 sampling steps around 24s).
  A real 2048² RGBA PNG was saved and SHA-verified on local readback.
  Layer load 48.318s, 12-step four-layer sampling completed about 96s.
- The first combined graph is **not accepted**: the former adapter's
  equality-to-source-size assumption rejected the Layer output after
  sampling. The raw four layers were not persisted, so their actual image
  mode/dimensions and visual quality cannot be claimed from that run.
  Comfy prompt elapsed 242.02s; GPU function wall 265.419s; sampled peak
  73,883 MiB VRAM and 23.054 GiB cgroup host RAM.
- CPU source-level investigation of the exact pinned author
  `processing_bailingmm2.transform_reference_images` and
  `modeling_bailingmm2.generate` shows the latter resizes layer results to
  `process_ratio(..., highres=1024)`'s **resize_size**. Running the exact
  pinned `process_ratio` and `get_closest_ratio` functions from source on
  CPU yields 2048² → 1024²; source 2048×1536 → 1152×864; and
  2560×1440 → 1280×720. The Layer VAE config and decoder use four
  output channels; real image mode must still pass the runtime gate.
  This fix now derives expected dimensions from the same author helper
  and logs raw output sizes/modes before refusing unexpected results.
- GPU App independently verified stopped with no owned containers;
  partial output and engine log read back and SHA-verified. The temporary
  result Volume was removed only after verification. Existing model cache
  and unrelated workloads are preserved.

## Opt-in two-design, one-container batch

Use `tasks/026-003-20261230-ming-grouped-pair.json` with the same runner
instead of submitting the single-item task twice. The default remains unchanged.
One graph runs both 2K Designs before either four-layer decomposition. The
two-input barrier returns the two original image references: no tensor stack,
copy, serialization, or extra GPU allocation in this node. Per-item seeds and
file prefixes are independent. A pair trades first-item latency for batch
throughput and retains both CPU image tensors until Layer consumes them (a
2048² four-channel float32 tensor is 64 MiB). Use the single task for an
interactive result or when the second design is not ready.

With a new worker, no prompt cache hits and no evictions between nodes, the
model loader runs Design + Layer once rather than once per item. The historical
45.445 + 48.318 = 93.763 s/pair is a *cold-load reference*, not a measured
speed-up. It does not reduce sampling time; repeated loads may be faster with
a warm filesystem cache. Verify by running sequential vs grouped with both
originals and all eight ordered RGBA layers, equal per-item seeds, true native
1024 output bucket, same 12 steps, precision, GPU and image; record load counts,
ten file-level checks plus visual/alpha checks, first result and total time.

HF LFS metadata on the two exact revisions linked above identifies identical
bytes for all seven MLLM shards (34,004,226,864 bytes) and the VAE
weight, but not the connectors or projection MLP. The MLLM and VAE configs
also match. Do not alias whole loaded models: the official
[loader](https://github.com/inclusionAI/Ming-Image/blob/041945f5c36d20cbf0fc6debc0a810a747e19644/modeling_bailingmm2.py#L323-L511)
attaches stage-specific adapters, inference profile and diffusion generator
to the model constructed with the chosen device map. Cross-stage MLLM reuse
has not been validated for module state, placement, dispatch hooks or outputs.
Original BF16, eager attention and single-active-model eviction are unchanged.

### Grouped pair cloud acceptance (2026-12-30)

One private RTX PRO 6000 Blackwell Server Edition on Modal (commit
`aad3c3a`); no retries or public service. Torch 2.14.1+cu130, CUDA 13.0,
SM120, driver 620.70.10. CPU preflight linked 66/66 pinned assets and checked
all four real Comfy node schemas. Both Designs ran before either Layer,
preserving seeds 42/43, BF16, 12 sampling steps and dimensions.

| Stage | Actual seconds |
| --- | ---: |
| Design model load (once) | 48.871 |
| Design inference, first / second | 45.192 / 26.173 |
| Layer model load (once) | 45.993 |
| Layer inference, first / second | 103.478 / 103.278 |
| Comfy prompt execution | 376.44 |
| GPU function wall (including cache links/startup) | 393.30 |

Cache linking 1.259 s; Comfy start 14.018 s. Peak sampled VRAM 73,723 MiB
(~72.00 GiB), peak cgroup RAM 22.63 GiB. Prompt duration averages 188.22 s
per input in this two-item batch. There is no matched sequential A/B, so
the earlier 93.763 s cold-load estimate is not a measured saving. The
second Design is warmer; Layer generation is effectively unchanged.

Both source PNGs were 2048² RGBA; all eight ordered layers were 1024² RGBA,
four distinct SHA-256 values per input, with transparency in each group.
The last layer of the second group is nearly opaque background. All 10
PNGs decoded after retrieval; native dimensions, order, mode, alpha extrema,
byte count and SHA-256 were checked against the committed manifest. All 11
payloads including engine log verified (17,608,519 bytes). The prior output
dimension gate failure is resolved; the grouped graph passed functional
acceptance.

Visual caveat: both source images interpreted "four distinct depth planes"
as stacked horizontal storyboard strips. The layers preserve those strips
and contain fragments; this is not proof of polished continuous scene
layering or exact reconstruction fidelity. For new continuous scenes omit
the ambiguous panel/depth-layer directions from Design text and specify
decomposition separately. No approximation, quantization, forced pixel
resizing or default behavior change was introduced.

Evidence is retained on PC2: intent, CPU/GPU logs, manifest, all 10 PNGs,
contact sheet and readback/closeout reports. App `ap-jgudCP64r12bH6Gvve8maz`
was stopped; owned and account-wide containers were independently confirmed
empty, and temporary result Volume removed after successful manifest
readback. Shared model cache preserved. No additional GPU run or public
artifact upload.

Compare engines only with identical source, native bucket, layer count,
steps, precision, GPU and timing boundary.

### Matched B200+ hardware comparison (2026-12-30)

The separately authorized one-card B200+ test allocated NVIDIA B200
(SM100, 191,512,838,144 visible bytes), not B300. Same exact graph SHA-256
`b15e910383fc241521002c20b8200ed1b819e7f92e5ced0e99af15a84e5f3e10`,
same prompts/seeds/checkpoints/12 steps/BF16/native resolution, one active
model. Ming code and workflow SHA were unchanged at commit `bc65fad`.
CPU preflight linked 66/66 assets, four real node schemas passed; same
Torch 2.14.1+cu130, driver 620.70.10, ComfyUI 0.50.0.

| Stage | PRO6000 seconds | B200 seconds |
| --- | ---: | ---: |
| Design model load | 48.871 | 63.676 |
| First Design inference | 45.192 | 28.954 |
| Second Design inference | 26.173 | 7.247 |
| Layer model load | 45.993 | 72.469 |
| First Layer inference | 103.478 | 28.543 |
| Second Layer inference | 103.278 | 27.754 |
| Both model loads | 94.864 | 136.145 |
| Four generation stages | 278.121 | 92.498 |
| Comfy prompt execution | 376.44 | 231.75 |
| GPU function wall | 393.300 | 254.637 |

The B200 took 38.44% less prompt time (1.62× throughput) and 35.26% less
GPU wall time. Generation only was 3.01× faster, but cold model loading
was 41.281 s slower in this observed run (checkpoint loading also depends
on host/storage conditions). B200 cache link and server startup took
7.446 s and 13.020 s. Peak sampled VRAM 67,122 MiB (65.55 GiB), peak cgroup
RAM 21.37 GiB. Approximately 112.81 GiB of visible VRAM remained at
measured peak; this run did not test dual model residency. No repeated-run
distribution or cost-normalized comparison.

Both 2K RGBA originals and all eight ordered native 1024² RGBA layers
passed functional gates and local decoding; 11/11 committed payloads
including log SHA/size verified (17,857,468 bytes). All 10 PNGs differ
in SHA across GPU types despite identical graph; the two original RGB
pixel MAE values are 21.10/255 and 15.64/255 respectively. Scene themes
and horizontal storyboard-strip issue remain visually similar, but layer
partitioning differs. This does not prove visual equivalence or improved
reconstruction. Neither run changed quality settings. No extra GPU runs.

App `ap-ryxxbiRFyrc5R1Ij24PLeN` was independently verified stopped,
owned/account-wide containers empty, result Volume removed only after
manifest readback. PC2 evidence includes artifacts, two intent records
(selector correction before GPU call), contact sheet, cross-GPU comparison
and release receipt. Shared weight cache preserved. No public upload.
The default pipeline and GPU selection remain unchanged.

## Optional BF16 dual-resident cache (single B200+)

The default remains one active model on PRO6000. For a long, serial
batch, opt in explicitly to keep both independent author checkpoints on
the same GPU:

```powershell
$env:WORKFLOW='custom-ming-design-layer'
$env:MODAL_GPU='B200+'
$env:MING_RESIDENCY='dual'
$env:COMFYUI_SNAPSHOT_MODE='off'
# Deploy only with separate authorization:
uv run modal deploy comfyui.py
```

The setting is baked into the workflow-specific image environment and
deployment identity. Dual mode only accepts one B200/B200+/B300, disables
the two-Comfy-server configuration on explicit B300, and rejects GPU
Snapshot (not yet tested). Do not execute simultaneous independent model
inferences. The existing process lock serializes author engines.

Memory admission requires a single BF16-capable B200/B300 with at least
170 GiB visible, current cached checkpoint file sizes plus 24 GiB load
reserve (both checkpoints on first load), and 16 GiB free before/after
generation. All registered parameters must remain on CUDA:0, with no
CPU/disk device map or offload hook, no meta tensors, and only small CPU
bookkeeping buffers permitted. The pipeline's actual registered VAE and
transformer must match those inspected. Real unique parameter-storage
bytes, dtype, stable object and storage fingerprints, CUDA memory
statistics, and load counts are logged. Any exception invalidates the
cache until worker restart: no hidden unload/reload, quantization,
offload, or fallback. No cross-checkpoint internal weight aliasing.

### One bounded B200+ dual-resident acceptance (2026-12-30)

A single B200 (SM100, not B300) ran three sequential grouped prompts in
one Comfy process; same source prompts, BF16, 12 steps, native 2K Design
and 1024 Layer, two images/four ordered layers each. Cold pair used
seeds 42/43; hot pairs 44/45 and 46/47 to prevent stale prompt-cache hits.
Same base graph SHA as the prior B200 comparison; output path prefixes
and later seeds differ. No automatic retries, no service deployment, GPU
function deadline 900s.

| HTTP prompt pair, seconds | Design 1 / 2 | Layer 1 / 2 | Total |
| --- | ---: | ---: | ---: |
| Cold 42/43 | 26.676 / 6.874 | 26.514 / 25.886 | 194.951 |
| Hot 44/45 | 6.872 / 6.863 | 25.868 / 25.861 | 69.742 |
| Hot 46/47 | 6.874 / 6.872 | 25.926 / 25.894 | 70.173 |

One Design load (50.968s); one Layer load (53.796s) for all twelve
generation calls. The 24 before/after residency events confirm both
identities and CUDA storages remain unchanged from first Layer through
both hot pairs. Actual unique BF16 CUDA weight storage:
Design 49,715,695,336 B (16,342 registered parameters); Layer
49,715,710,696 B (16,344 registered parameters). Combined ~92.60 GiB;
both reported 464 B CUDA buffers, no CPU buffers. This is measured
parameter storage, not the HF package file size. Peak sampled VRAM
122,228 MiB (~119.36 GiB), peak torch allocated 121,730,466,540 B,
peak torch reserved 127,238,406,144 B, minimum free at admission gates
63,347,687,424 B (~59.00 GiB), cgroup RAM peak 23.775 GiB.
Cache link 7.822s, server start 9.014s, total GPU function wall
352.886s (six images + 24 layers).

Hot pairs average 69.957s or 34.979 seconds per complete image plus
four layers. Prior single-active B200 pair HTTP timing was 233.561s;
hot dual-resident pair is ~70% shorter but this compares a warmed
worker with a cold pair, not a matched hot-single A/B. Cold pair
194.951s versus prior 233.561s reflects different cold load times too.
The validated improvement is avoiding all repeated model loads while
keeping quality settings unchanged, not a general per-kernel speedup.

30/30 PNGs locally decoded, with expected sizes and ordered distinct
layers, nonempty alpha data and meaningful transparency per layer
group; all 31 payloads including engine log SHA/size verified
(55,907,347 bytes). Exact same-seed cold pair versus prior single-active
B200: **10/10 decoded RGBA images pixel-identical**, all channel MAE=0.
PNG file SHA differs because graph metadata/output prefixes differ.
This establishes pixel equivalence for the matched test, not other
seeds/hardware. Visual review of all three contact sheets shows the
same storyboard-strip issue in most images, with one single-scene
mountain greenhouse in pair 2; the prompt itself remains a content
quality limitation.

App `ap-6fU48o20srUsyzo2Zf12Jn` stopped; owned/account-wide containers
independently empty, run-specific Volume removed after verified readback.
PC2 holds the three contact sheets, all PNGs, manifest, pixel comparison
and release evidence. No public upload. The optional mode's model-cache
logic was GPU-tested at `c8bd253`; normal deployment environment wiring
was checked locally without a new GPU or deployed endpoint.

### Warm serial scheduling ABBA (2026-12-30)

One B200+ request allocated NVIDIA B200 (SM100), with both BF16
checkpoints resident in a single Comfy process. Same two prompts,
seeds, checkpoints, 12 steps, 2048² Design and four native 1024² RGBA
layers per image. Each schedule uses the native SaveImage node's IMAGE
return value to enforce save-before-next-stage dependencies, plus three
test-only seed gates; no extra image copying or file transfers.

A: Design1 → Design2 → Layer1 → Layer2.
B: Design1 → Layer1 → Design2 → Layer2.

One cold warmup (seeds 40/41), then A1/B1/B2/A2 (matched seed groups
42/43 and 44/45). The test-only server flag `--cache-none` disables
graph-result caching, not the author model cache. CPU schema, pinned
66-file cache and a real repeated tiny SaveImage/gate graph passed
before GPU execution: the probe produced four distinct filenames in
two identical executions. The 40 pre/post residency events independently
verified the actual model ordering, identity fingerprints and exactly
two model loads over all five prompts.

| Trial | Seeds | First complete image + 4 layers saved | Both images + 8 layers saved |
| --- | --- | ---: | ---: |
| Warmup A (cold, excluded) | 40/41 | 220.857s | 250.807s |
| A1 | 42/43 | 47.406s | 77.248s |
| B1 | 42/43 | 38.292s | 76.958s |
| B2 | 44/45 | 38.304s | 77.179s |
| A2 | 44/45 | 47.291s | 77.204s |
| Mean A (hot) | | 47.348s | 77.226s |
| Mean B (hot) | | 38.298s | 77.069s |

B reduces first-result save-ready time by 9.05s (19.1%) with negligible
total-time difference (0.157s, 0.20%). First-ready measures native
server-side completion of the first five PNG writes, not client download
or network latency. Both schedules perform the same neural work:
hot Design ~7.33–7.41s and Layer ~28.00–28.11s. This is serial
scheduling, not a GPU kernel or simultaneous-CUDA-stream speedup.

All 50 PNGs (including warmup) decoded with expected sizes, ordering,
alpha and nonempty data; all 51 manifest payloads including engine log
verified by byte count and SHA-256 (90,906,005 bytes). Across the two
matched A/B groups, all 20/20 decoded RGBA pairs were pixel-identical
(all per-channel MAE=0). Total GPU function wall 579.174s (within 900s
cap); sampled peak VRAM 122,198 MiB (~119.33 GiB), cgroup RAM 23.768 GiB.
Torch peak allocated 121,730,466,540 B; minimum measured admission-gate
free 63,379,144,704 B. These are memory measurements, not SM/Tensor Core
activity, bandwidth saturation or GPU utilization counters. Concurrent
CUDA execution was not tested.

For interactive dual residency, B is preferred if the caller values
first-result readiness; A remains useful with the single-active-model
cache to avoid repeated checkpoint replacement. The experiment did not
change production scheduling or run additional GPU tests.

App `ap-k5AwJUg7NdpiysLnfUSyY3` stopped, owned and account-wide
containers independently confirmed empty, temporary result Volume
deleted only after verified readback. The 50 PNGs, manifest, pixel
comparison, exact harness/probe source, and closeout remain on PC2.
No deployment or public upload.

### True CUDA stream concurrency (2026-12-30)

One separately authorized B200+ request allocated NVIDIA B200. It
compared three images (seeds 42/43/44) in the same warm dual-resident
process: serial Design1/Layer1/Design2/Layer2/Design3/Layer3 versus
Design1 → (Design2 + Layer1) → (Design3 + Layer2) → Layer3.
Separate CUDA streams and independent author models, processors and
schedulers; same prompts, 12 steps, BF16 and native 2048²/1024²
resolution. Both use the native Comfy PNG pixel conversion. Timings
exclude loading, preheat and a separate representative profiling wave;
include local output writes and memory/identity guards. No production
concurrency change.

The pinned author `ImageGenerator.sample` calls
`generator=torch.manual_seed(seed)`, resetting shared RNG state.
The private probe replaces exactly that expression with
`torch.Generator(device='cpu').manual_seed(seed)` in the method's
private test process; no global torch monkeypatch. CPU preflight
verified 66 assets, actual source RNG audit (initialization, the generator,
and inactive VAE stochastic branch), both VAE argmax profiles and
scheduler stochastic_sampling=false. Three CPU BF16 noise cases were
bit-exact and independent threaded generation preserved global CPU RNG.
Production adapter remains unchanged.

After preheating, incremental peak reserved/allocated storage measured
Design 24,767,365,120 B and Layer 27,156,021,248 B. Each parallel wave's
admission required 70,105,694,208 B free VRAM (these estimates, at least
24 GiB each, plus 16 GiB reserve); actual free before the matched waves
89,562,087,424 B and 89,494,978,560 B. Fail closed on inadequate
headroom/output mismatch; no fallback/offload/retry.

| Three-image warm trial | Serial | True concurrency |
| --- | ---: | ---: |
| First five PNGs locally ready | 37.091s | 41.818s |
| Total 15 PNGs locally ready | 111.609s | 105.168s |
| GPU busy % median (1s samples) | 100 (108 samples) | 100 (102 samples) |
| GPU memory activity % median | 18 | 20 |

Concurrent saves 6.441s total (5.77%) but increases first-ready latency
4.728s (12.75%). Concurrent wave wall 33.867s/33.716s with CUDA event
windows overlapping 11.417s/14.357s.

Separate representative CUDA-only PyTorch profiler/CUPTI wave recorded
61,787 and 66,973 kernel events on trace streams 13/17. Merging execution
intervals per stream and intersecting yielded only **0.510631s actual
cross-stream kernel overlap** across 44,567 intersection intervals in
the ~34s profiled wave. Long overlapping CUDA event windows/host
submissions thus do not equal concurrent kernel occupancy. The profile
wave is excluded from the timed comparison. nvidia-smi GPU utilization
is the fraction of its sample interval with kernel activity, and memory
utilization is the time fraction with device-memory read/write activity;
neither measures Tensor Core occupancy or HBM bandwidth saturation.

Both checkpoint load counts remained one. Peak sampled VRAM
146,722 MiB (~143.28 GiB), cgroup RAM 20.42 GiB; GPU function wall
434.939s (within 900s). All 40 PNGs locally decoded and all 41 manifest
payloads including compressed kernel trace SHA/size verified
(81,087,252 bytes). Matched serial vs concurrent decoded RGBA
15/15 pixel-identical; the isolated serial first two images and all
eight layers also match the earlier original single-active B200 output
10/10 pixel-for-pixel (all channel MAE=0). This validates these seeds and
quality settings, not arbitrary model pairs/hardware. One matched trial
per schedule, not a distribution.

Recommendation: prefer serial interleaving for interactive first output.
True concurrent execution only modestly helps this batch, delays first
output and increases peak VRAM; do not enable it globally.

App `ap-nSLkrdwpV4VcvgIF4L3nOS` stopped; owned and workspace-wide
containers independently empty; temporary Volume deleted after verified
readback. PNGs, manifest, compressed kernel trace, readback/pixel
comparison and exact private harness remain on PC2.
No production changes, new GPU allocation, deployment or public upload.
