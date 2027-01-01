# Private UHD resize experiment (not the default)

The historical experiment is documented for evidence only. The recovered
Pika/H3 acceptance runner is blocked until rights and data residence are
resolved; a standalone model-free resize probe may be reviewed separately.

The Pika / Relay / Foley graphs still use ComfyUI v0.50.0
`ImageScale(lanczos, center)` and the original H.264 CRF18 encoder. No
weights, sampler, Foley inputs, or final codec options change.

The new private acceptance switch tests NVIDIA CV-CUDA 0.20.0
`pillowresize` (not the generic `resize`). PyPI publishes a CU13 Linux
x86_64 wheel with CPython 3.11 bindings; the script pins the wheel URL
and SHA-256. No source build or automatic dependency upgrades. Actual
CUDA driver compatibility, installed Pillow version, parity and timing
must still be established on B200-class hardware.

1. With separate GPU approval, `scripts/accept_video_chain.py --stage uhd-probe --run-id <id> --record <new-dir>` runs only a synthetic RGB probe (CPU-origin and GPU-origin tensors) on one GPU, no model weights, no Volume, 120 s function timeout, no retries.
2. Once approved for an end-to-end run, use the normal private acceptance options plus `--uhd-ab`. This runs the probe **before** touching the cache or loading models. Every **actual** decoded frame is then resized both ways; any unequal value fails before final encoding. An unapproved or failed comparison is never published or selected by default.
3. Inspect `result.json`: device, exact dimensions/crop, all 124 frames, library versions and equal=true. Candidate time includes crop, uploads/downloads as needed, layout/normalization, writing the final batch, and waiting for the CUDA stream. Timing is sequential in two-frame chunks, not a repeated median and not the old one-shot 31.60 s baseline. The full A/B prompt pays for **both** paths; it is not optimized user-facing latency.

Input to both paths is the same Comfy float32 RGB frame batch. Cropping
2688×1536 to 2688×1512 removes 12 pixels at top and bottom before the
resize to 3840×2160. Encode decisions occur only after an exact
pre-encoding tensor comparison. Transient work is limited to two frames;
the returned batch still consumes the usual ~12.34 GB at float32.

The prior full prompt took 268.24 s. Optimizing resize alone can save **at
most** its previous 31.60 s (11.8%), before additional transfers. Do not
report that bound as a result. Moving x264 into a second container would
also require transferring 3.09 GB of raw 4K RGB8, or 12.34 GB of
float32 frames. Keep final x264 encoding local until a complete
transport+queue+encoding comparison justifies otherwise.

Sources: [ComfyUI scaling](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/comfy/utils.py),
[NVIDIA reference comparisons](https://github.com/CVCUDA/CV-CUDA/blob/v0.20.0/tests/cvcuda/python/test_oppillowresize_pillow.py),
[official sample](https://github.com/CVCUDA/CV-CUDA/blob/v0.20.0/samples/operators/pillowresize.py),
[wheel](https://pypi.org/project/cvcuda-cu13/0.20.0/).


## 2026-12-30: model-free probe passed on one B200

Private run `1230-uhd01`, Modal SDK 1.7.1, source `208067b`.
The CPU preflight caught the original image-layer ordering bug (a build
layer cannot follow `copy=False` source mounts). Fixed before requesting a
GPU. The complete CV-CUDA CU13 0.20.0 wheel was downloaded and explicitly
SHA-256 verified (`0adb51c30f79f8a4d3194e07ccd3b7907bf184ad1d7802564dc78d46090b75ef`)
in the builder, then installed without dependency upgrades; this build
layer took 7.78 s. CPU metadata verified CPython 3.11 native extension,
Torch 2.15.0+cu134, Pillow 13.0.0 and NumPy 1.26.4.

Actual device: NVIDIA B200 (SM100, 183359 MiB, driver 620.70.10).

| Synthetic input | Target | Pillow chunked | CV-CUDA chunked | Tensor equality |
| --- | --- | ---: | ---: | --- |
| 3 CPU-origin RGB float32 frames, 2688×1536, values outside [0,1] too | 3840×2160 | 0.722107 s | 0.356992 s | exact |
| 1 GPU-origin RGB float32 frame, 45×31, 8-bit boundary values | 55×33 | 0.000510 s | 0.032306 s | exact |

The 4K synthetic case saved 50.56% (2.02× acceleration), including the
candidate's layout, normalization, copying and stream synchronization.
The tiny GPU-origin case was slower due to fixed overhead. These are
single measured passes on **only 3+1 synthetic frames**, not repeated
medians or a 124-frame real H3/Relay test. Neither the actual full-video
speedup nor fidelity on all actual frames has yet been established.
No video or sound was generated, no weights loaded, no Volume created,
and no production graph or default changed. The original resize and
H.264 CRF18 encoder remain the default. The optional candidate still
requires an explicitly approved exact-frame A/B before changing defaults.

The only GPU app `ap-859nd0vsyQ9pM7TgdU50lO` (call
`fc-01MB3F3FHRNTS678J49MVCRC7H`) was independently verified stopped, owned
container list empty. The concurrent Ming acceptance app was unrelated
and not stopped. Local run records contain intent, result, CPU/GPU logs,
app state, container and Volume inventories and release receipt.
