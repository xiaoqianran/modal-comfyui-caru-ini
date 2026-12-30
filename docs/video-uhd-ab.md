# Private UHD resize experiment (not the default)

The production Pika / Relay / Foley graphs still use ComfyUI v0.50.0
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
