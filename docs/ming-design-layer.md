# Ming Image 0.2 Design → Design-Layer

A dedicated ComfyUI workflow using the author-native BF16 engine, not a new
inference implementation and not a claim that ComfyUI kernels are faster.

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
  is 1024; the author restores output to the original source size (2K by
  default), which does not turn its internal 1024 synthesis into a native 2K
  generation. No additional upscale is applied.
- The upstream Layer API returns a reconstructed composite followed by N layers.
  The node discards only that composite, verifies length/order, RGBA mode and
  source-size equality, then emits a 4-channel IMAGE batch. The SaveImage node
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
RGBA/source-size gates. They are not neural inference tests. No cloud image
build, weight download, service deployment, GPU run, or production benchmark has
been performed. First authorized scoped test should verify GPU identity, source
version and exact model revisions; validate 1 original + 4 distinct layer files,
mode/dimensions/order, native reconstruction fidelity, per-stage load and
inference times, GPU peak, host memory peak, and independent resource release.
Then compare against prior SGLang at identical source, settings, precision and
hardware; separately measure single-stage batching vs combined graph.
