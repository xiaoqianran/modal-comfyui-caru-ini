# Pika H3 → RelayVSR → HunyuanVideo-Foley

This workflow runs one ComfyUI graph end to end, without writing an MP4
between generation, super-resolution and Foley. It has passed one private B200 cold-request GPU acceptance on 2026-12-30; it is not a deployed production service.

> Recovery status (2027-01-01): source and offline tests only for the
> Pika/H3 persistent Modal lane. The historical B200 result is evidence
> of the technical graph, not permission to run it now. The deployment
> entry point, model downloader, acceptance runner, batch task runner and
> durable plan preparation/resume fail before cloud submission or writes; renamed
> manifests and aliases are checked against model/graph contents. The H3/Pika rights and
> storage territory must be resolved first. [H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)
> and [Pika checkpoint](https://huggingface.co/Pika-Labs/Pika-H3-Flex)
> exclude certain territories, including the United States; standard
> Modal persistent Volume/Image data is stored in the US
> ([Modal data residency](https://modal.com/docs/guide/data-residency)).
> Selecting a Japanese compute region alone does not fix persistent
> storage. A separately reviewed compliant regional workflow or
> documented permission from the rights holder is required. Foley's
> [own license](https://huggingface.co/tencent/HunyuanVideo-Foley) also
> applies. Commands below are historical reproduction records, not launch
> instructions for this recovered branch.

## Quality and memory

- Pika H3 FL2VA BF16 DiT + BF16 Pika LoRA and official Comfy BF16
  Qwen3-VL encoder: native minimax encoder uses the truncated 50-layer,
  unnormalized hidden state. The original six Pika sigmas and LCM
  sampler are unchanged. Source 1344×768, 124 frames, 24 fps (5.1667 s).
- RelayVSR official Comfy x2 INT8 convrot checkpoint (not a BF16 claim),
  one distilled Euler step, CFG 1 and FP32 x2 decoder. Its neural output
  is 2688×1536, then Lanczos aspect-preserving center cropping/resampling
  produces 3840×2160 UHD. This is not native 4K neural detail. To retain native Relay x2 output, set uhd.width=2688 and uhd.height=1536 in the task (same-size ImageScale is a no-op), then use verify_video_chain.py --native-x2. The default stays UHD. Final H.264
  MP4 CRF 18. A frame count differing from 124 is rejected.
- HunyuanVideo-Foley official XL BF16/50 steps/CFG 4.5, 48 kHz, environmental
  SFX only. XL is the previously GPU-tested checkpoint in modal-vllm-sglang.
  No H3 audio decode or original music is included in this workflow.
  Foley consumes the SR frame batch directly at its original timing.
  Failed inference or mistimed audio raises instead of silently saving.
  The optional video_pika_relay_foley_with_raw_api.json writes the original
  silent source clip beside the final clip; regular templates output only
  the final MP4. The optional source clip is H.264 CRF 18 encoded once; it is not pixel-lossless, and is not a model intermediate. The main graph passes original float frames directly, so there is no encoded intermediate to decode.
- B200+ is the initial high-quality baseline: BF16 DiT ~66.28 GB and
  encoder ~51.51 GB before VAE/LoRA/SR/Foley/activations. Do not assume
  PRO6000 can keep these resident. Comfy normal VRAM policy reclaims
  memory for Foley; Foley is cached on CPU between prompts and staged to
  GPU only during its phase. This avoids unmanaged memory competing with
  H3/SR in another request. The first private run's peak was 132838 MiB (129.72 GiB) on B200; hot residency and throughput still require measurement.
- HF model revisions and upstream Foley source commit are pinned.
  Uses existing CPU downloader/Volume V2 and offline links. No runtime
  Hub fetch. Original feature encoders, scheduler and denoiser are used;
  RGB frame selection happens in memory instead of through a temporary
  compressed video. Preflight uses pinned direct Python deps and
  prebuilt Torch/cu134 wheel family, no CUDA kernel source build. TorchAudio 2.11.1 uses stable Torch ABI (official Linux cu134 wheel SHA pinned); it is not tied to Torch 2.15. CUDA runtime still needs a real GPU check.

## Use existing task runner

Workflow directory: custom-pika-relay-foley. T2V and I2V API prompts can be
submitted to the existing /prompt endpoint; I2V requires setting
image_input.image to an uploaded input image. Use the 026 demo task
with endpoint named pika-relay-foley configured to the actual deployed
environment. Do not point it to an H3-only service. No URL is invented.

Before a separately authorized deployment: set WORKFLOW to the above
name, use the repo's download-models --ensure and --check-only paths,
and complete CPU build/import first. ComfyUI v0.50.0 is pinned by models.json.
Deploy by existing launch scripts only after approval. Set the actual
pika-relay-foley URL in local endpoints.json, then run:

    uv run python batch_run.py --task tasks/026-pika-relay-foley-demo.json

The default graph uses a single terminal SaveVideo. Keep the original
Pika workflow for independent raw generation, or use the optional raw
variant. These templates are API JSON, not fabricated editor UI graphs.

## Acceptance gate before production

CPU: run python -m unittest discover -s tests -p test_video_chain.py;
validate local model receipts, exact node schema and import in the built image.
No cloud app or GPU should be started just to validate JSON.

GPU: one bounded experiment, record cold start, H3, SR, Foley feature/
diffusion and final encoding time separately; repeated requests with
different seeds must not reuse old output. Measure peak RAM/VRAM and actual GPU.
Run python scripts/verify_video_chain.py path/to/final.mp4. FFprobe must verify 3840×2160, 124 frames, 24 fps, duration 5.1667 s within
one video frame, valid 48kHz audio, matching audio/video duration within
one video frame (allow codec priming), full decode of both streams and
no unexpected extra files. Review visual flicker, temporal sharpness and
the Foley sync on an original natural scene. Compare to the same fixed
source and output settings on independent specialized engines. Verify
Modal resource release and artifact hashes. No matched comparative or hot speedup measured.

Upstream: ComfyUI v0.50.0 native nodes_minimax_h3, text_encoders/minimax,
nodes_wan RelayVSRConditioning/VSRDecode, nodes_video CreateVideo/SaveVideo;
Tencent-Hunyuan/HunyuanVideo-Foley commit df7b005b5023df2a9b73e1d66dd51d452799884e.
The third-party Foley wrapper unconditionally unloads other models and can
return silent output on failure, so this graph uses a small fail-closed node.
Respect underlying model licenses and region limits.

## Private GPU acceptance, 2026-12-30

One B200 (183359 MiB, driver 620.70.10), Torch 2.15.0+cu134, ComfyUI
v0.50.0. Fresh CPU cache readback confirmed 21/21 pinned weight files
(140.816 GB). CPU ABI checks and real Comfy node/model schema passed;
GPU fully completed one cold prompt. CPU import/build errors were
corrected before the only GPU allocation. Result was independently
retrieved from the per-run Volume and all four manifest entries matched.

| Stage | Measured seconds |
|---|---:|
| GPU container cache link | 7.301 |
| Private Comfy startup | 14.127 |
| Pika H3: cold text/model/6-step sample and VAE | 147.912 |
| RelayVSR x2: load, sample and decode | 16.698 |
| Foley XL: load, feature extraction, 50 steps and cleanup | 51.517 |
| UHD crop and resize | 31.604 |
| Final SaveVideo H.264 CRF18 | 20.504 |
| Comfy prompt | 268.238 |
| Complete GPU-side elapsed (including startup/cleanup) | 290.327 |

Artifact: 31,096,280 bytes, 3840×2160, 124 frames, 24 FPS,
video 5.166667 s, AAC 48kHz audio 5.166 s. Both streams fully decode;
SHA256 1a5da2a3ba1fdf96a2ad66efaf8e1ea299df169165b13f5220ad9bbd212fa6e1.
Audio peak -7.83 dBFS/RMS -25.50 dBFS, non-silent; no human audio review.
Five sampled frames show a continuous natural stream with stable rocks
and leaves, not a claim about all frames. No comparative run performed.

Precision distinction: H3 DiT is confirmed BF16 by the native model log;
the official 50-layer BF16 stored encoder uses Comfy's default FP16
runtime text encoding, and Relay's stored FP32 Flash VAE similarly
logs runtime FP16. Relay DiT has official INT8 convrot mixed precision;
Foley XL uses upstream BF16. A strict runtime encoder/decoder precision
change is separate work requiring an approved quality/VRAM comparison.
The source model weights have not been silently replaced.

Both postprocess times were independently identified: the pinned native
Comfy Lanczos code moves each frame to CPU NumPy/Pillow for resize, and
the actual MP4 carries x264 core165 CRF18 encoder metadata. This is 52.108s
of CPU stages; not evidence of neural inference inefficiency.
B200 has no NVENC according to NVIDIA's official video decoding GPU
requirements. GPU Lanczos that matches Pillow crop/uint8 rounding, or
asynchronous CPU encoding after GPU completion, are candidates; preserve
quality by testing numerical/media equivalence rather than silently
switching kernels or codec.

The remote artifact report was committed before an RPC deserialization
failure: torch.__version__ is a TorchVersion string subclass on the
remote and needs torch when unpickling locally. Recovered the complete
result from its verified manifest without repeating any GPU task.
The acceptance runner now returns JSON text across the RPC boundary.
