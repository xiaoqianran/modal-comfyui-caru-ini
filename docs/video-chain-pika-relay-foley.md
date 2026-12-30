# Pika H3 → RelayVSR → HunyuanVideo-Foley

This workflow runs one ComfyUI graph end to end, without writing an MP4
between generation, super-resolution and Foley. It is an implementation
candidate, NOT a GPU-accepted or deployed service.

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
  H3/SR in another request. GPU residency and latency still require measurement.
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
Modal resource release and artifact hashes. No empirical speedup measured.

Upstream: ComfyUI v0.50.0 native nodes_minimax_h3, text_encoders/minimax,
nodes_wan RelayVSRConditioning/VSRDecode, nodes_video CreateVideo/SaveVideo;
Tencent-Hunyuan/HunyuanVideo-Foley commit df7b005b5023df2a9b73e1d66dd51d452799884e.
The third-party Foley wrapper unconditionally unloads other models and can
return silent output on failure, so this graph uses a small fail-closed node.
Respect underlying model licenses and region limits.
