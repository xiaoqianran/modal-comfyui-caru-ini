"""HunyuanVideo-Foley XL node: pinned official inference, RGB frame batch in, AUDIO out.

No video file intermediate, no runtime weight download, no silent fallback.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import math
import sys
import time

PACKAGES = "/opt/comfy-hunyuan-foley"
WEIGHT_ROOT = "hunyuan_foley"
REQUIRED = {
    "xl": ("config_xl.yaml", "hunyuanvideo_foley_xl.pth",
           "synchformer_state_dict.pth", "vae_128d_48k.pth"),
    "siglip": ("config.json", "model.safetensors", "preprocessor_config.json"),
    "clap": ("config.json", "pytorch_model.bin", "merges.txt", "preprocessor_config.json",
             "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"),
}
MODELS = ("foley_model", "dac_model", "siglip2_model", "clap_model", "syncformer_model")
NEGATIVE = "noisy, harsh, music, singing, narration, speech, dialogue"
SAMPLE_RATE = 48000
VRAM_RESERVE = 32 * 1024**3


def validate_paths(root):
    root = Path(root)
    missing = [str(root / key / file) for key, files in REQUIRED.items()
               for file in files if not (root / key / file).is_file()
               or (root / key / file).stat().st_size <= 0]
    if missing:
        raise RuntimeError("Foley cache incomplete; run download-models.py --ensure: "
                           + ", ".join(missing))
    return root


def frame_indices(frame_count, fps, target_fps):
    """Uniform presentation-time resampling, clamping the final held frame."""
    if (not isinstance(frame_count, int) or frame_count < 1
            or not math.isfinite(fps) or not 1 <= fps <= 120
            or not math.isfinite(target_fps) or target_fps <= 0):
        raise ValueError("Invalid frame count or FPS")
    duration = frame_count / fps
    if not 1 <= duration <= 15:
        raise ValueError("Foley requires 1–15 seconds, without silent truncation")
    return [min(frame_count - 1, math.ceil(i * fps / target_fps - 1e-8))
            for i in range(math.ceil(duration * target_fps - 1e-8))]


def _imports():
    if PACKAGES not in sys.path:
        sys.path.insert(0, PACKAGES)
    from hunyuanvideo_foley.utils import model_utils, feature_utils
    return model_utils, feature_utils


def _local_hf(cls, expected_id, local_dir):
    # Restrict the upstream module's hardcoded Hub ID to the exact cached
    # component; never redirect or silently fall back to a different model.
    def load(model_id, *args, **kwargs):
        if model_id != expected_id:
            raise RuntimeError("Unexpected Foley component: " + str(model_id))
        return cls.from_pretrained(str(local_dir), *args, **kwargs,
                                   local_files_only=True, trust_remote_code=False)
    return SimpleNamespace(from_pretrained=load)


def load_official(root, device):
    model_utils, _ = _imports()
    from hunyuanvideo_foley.models.synchformer import motionformer, ast_model
    root = validate_paths(root)
    def require_local(path, *args, **kwargs):
        if not Path(path).is_file():
            raise RuntimeError("Missing pinned Synchformer component: " + str(path))
    with patch.object(motionformer, "check_if_file_exists_else_download", require_local), \
            patch.object(ast_model, "check_if_file_exists_else_download", require_local), \
            patch.multiple(model_utils,
                        AutoModel=_local_hf(model_utils.AutoModel,
                                           "google/siglip2-base-patch16-512", root / "siglip"),
                        AutoTokenizer=_local_hf(model_utils.AutoTokenizer,
                                                "laion/larger_clap_general", root / "clap"),
                        ClapTextModelWithProjection=_local_hf(
                            model_utils.ClapTextModelWithProjection,
                            "laion/larger_clap_general", root / "clap")):
        return model_utils.load_model(str(root / "xl"), str(root / "xl" / "config_xl.yaml"),
                                      device, enable_offload=False, model_size="xl")


def _features(images, fps, prompt, model_dict, cfg):
    import torch
    from PIL import Image
    from hunyuanvideo_foley.utils.config_utils import AttributeDict
    from hunyuanvideo_foley.constants import FPS_VISUAL
    _, official = _imports()
    # Select individual frames before converting to u8; do not allocate
    # another full-size 4K float frame batch or round-trip through a codec.
    def rgb(i):
        return (images[i].detach().to("cpu").clamp(0, 1).mul(255)
                .round().to(torch.uint8))

    siglip = []
    ix = frame_indices(len(images), fps, FPS_VISUAL["siglip2"])
    for offset in range(0, len(ix), 4):
        samples = [model_dict.siglip2_preprocess(Image.fromarray(rgb(i).numpy()))
                   for i in ix[offset:offset + 4]]
        frames = torch.stack(samples).to(model_dict.device).unsqueeze(0)
        siglip.append(official.encode_video_with_siglip2(frames, model_dict, batch_size=4))
    sync = []
    ix = frame_indices(len(images), fps, FPS_VISUAL["synchformer"])
    # The official preprocessor receives RGB uint8 CHW; downsample each
    # individual selected frame before stacking. Core Syncformer unchanged.
    for i in ix:
        sync.append(model_dict.syncformer_preprocess(rgb(i).permute(2, 0, 1)))
    frames = torch.stack(sync).unsqueeze(0)
    visual = AttributeDict({
        "siglip2_feat": torch.cat(siglip, dim=1).to(model_dict.device),
        "syncformer_feat": official.encode_video_with_sync(frames, model_dict, batch_size=2),
    })
    encoded, _ = official.encode_text_feat([NEGATIVE, prompt], model_dict)
    length = cfg.model_config.model_kwargs.text_length
    text = AttributeDict({"text_feat": encoded[1:, :length],
                          "uncond_text_feat": encoded[:1, :length]})
    return visual, text


def fit_waveform(audio, rate, frame_count, fps):
    """Fail on failed/nonfinite/mistimed output, correct codec rounding only."""
    import torch
    frame_indices(frame_count, fps, 25)
    if rate != SAMPLE_RATE:
        raise ValueError("Unexpected Foley sample rate")
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    if audio.ndim != 2 or audio.shape[0] not in (1, 2) or not torch.isfinite(audio).all():
        raise ValueError("Invalid Foley waveform")
    wanted = round(frame_count / fps * rate)
    delta = wanted - audio.shape[-1]
    if abs(delta) > round(0.12 * rate):
        raise ValueError("Foley waveform duration mismatch")
    if delta > 0:
        audio = torch.nn.functional.pad(audio, (0, delta))
    return {"waveform": audio[..., :wanted].unsqueeze(0).float().cpu(), "sample_rate": rate}


class HunyuanFoleyFrames:
    CATEGORY = "audio/foley"
    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "generate"
    _engine = None

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "fps": ("FLOAT", {"default": 24.0, "min": 1, "max": 120}),
            "text_prompt": ("STRING", {"default": "Wind and leaves rustling, distant water.",
                                      "multiline": True}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2**32 - 1}),
            "expected_frames": ("INT", {"default": 124, "min": 24, "max": 1800}),
        }}

    def generate(self, images, fps, text_prompt, seed, expected_frames):
        import torch
        import folder_paths
        from comfy import model_management as mm
        if images.ndim != 4 or images.shape[-1] != 3 or len(images) < 1:
            raise ValueError("Expected a nonempty RGB IMAGE batch")
        if len(images) != expected_frames:
            raise ValueError(f"RelayVSR changed the expected frame count: {len(images)} != {expected_frames}")
        frame_indices(len(images), fps, 25)
        if not text_prompt.strip() or len(text_prompt) > 512:
            raise ValueError("Provide a 1–512 character environmental-sound prompt")
        device = mm.get_torch_device()
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Foley XL requires a CUDA BF16 device")
        model_utils, _ = _imports()
        root = Path(folder_paths.models_dir) / WEIGHT_ROOT
        validate_paths(root)
        # Foley models are outside Comfy's native residency manager.
        # Ask the manager to reclaim only what is necessary and retain a
        # CPU-side engine across jobs; never leave unmanaged GPU weights pinned.
        mm.free_memory(VRAM_RESERVE, device)
        mm.soft_empty_cache()
        if torch.cuda.mem_get_info(device)[0] < VRAM_RESERVE:
            raise RuntimeError("Insufficient free GPU memory for Foley XL stage")
        started = time.monotonic()
        with torch.inference_mode(), torch.random.fork_rng(devices=[device.index or 0]):
            torch.manual_seed(seed)
            try:
                if self.__class__._engine is None:
                    self.__class__._engine = load_official(root, device)
                model_dict, cfg = self.__class__._engine
                for name in MODELS:
                    getattr(model_dict, name).to(device)
                visual, text = _features(images, fps, text_prompt.strip(), model_dict, cfg)
                samples, rate = model_utils.denoise_process(
                    visual, text, len(images) / fps, model_dict, cfg,
                    guidance_scale=4.5, num_inference_steps=50)
                audio = fit_waveform(samples[0], rate, len(images), fps)
            finally:
                if self.__class__._engine is not None:
                    model_dict, _ = self.__class__._engine
                    for name in MODELS:
                        getattr(model_dict, name).to("cpu")
                mm.soft_empty_cache()
        print(f"FOLEY completed frames={len(images)} fps={fps} "
              f"seconds={time.monotonic() - started:.3f}", flush=True)
        return (audio,)


NODE_CLASS_MAPPINGS = {"HunyuanFoleyFrames": HunyuanFoleyFrames}
NODE_DISPLAY_NAME_MAPPINGS = {"HunyuanFoleyFrames": "HunyuanVideo-Foley XL (Frame Batch)"}
