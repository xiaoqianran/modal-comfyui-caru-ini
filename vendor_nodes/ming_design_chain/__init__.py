"""ComfyUI nodes using the pinned upstream Ming 0.2 BF16 inference path.

The original checkpoints differ; a single active-model cache intentionally
evicts the previous stage before loading the next. No cross-model weight sharing
is assumed, and no checkpoint is downloaded during a graph execution.
"""
from __future__ import annotations

import gc
import importlib
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

# Both names refer to the original full-precision inclusionAI packages.
MODEL_ROOT = Path("/root/comfy/ComfyUI/models/ming-image")
UPSTREAM_ROOT = Path("/opt/ming-image")
DESIGN = "0.2-design"
LAYER = "0.2-design-layer"
_LOCK = threading.RLock()


def _load_upstream():
    """Resolve exactly the checked-out author source, not another 'infer' module."""
    root = UPSTREAM_ROOT.resolve()
    if not (root / "infer.py").is_file():
        raise RuntimeError("Pinned inclusionAI Ming-Image source not installed")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    for name in ("infer", "inference_profile", "modeling_bailingmm2",
                 "processing_bailingmm2", "diffusion"):
        module = sys.modules.get(name)
        if module is not None and not Path(module.__file__).resolve().is_relative_to(root):
            raise RuntimeError(f"Conflicting Python module: {name}")
    return importlib.import_module("infer")


def _load_checkpoint(kind):
    import torch
    import comfy.model_management as mm

    if kind not in (DESIGN, LAYER):
        raise ValueError("unknown Ming checkpoint")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Ming quality chain requires one BF16 CUDA GPU")
    folder = MODEL_ROOT / kind
    if not (folder / "config.json").is_file():
        raise RuntimeError(f"Pinned Ming checkpoint not cached: {folder}")
    # Release other Comfy model patchers before invoking the author engine.
    mm.unload_all_models()
    mm.soft_empty_cache()
    api = _load_upstream()
    profile = api.load_checkpoint_capabilities(folder)
    args = SimpleNamespace(
        processor=None, dtype="bfloat16", attn_implementation="eager",
        device="cuda:0", device_map="balanced", num_gpus=1,
    )
    started = time.monotonic()
    model, processor = api.load_model_and_processor(folder, args)
    model.eval()
    print(f"Ming {kind}: BF16 model loaded in {time.monotonic()-started:.3f}s",
          flush=True)
    return api, profile, model, processor


def _release_cuda():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


class SingleActiveModel:
    """Cache repeated stage calls but never own both checkpoints at once."""

    def __init__(self, loader, release):
        self.loader = loader
        self.release = release
        self.kind = None
        self.value = None

    def clear(self):
        self.kind = None
        self.value = None
        self.release()

    def get(self, kind):
        if self.kind == kind and self.value is not None:
            return self.value
        if self.value is not None:
            self.clear()
        try:
            self.value = self.loader(kind)
        except BaseException:
            # Don't retain a partially loaded model or mark a failed load warm.
            self.kind = None
            self.value = None
            raise
        self.kind = kind
        return self.value


from .residency import DualResidentModel

# Explicit process-wide opt-in. No automatic GPU-dependent default change.
_MODE = os.environ.get("MING_RESIDENCY", "single")
if _MODE == "dual":
    _CACHE = DualResidentModel(_load_checkpoint, _release_cuda, MODEL_ROOT, (DESIGN, LAYER))
elif _MODE == "single":
    _CACHE = SingleActiveModel(_load_checkpoint, _release_cuda)
else:
    raise RuntimeError(f"Unknown MING_RESIDENCY: {_MODE}")


def clear_model_cache():
    with _LOCK:
        _CACHE.clear()


def _validate_design(prompt, width, height):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Ming Design prompt must not be empty")
    if width not in range(512, 2561, 32) or height not in range(512, 2561, 32):
        raise ValueError("Ming Design dimensions must be 512..2560, multiples of 32")
    if not 1 / 4 <= width / height <= 4 or width * height > 2048 * 2048:
        raise ValueError("Ming Design canvas must fit the native 2K area and aspect range")


def _layer_prompt(api, specification, count):
    if type(count) is not int or not 2 <= count <= 8:
        raise ValueError("Ming Layer requires 2..8 ordered layers")
    if not isinstance(specification, str):
        raise ValueError("Ming layer specification must be text")
    if not specification.strip():
        return f"Decompose this image into {count} layers."
    # Require an explicit count in a custom specification; avoid the author's
    # parser's default-5 fallback or conflicting layer count instructions.
    import re
    declared = re.findall(r"decompose this image into\s+(\d+)\s+layers?|^\s*number of layers:\s*(\d+)\s*$",
                          specification, flags=re.I | re.M)
    if not declared or any(int(a or b) != count for a, b in declared):
        raise ValueError("Layer specification must explicitly declare the matching layer count")
    if api.parse_num_layers(specification) != count:
        raise ValueError("Layer specification does not match the upstream count")
    return specification


def _native_layer_size(reference_size, process_ratio):
    """The author's output is aspect-preserving on the 1024 working bucket.

    process_ratio returns (closest_size, resize_size), both in H,W order.
    The official model applies resize_size to all generated layers; it does
    not restore the source's absolute pixel dimensions.
    """
    width, height = reference_size
    _, (output_height, output_width) = process_ratio(
        ori_h=height, ori_w=width, highres=1024,
    )
    return int(output_width), int(output_height)

def _ordered_layers(images, count, size):
    """Author output index 0 is reconstructed composite, not layer 1."""
    if not isinstance(images, (list, tuple)) or len(images) != count + 1:
        raise RuntimeError(f"Ming Layer must return composite + exactly {count} layers")
    ordered = images[1:]
    if any(image.mode != "RGBA" or image.size != size for image in ordered):
        actual = [(image.mode, image.size) for image in ordered]
        raise RuntimeError(
            f"Expected {count} RGBA layers at author-native {size}, got {actual}; "
            "refuse to fabricate alpha or resize output"
        )
    return ordered


def _to_image_batch(images):
    import numpy as np
    import torch
    # IMAGE is NHWC float in [0,1]. Keep all four channels, including alpha.
    rgba = np.stack([np.asarray(image, dtype=np.uint8) for image in images])
    return torch.from_numpy(rgba.astype(np.float32) / 255.0)


def _from_image_batch(image, mask=None):
    import numpy as np
    from PIL import Image
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] not in (3, 4):
        raise ValueError("Ming Layer accepts one RGB or RGBA image")
    pixels = image[0].detach().float().cpu().numpy()
    if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1:
        raise ValueError("Ming Layer input must be finite [0,1] pixels")
    # Preserve byte values across Comfy tensor -> temporary PNG boundary.
    data = np.rint(pixels * 255).astype(np.uint8)
    if mask is not None:
        # Native LoadImage emits RGB plus inverse-alpha MASK; plain RGB often
        # has a synthetic 64x64 zero mask. Never drop real transparency.
        if data.shape[-1] != 3:
            raise ValueError("RGBA input must not also provide a separate alpha mask")
        inverse = mask.detach().float().cpu().numpy()
        if inverse.ndim != 3 or inverse.shape[0] != 1 or not np.isfinite(inverse).all() or inverse.min() < 0 or inverse.max() > 1:
            raise ValueError("Invalid LoadImage inverse-alpha MASK")
        if inverse.shape[1:] != data.shape[:2]:
            if not np.any(inverse):
                inverse = np.zeros((1, *data.shape[:2]), dtype=np.float32)
            else:
                raise ValueError("Ming input mask dimensions do not match image")
        alpha = np.rint((1-inverse[0])*255).astype(np.uint8)
        data = np.concatenate((data, alpha[..., None]), axis=-1)
    return Image.fromarray(data).convert("RGBA")


def _run(kind, **kwargs):
    # Serialize both independent author engines; no parallel generation that
    # could exceed the admission headroom or race a scheduler.
    with _LOCK:
        try:
            result = _run_impl(kind, **kwargs)
            if isinstance(_CACHE, DualResidentModel):
                _CACHE.verify(kind, "after_generation")
            return result
        except BaseException:
            if isinstance(_CACHE, DualResidentModel) and not _CACHE.failed:
                _CACHE.poison()
            raise


def _run_impl(kind, *, prompt, seed, width=None, height=None, reference=None, layers=1):
    import torch

    task = "text-to-image" if kind == DESIGN else "layer-decompose"
    with _LOCK, torch.inference_mode():
        api, profile, model, processor = _CACHE.get(kind)
        profile.validate_task(task, has_reference_image=reference is not None,
                              num_layers=layers)
        sampling = profile.resolve_sampling_parameters(steps=12, cfg=1.0 if kind == DESIGN else 2.0)
        started = time.monotonic()
        # Author processor expects an image filename. Use a lossless local
        # temporary PNG only: no HTTP upload or cross-container delivery.
        with tempfile.TemporaryDirectory(prefix="ming-ref-") as tmp:
            input_path = None
            if reference is not None:
                input_path = Path(tmp) / "reference.png"
                reference.save(input_path, format="PNG")
                prompt = _layer_prompt(api, prompt, layers)
            elif kind == LAYER:
                raise ValueError("Ming Layer requires a reference image")
            images = api.run_generation(
                model, processor, profile, task=task, prompt=prompt,
                input_image=input_path, resolution=1024 if kind == LAYER else 2048,
                width=width, height=height, sampling=sampling, seed=seed,
                num_layers=layers, dtype=torch.bfloat16,
            )
        if kind == LAYER:
            ratio = importlib.import_module("bailingmm_utils").process_ratio
            native_size = _native_layer_size(reference.size, ratio)
            print(f"Ming Layer: source={reference.size}, author-native output={native_size}, "
                  f"raw output modes/sizes={[(im.mode, im.size) for im in images]}", flush=True)
            images = _ordered_layers(images, layers, native_size)
        elif len(images) != 1 or images[0].size != (width, height) or images[0].mode not in ("RGB", "RGBA"):
            raise RuntimeError("Unexpected Ming Design image count, dimensions or mode")
        print(f"Ming {kind}: generation {time.monotonic()-started:.3f}s; "
              f"outputs={len(images)} size={images[0].size} mode={images[0].mode}", flush=True)
        return _to_image_batch(images)


class Ming02DesignBF16:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "width": ("INT", {"default": 2048, "min": 512, "max": 2560, "step": 32}),
            "height": ("INT", {"default": 2048, "min": 512, "max": 2560, "step": 32}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2**64-1}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("design",)
    FUNCTION = "generate"
    CATEGORY = "Ming / Design 0.2"

    def generate(self, prompt, width, height, seed):
        _validate_design(prompt, width, height)
        return (_run(DESIGN, prompt=prompt, seed=seed, width=width, height=height),)


class Ming02DesignLayerBF16:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "num_layers": ("INT", {"default": 4, "min": 2, "max": 8}),
            "specification": ("STRING", {"multiline": True, "default": ""}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2**64-1}),
        }, "optional": {"mask": ("MASK",)}}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("ordered_rgba_layers",)
    FUNCTION = "decompose"
    CATEGORY = "Ming / Design 0.2"

    def decompose(self, image, num_layers, specification, seed, mask=None):
        reference = _from_image_batch(image, mask)
        if not 1/4 <= reference.width/reference.height <= 4:
            raise ValueError("Layer input aspect ratio must be 1:4..4:1")
        if reference.width * reference.height > 2048 * 2048:
            raise ValueError("Layer input exceeds the 2K canvas area; use a smaller source")
        # Validate before the GPU loader is reached.
        specification = _layer_prompt(_load_upstream(), specification, num_layers)
        return (_run(LAYER, prompt=specification, seed=seed, reference=reference, layers=num_layers),)


class Ming02DesignPairReady:
    """Dependency barrier only. No stack, clone, resample, or GPU allocation."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"first": ("IMAGE",), "second": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("first", "second")
    FUNCTION = "ready"
    CATEGORY = "Ming / Design 0.2"

    def ready(self, first, second):
        return first, second


NODE_CLASS_MAPPINGS = {
    "Ming02DesignPairReady": Ming02DesignPairReady,
    "Ming02DesignBF16": Ming02DesignBF16,
    "Ming02DesignLayerBF16": Ming02DesignLayerBF16,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Ming02DesignBF16": "Ming 0.2 Design (BF16, original)",
    "Ming02DesignLayerBF16": "Ming 0.2 Design-Layer (BF16, ordered RGBA)",
}
