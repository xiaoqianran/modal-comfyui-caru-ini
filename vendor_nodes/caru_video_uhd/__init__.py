"""Opt-in same-frame acceptance for NVIDIA CV-CUDA PillowResize vs. Comfy ImageScale."""
import json
import time

UHD_WHEEL = ("https://files.pythonhosted.org/packages/1d/eb/"
             "758cb2e9205c3c096d52ab0056fe5cb801f41d2a5c3a5540559070c125f2/"
             "cvcuda_cu13-0.20.0-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
             "#sha256=0adb51c30f79f8a4d3194e07ccd3b7907bf184ad1d7802564dc78d46090b75ef")


def crop_box(w, h, width, height):
    """Use ComfyUI's symmetric center crop and Python round (do not floor)."""
    if min(w, h, width, height) <= 0:
        raise ValueError("Dimensions must be positive")
    old, new = w / h, width / height
    x = round((w - w * (new / old)) / 2) if old > new else 0
    y = round((h - h * (old / new)) / 2) if old < new else 0
    if 2*x >= w or 2*y >= h:
        raise ValueError("Empty center crop")
    return x, y, w-x, h-y


class CaruUhdPillowAB:
    CATEGORY = "CARU/experiments"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "compare"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "width": ("INT", {"default": 3840}),
                             "height": ("INT", {"default": 2160})}}

    def compare(self, image, width, height):
        import cvcuda
        import numpy as np
        import torch
        from comfy import model_management, utils
        if image.ndim != 4 or not len(image) or image.shape[-1] != 3 or image.dtype != torch.float32:
            raise ValueError("A/B supports a nonempty float32 RGB IMAGE batch only")
        dev = model_management.get_torch_device()
        if dev.type != "cuda":
            raise RuntimeError("CV-CUDA candidate requires CUDA; refusing silent fallback")
        n, h, w, _ = image.shape
        x, y, right, bottom = crop_box(w, h, width, height)
        out = image.new_empty((n, height, width, 3))
        cpu_sec = gpu_sec = 0.0
        with torch.cuda.device(dev), torch.inference_mode():
            stream = torch.cuda.current_stream(dev)
            cvstream = cvcuda.as_stream(stream.cuda_stream)
            table = torch.from_numpy(np.arange(256, dtype=np.float32) / 255.0).to(image.device)
            for i in range(0, n, 2):  # bound transient GPU memory, not 124 UHD float frames at once
                batch = image[i:i+2]
                stream.synchronize()
                t = time.perf_counter()
                ref = utils.common_upscale(batch.movedim(-1, 1), width, height,
                                           "lanczos", "center").movedim(1, -1)
                stream.synchronize()
                cpu_sec += time.perf_counter() - t
                t = time.perf_counter()
                src = batch[:, y:bottom, x:right].to(dev).mul(255).clamp_(0, 255).to(torch.uint8).contiguous()
                # Match Pillow's RGB8 operation, including its horizontal/vertical pass rounding.
                result = cvcuda.pillowresize(cvcuda.as_tensor(src, "NHWC"),
                            (len(batch), height, width, 3), cvcuda.Format.RGB8,
                            cvcuda.Interp.LANCZOS, stream=cvstream)
                pixels = torch.as_tensor(result.cuda(), device=dev)
                # A fixed lookup encodes the same round-to-nearest float32 division as PIL/NumPy.
                # Do the normalization on the output device; avoid transferring 4x more bytes.
                norm = table[pixels.to(image.device).long()]
                out[i:i+len(batch)].copy_(norm)
                stream.synchronize()
                gpu_sec += time.perf_counter() - t
                if not torch.equal(norm, ref):
                    diff = (norm - ref).abs()
                    raise RuntimeError(f"UHD equality gate failed: frames {i}:{i+len(batch)}, "
                                       f"max float error {diff.max().item():.8g}; no output accepted")
        print("UHD_AB " + json.dumps({"frames": n, "size": [width,height], "crop": [x,y,right,bottom],
              "reference_chunked_s": cpu_sec, "candidate_chunked_s": gpu_sec, "equal": True,
              "gpu": torch.cuda.get_device_name(dev), "input_device": str(image.device)}), flush=True)
        return (out,)


NODE_CLASS_MAPPINGS = {"CaruUhdPillowAB": CaruUhdPillowAB}
