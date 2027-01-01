"""Opt-in, fail-closed two-checkpoint residency for one Blackwell datacenter GPU."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

GIB = 1 << 30
LOAD_RESERVE = 24 * GIB
RUN_RESERVE = 16 * GIB
MIN_TOTAL = 170 * GIB


def validate_admission(total, free, name, count, bf16, required):
    if count != 1 or not bf16 or not any(x in name.split() for x in ("B200", "B300")):
        raise RuntimeError("Dual Ming residency requires one B200/B300 with BF16")
    if total < MIN_TOTAL or free < required:
        raise RuntimeError(f"Dual Ming residency admission refused: free={free/GIB:.2f} GiB "
                           f"total={total/GIB:.2f} GiB required={required/GIB:.2f} GiB")


def checkpoint_bytes(folder):
    weights = tuple(Path(folder).rglob("*.safetensors"))
    if not weights:
        raise RuntimeError(f"No pinned checkpoint weights at {folder}")
    return sum(path.stat().st_size for path in weights)


def cuda_admission(required):
    import torch
    count = torch.cuda.device_count()
    if count != 1:
        raise RuntimeError("Dual Ming residency requires exactly one visible GPU")
    free, total = torch.cuda.mem_get_info(0)
    if free < required:
        # Drop unused allocator cache, never evict model/module parameters.
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(0)
    validate_admission(total, free, torch.cuda.get_device_name(0), count,
                       torch.cuda.is_bf16_supported(), required)
    return {"free_bytes": free, "total_bytes": total,
            "allocated_bytes": torch.cuda.memory_allocated(0),
            "reserved_bytes": torch.cuda.memory_reserved(0),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)}


def inspect_model(value):
    """Check all registered parameters, material buffers and offload hooks.

    Author VAE and transformer are registered modules; the Diffusers pipeline
    must point to those same objects. Small non-parameter CPU bookkeeping
    buffers are reported, not confused with resident checkpoint weights.
    """
    api, profile, model, processor = value
    for name, module in model.named_modules():
        hook = getattr(module, "_hf_hook", None)
        hooks = getattr(hook, "hooks", (hook,)) if hook is not None else ()
        if any(getattr(item, "offload", False) for item in hooks):
            raise RuntimeError(f"Dual Ming residency refuses offload hook: {name}")
        device_map = getattr(module, "hf_device_map", None) or {}
        if any(str(device) not in {"0", "cuda:0", "cuda"} for device in device_map.values()):
            raise RuntimeError(f"Dual Ming residency refuses CPU/disk device map: {name}")
    weights = 0
    dtypes = {}
    count = 0
    storages = {}
    fingerprint = hashlib.sha256()
    for name, tensor in model.named_parameters():
        if str(tensor.device) != "cuda:0" or tensor.is_meta:
            raise RuntimeError(f"Dual Ming residency parameter not on CUDA:0: {name}")
        dtype = str(tensor.dtype)
        if dtype not in ("torch.bfloat16", "torch.float32"):
            raise RuntimeError(f"Unexpected precision for {name}: {dtype}")
        size = tensor.numel() * tensor.element_size()
        weights += size
        storage = tensor.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
        fingerprint.update(f"{name}:{tensor.data_ptr()}:{storage.data_ptr()}:{size}\n".encode())
        count += 1
        dtypes[dtype] = dtypes.get(dtype, 0) + size
    if count == 0 or weights == 0:
        raise RuntimeError("Dual Ming residency model has no parameters")
    buffer_bytes = {}
    for name, tensor in model.named_buffers():
        size = tensor.numel() * tensor.element_size()
        device = str(tensor.device)
        if tensor.is_meta or device not in ("cuda:0", "cpu"):
            raise RuntimeError(f"Invalid Ming buffer device at {name}: {device}")
        buffer_bytes[device] = buffer_bytes.get(device, 0) + size
    if buffer_bytes.get("cpu", 0) > 1 << 20:
        raise RuntimeError("Dual Ming residency has material CPU buffers")
    generator = model.diffusion_loss
    if generator.pipelines.vae is not generator.vae or generator.pipelines.transformer is not generator.train_model:
        raise RuntimeError("Ming pipeline is not using the checked resident modules")
    # A stable first parameter storage identity plus object identity suffices
    # to detect accidental replacement; recheck every parameter's placement.
    first = next(iter(model.parameters()))
    return {"model_id": id(model), "processor_id": id(processor),
            "first_parameter_ptr": first.data_ptr(), "cuda_parameters": count,
            "parameter_bytes": weights, "unique_parameter_storage_bytes": sum(storages.values()),
            "parameter_storage_fingerprint": fingerprint.hexdigest(), "parameter_dtypes": dtypes,
            "buffer_bytes": buffer_bytes}


class DualResidentModel:
    """Two independent author checkpoints, one serial inference lock upstream.

    Any failure poisons the cache for this process; no retry, automatic
    switching, fallback, offload, or silent reloading.
    """

    def __init__(self, loader, release, root, kinds, admission=cuda_admission,
                 inspector=inspect_model, weight_size=checkpoint_bytes, emit=None):
        self.loader = loader
        self.release = release
        self.root = Path(root)
        self.kinds = tuple(kinds)
        self.admission = admission
        self.inspector = inspector
        self.weight_size = weight_size
        self.emit = emit or (lambda value: print("Ming dual residency: " + json.dumps(value), flush=True))
        self.values = {}
        self.identities = {}
        self.failed = False
        self.load_counts = {kind: 0 for kind in kinds}

    def clear(self):
        self.values.clear()
        self.identities.clear()
        self.release()

    def poison(self):
        self.failed = True
        self.clear()

    def verify(self, kind, event):
        if self.failed:
            raise RuntimeError("Dual Ming residency poisoned; restart worker")
        current = {key: self.inspector(value) for key, value in self.values.items()}
        identity = lambda item: {key: value for key, value in item.items() if key != "buffer_bytes"}
        if {k: identity(v) for k,v in current.items()} != {k: identity(v) for k,v in self.identities.items()}:
            raise RuntimeError("Dual Ming residency placement/identity changed")
        memory = self.admission(RUN_RESERVE)
        self.emit({"event": event, "kind": kind, "models": current,
                   "load_counts": dict(self.load_counts), **memory})

    def get(self, kind):
        if self.failed:
            raise RuntimeError("Dual Ming residency poisoned; restart worker")
        if kind not in self.kinds:
            raise ValueError("Unknown Ming checkpoint")
        try:
            if kind not in self.values:
                if not self.values:
                    required = sum(self.weight_size(self.root / key) for key in self.kinds) + LOAD_RESERVE
                else:
                    required = self.weight_size(self.root / kind) + LOAD_RESERVE
                self.admission(required)
                value = self.loader(kind)
                self.values[kind] = value
                self.identities[kind] = self.inspector(value)
                self.load_counts[kind] += 1
            self.verify(kind, "before_generation")
            return self.values[kind]
        except BaseException:
            self.poison()
            raise
