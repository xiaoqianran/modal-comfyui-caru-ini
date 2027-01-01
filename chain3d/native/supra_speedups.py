"""Opt-in, per-sample exact SUPRA-Tex observation K/V reuse for pinned WanGP.

This is not the Sprint student, a generic attention cache, or a CUDA graph.
Only the static observation stream is reused; the ordinary noisy material
tokens still run all native projections and all Euler steps.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import functools
import hashlib
import json
from pathlib import Path
import threading
import time
import weakref

GIB = 1024**3
MAX_CACHE_BYTES = 8 * GIB
RESERVE_BYTES = 16 * GIB
FREE_FRACTION = 0.25
SOURCE_HASHES = {
    "models/supratex/completion.py": "bac5b9b20a34bae24ea0de0d079a7cd17a9f9c109b5468df481c0d329f8118cf",
    "shared/attention_kit.py": "3212a41e8c2458d02f69c6e1b1072d05e69d79891963968d094558db58ec56e7",
}
_INSTALL_LOCK = threading.Lock()


def verify_source(root):
    """CPU-safe exact source gate; no import of native CUDA modules."""
    root = Path(root)
    for name, expected in SOURCE_HASHES.items():
        content = (root / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != expected:
            raise RuntimeError(f"Unreviewed WanGP source for static K/V cache: {name}")
    return dict(SOURCE_HASHES)


def _verify_source(completion):
    return verify_source(Path(completion.__file__).resolve().parents[2])


def validate_preflight(receipt, enabled):
    if receipt.get("supra_static_kv_enabled", False) is not enabled:
        raise RuntimeError("CPU preflight SUPRA static K/V flag mismatch")
    if enabled and receipt.get("supra_static_kv_source") != SOURCE_HASHES:
        raise RuntimeError("CPU preflight SUPRA static K/V source mismatch")


def _version(tensor):
    try:
        return tensor._version
    except RuntimeError:
        # Inference tensors do not maintain version counters. The prepared
        # observation stream is read-only in the exact pinned source.
        return None


def _signature(tensor):
    return (
        id(tensor), _version(tensor), tensor.data_ptr(), str(tensor.device),
        tensor.dtype, tuple(tensor.shape), tuple(tensor.stride()),
        tensor.storage_offset(),
    )


def _weights(block, stats=None):
    # Include every registered parameter/buffer, not just the currently
    # known K/V projections. Unknown versions fail closed; MMGP changing
    # tensor identity, dtype, address, device or version invalidates reuse.
    refs, signatures = [], []
    for tensor in list(block.parameters()) + list(block.buffers()):
        try:
            signature = _signature(tensor)
            ref = weakref.ref(tensor)
        except (RuntimeError, TypeError, AttributeError):
            if stats is not None:
                stats["weight_signature_unavailable"] += 1
            return None
        if signature[1] is None:
            if stats is not None:
                stats["weight_version_unavailable"] += 1
            return None
        refs.append(ref)
        signatures.append(signature)
    return tuple(refs), tuple(signatures)


def _same_weights(old, new):
    return old[1] == new[1] and all(
        a() is not None and a() is b()
        for a, b in zip(old[0], new[0])
    )


def _value_bytes(value):
    # Account for whole storages (conservative even if views overlap).
    unique = {}
    for tensor in value:
        storage = tensor.untyped_storage()
        unique[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
    return sum(unique.values())


@dataclass
class _Entry:
    weights: tuple
    inputs: tuple
    execution: tuple
    outputs: tuple
    value: tuple
    nbytes: int


class _Cache:
    def __init__(self, prepared, torch, memory_info, max_bytes, reserve, fraction, cpu_test):
        self.torch = torch
        self.inputs = tuple(prepared[key] for key in ("o", "mod_o", "rope_o"))
        self.input_signatures = tuple(_signature(t) for t in self.inputs)
        self.device = self.inputs[0].device
        self.memory_info = memory_info
        self.reserve = reserve
        self.entries = {}
        self.disabled_blocks = set()
        self.disabled = self.device.type != "cuda" and not cpu_test
        free = None
        if not self.disabled and self.device.type == "cuda":
            try:
                free = memory_info(self.device)[0]
            except RuntimeError:
                self.disabled = True
        budget = 0 if self.disabled else max_bytes
        if free is not None:
            budget = min(budget, int(free * fraction), max(0, free - reserve))
        self.stats = {
            "backend": "native-static-observation-kv", "device": str(self.device),
            "budget_bytes": budget, "free_vram_start_bytes": free,
            "free_vram_min_bytes": free, "peak_bytes": 0, "bytes": 0,
            "hits": 0, "misses": 0, "bypasses": 0, "budget_skips": 0,
            "invalidations": 0, "headroom_evictions": 0,
            "weight_signature_unavailable": 0, "weight_version_unavailable": 0,
            "result_guard_failed": 0, "weights_changed_during_projection": 0,
            "projection_host_seconds": 0.0, "lookup_host_seconds": 0.0,
            "inference_input_versions_unavailable": sum(s[1] is None for s in self.input_signatures),
        }

    def _free(self):
        if self.device.type != "cuda":
            return None
        try:
            free = self.memory_info(self.device)[0]
        except RuntimeError:
            # If free-memory telemetry becomes unavailable, stop retaining.
            return 0
        previous = self.stats["free_vram_min_bytes"]
        self.stats["free_vram_min_bytes"] = free if previous is None else min(previous, free)
        return free

    def _drop(self, key):
        entry = self.entries.pop(key, None)
        if entry is not None:
            self.stats["bytes"] -= entry.nbytes

    def clear(self):
        self.entries.clear()
        self.stats["bytes"] = 0

    def _native(self, original, block, args):
        start = time.perf_counter()
        try:
            return original(block, *args)
        finally:
            self.stats["projection_host_seconds"] += time.perf_counter() - start

    def get(self, original, block, *args):
        start = time.perf_counter()
        key = id(block)
        same_inputs = (
            len(args) == len(self.inputs)
            and all(a is b for a, b in zip(args, self.inputs))
            and tuple(_signature(t) for t in args) == self.input_signatures
        )
        # A callback or source change must not accidentally reuse a different
        # prepared condition. Disable the complete scope on input mutation.
        if not same_inputs:
            self.stats["invalidations"] += 1
            self.clear()
            self.disabled = True
        calls = self.stats["hits"] + self.stats["misses"] + self.stats["bypasses"]
        if not self.disabled and calls % 32 == 0:
            free = self._free()
            if free is not None and free < self.reserve:
                self.stats["headroom_evictions"] += 1
                self.clear()
                self.disabled = True
        if self.disabled or key in self.disabled_blocks or block.training or self.torch.is_grad_enabled():
            self._drop(key)
            self.stats["bypasses"] += 1
            self.stats["lookup_host_seconds"] += time.perf_counter() - start
            return self._native(original, block, args)

        if self.stats["budget_bytes"] == 0:
            self.stats["budget_skips"] += 1
            self.stats["bypasses"] += 1
            self.stats["lookup_host_seconds"] += time.perf_counter() - start
            return self._native(original, block, args)

        weights = _weights(block, self.stats)
        execution = (
            self.torch.is_inference_mode_enabled(),
            self.torch.is_autocast_enabled(self.device.type),
            self.torch.get_autocast_dtype(self.device.type),
        )
        entry = self.entries.get(key)
        if entry is not None:
            if (
                weights is not None and _same_weights(entry.weights, weights)
                and entry.inputs == self.input_signatures
                and entry.execution == execution
                and tuple(_signature(t) for t in entry.value) == entry.outputs
            ):
                self.stats["hits"] += 1
                self.stats["lookup_host_seconds"] += time.perf_counter() - start
                return entry.value
            self.stats["invalidations"] += 1
            self._drop(key)
            del entry
            # Do not repeatedly cache an MMGP-swapped block in this sample.
            self.disabled_blocks.add(key)
        self.stats["misses"] += 1
        self.stats["lookup_host_seconds"] += time.perf_counter() - start
        result = self._native(original, block, args)
        if weights is None or key in self.disabled_blocks:
            self.disabled_blocks.add(key)
            return result
        # Native observation_kv returns two read-only BF16 tensors. Explicit
        # dtype/device/shape guards prevent unrelated paths being cached.
        if (
            not isinstance(result, tuple) or len(result) != 2
            or not all(t.device == self.device and t.dtype == self.torch.bfloat16 and t.ndim == 4 for t in result)
            or result[0].shape != result[1].shape
            or result[0].shape[0] != 1 or result[0].shape[1] != len(self.inputs[0])
        ):
            self.stats["result_guard_failed"] += 1
            self.disabled_blocks.add(key)
            return result
        after = _weights(block, self.stats)
        if after is None or not _same_weights(weights, after):
            self.stats["weights_changed_during_projection"] += 1
            self.stats["invalidations"] += 1
            self.disabled_blocks.add(key)
            return result
        size = _value_bytes(result)
        if self.stats["bytes"] + size > self.stats["budget_bytes"]:
            self.stats["budget_skips"] += 1
            return result
        free = self._free()
        if free is not None and free < self.reserve:
            self.stats["budget_skips"] += 1
            return result
        self.entries[key] = _Entry(
            after, self.input_signatures, execution, tuple(_signature(t) for t in result), result, size
        )
        self.stats["bytes"] += size
        self.stats["peak_bytes"] = max(self.stats["peak_bytes"], self.stats["bytes"])
        return result


@contextmanager
def _install(completion, receipt, torch, memory_info, *, max_bytes, reserve, fraction, cpu_test=False):
    if not (isinstance(max_bytes, int) and 0 <= max_bytes <= MAX_CACHE_BYTES):
        raise ValueError("max_bytes must be between zero and 8 GiB")
    if not (isinstance(reserve, int) and reserve >= 0 and 0 < fraction <= 0.25):
        raise ValueError("Invalid free-memory safety budget")
    if not _INSTALL_LOCK.acquire(blocking=False):
        raise RuntimeError("Static observation K/V adapter already installed")
    active = ContextVar("supratex_observation_cache", default=None)
    try:
        old_sample, old_kv = completion.sample, completion.Block.observation_kv
    except BaseException:
        _INSTALL_LOCK.release()
        raise

    @functools.wraps(old_kv)
    def cached_kv(block, *args):
        scope = active.get()
        return old_kv(block, *args) if scope is None else scope.get(old_kv, block, *args)

    @functools.wraps(old_sample)
    def sample(model, noise, shape, prepared, *args, **kwargs):
        if model.training or torch.is_grad_enabled():
            receipt.setdefault("supra_static_kv", []).append({
                "backend": "native-eager", "reason": "training-or-grad-enabled",
                "hits": 0, "misses": 0, "bypasses": 0, "hit_rate": 0.0,
                "bytes": 0, "budget_bytes": 0, "peak_bytes": 0,
            })
            return old_sample(model, noise, shape, prepared, *args, **kwargs)
        scope = _Cache(prepared, torch, memory_info, max_bytes, reserve, fraction, cpu_test)
        token = active.set(scope)
        begin = time.perf_counter()
        try:
            return old_sample(model, noise, shape, prepared, *args, **kwargs)
        finally:
            scope.stats["sample_host_seconds"] = time.perf_counter() - begin
            scope.clear()
            active.reset(token)
            stats = dict(scope.stats)
            queries = stats["hits"] + stats["misses"] + stats["bypasses"]
            stats["hit_rate"] = stats["hits"] / queries if queries else 0.0
            receipt.setdefault("supra_static_kv", []).append(stats)
            print("SUPRA_STATIC_KV " + json.dumps(stats), flush=True)

    try:
        completion.sample = sample
        completion.Block.observation_kv = cached_kv
        yield
    finally:
        completion.sample = old_sample
        completion.Block.observation_kv = old_kv
        _INSTALL_LOCK.release()


def static_observation_kv(completion, receipt, *, max_bytes=MAX_CACHE_BYTES,
                          reserve=RESERVE_BYTES, fraction=FREE_FRACTION):
    """Explicit opt-in context around a WanGP job, with independent sample scopes.

    This performs no GPU allocation during installation; the live free-memory
    budget is measured only when the native sampler starts. No model, sampler,
    geometry, texture resolution, or numerical precision is changed.
    """
    _verify_source(completion)
    import torch
    return _install(completion, receipt, torch, torch.cuda.mem_get_info,
                    max_bytes=max_bytes, reserve=reserve, fraction=fraction)
