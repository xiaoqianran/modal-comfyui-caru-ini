"""Shared cache read contract from SGLang; no downloader or legacy migration."""
from pathlib import Path, PurePosixPath
import json
import time

from runtime.tasks.task_identity import intent_digest
from runtime.config.cache_inventory import file_inventory
from runtime.utils.files import read_json
from runtime.config.storage import shared_storage, SHARED_MOUNT

def cache_root(spec):
    return Path(cache_directory(spec))


def cache_directory(spec):
    """Container path, independent of the SDK host's operating system."""
    return spec.get("cache_directory", "/data/models/" + spec["service"])


def component_specs(spec):
    return {"model": {"model": spec["model"], "revision": spec["revision"],
                      **spec.get("cache", {})}, **spec.get("components", {})}


def checked_inventory(path, config):
    inventory = file_inventory(path)
    if not any(Path(name).suffix in {".safetensors", ".bin", ".pt", ".pth", ".basalt", ".gguf"} for name in inventory):
        raise RuntimeError(f"No model weights: {path}")
    for pattern in config.get("required_files", []):
        if not any(path.glob(pattern)):
            raise RuntimeError(f"Missing required model component: {pattern}")
    return inventory


def verify_cache(spec, root=None, *, phase=None, record=None):
    """Full file-name/size validation; optional timing never changes checks."""
    started = time.perf_counter()
    success = False
    try:
        result = _verify_cache_full(spec, root, record=record)
        success = True
        return result
    finally:
        if phase is not None:
            print(json.dumps({"event": "cache_verified", "service": spec["service"],
                              "phase": phase, "validation": "full_inventory",
                              "success": success,
                              "seconds": time.perf_counter() - started}), flush=True)


def _verify_cache_full(spec, root=None, *, record=None):
    root = Path(root) if root is not None else cache_root(spec)
    if record is None:
        marker = root / "model-ready.json"
        if not marker.is_file():
            raise RuntimeError("CPU cache missing; run download_model.py first")
        record = read_json(marker)
    if record.get("version") != 1 or record.get("cache_spec") != intent_digest(component_specs(spec)):
        raise RuntimeError("Model cache configuration mismatch; prepare it again on CPU")
    paths = {}
    for name, config in component_specs(spec).items():
        entry = record.get("components", {}).get(name, {})
        if shared_storage(spec):
            relative = entry.get("shared_path", "")
            shared = Path(SHARED_MOUNT)
            if not isinstance(relative, str) or not relative:
                raise RuntimeError("Invalid shared model path")
            rel_path = PurePosixPath(relative)
            path = shared / relative
            resolved = path.resolve()
            if (rel_path.is_absolute() or ".." in rel_path.parts
                    or rel_path.as_posix() != relative
                    or "\\" in relative or not resolved.is_relative_to(shared.resolve())
                    or resolved == shared.resolve() or "path" in entry):
                raise RuntimeError("Invalid shared model path")
        else:
            relative = entry.get("path", "")
            path = (root / relative).resolve()
            if (not relative or not path.is_relative_to(root.resolve()) or path == root.resolve()
                    or "shared_path" in entry):
                raise RuntimeError("Invalid model cache path")
        if checked_inventory(path, config) != entry.get("inventory"):
            raise RuntimeError(f"Model cache changed or incomplete: {name}")
        paths[name] = path
    return paths, intent_digest(record)
