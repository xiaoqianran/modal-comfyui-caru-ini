"""Finalize patched wheel code in a separate, cheap image layer.

Modal can restore unchecked-hash .pyc files installed by pip. Rewriting only
the .py source is insufficient when an unchecked cache remains.
"""
import importlib.util
from pathlib import Path
import py_compile
import sys

PATCH_LEVEL = "kandi-blender-53-exr-checked-v1"


def refresh_bytecode(path):
    path=Path(path)
    cache=Path(importlib.util.cache_from_source(str(path)))
    for stale in cache.parent.glob(path.stem+".*.pyc"):
        stale.unlink()
    py_compile.compile(str(path),doraise=True,
                       invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)


def stabilize_bridge(path):
    path=Path(path)
    source=path.read_text(encoding="utf-8")
    old='    if channels == ("X", "Y", "Z") and not set(channels) <= set(available) and {"R","G","B"} <= set(available):'
    if source.count(old)!=1 or '        channels = ("R","G","B")' not in source:
        raise RuntimeError("pinned position EXR compatibility patch missing")
    source=source.replace(old,old.replace("if channels ==","if tuple(channels) =="),1)
    marker="\ndef _read_exr_channels("
    if source.count(marker)!=1:
        raise RuntimeError("pinned Blender bridge entry changed")
    source=source.replace(marker,f"\nKANDI_RENDER_PATCH_LEVEL = {PATCH_LEVEL!r}\n"+marker,1)
    path.write_text(source,encoding="utf-8")
    refresh_bytecode(path)


if __name__=="__main__":
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path(
        importlib.util.find_spec("kandinsky3d").origin).parent/"rendering/blender.py"
    stabilize_bridge(path)
    print(f"Kandinsky Blender bridge checked-source cache regenerated ({PATCH_LEVEL})",flush=True)
