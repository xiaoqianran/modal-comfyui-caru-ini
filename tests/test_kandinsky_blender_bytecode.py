"""Prevent a patched wheel source from running obsolete unchecked bytecode."""
import importlib.util
from pathlib import Path
import py_compile
from types import SimpleNamespace

import pytest

from kandinsky3d_lane.render_control import guarded_renderer
from kandinsky3d_lane.stabilize_blender_bytecode import refresh_bytecode


def _load(source):
    spec=importlib.util.spec_from_file_location("kandi_bytecode_fixture",source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unchecked_wheel_bytecode_regenerated(tmp_path):
    source=tmp_path/"bridge.py"
    source.write_text("VALUE='old'\n")
    cache=Path(py_compile.compile(str(source),doraise=True,
                    invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH))
    source.write_text("VALUE='new'\n")
    assert _load(source).VALUE=="old"  # Reproduce stale unchecked wheel pyc.
    refresh_bytecode(source)
    assert _load(source).VALUE=="new"
    assert int.from_bytes(cache.read_bytes()[4:8],"little")==3  # checked-hash


def test_missing_runtime_patch_fails_closed():
    with pytest.raises(RuntimeError,match="runtime patch missing"):
        with guarded_renderer(SimpleNamespace()):
            pytest.fail("accepted unpatched runtime bridge")
