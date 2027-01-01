"""Offline capture integrity, provenance, raw PBR and memory evidence checks."""
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from kandinsky3d_lane import def_replay as r
from kandinsky3d_lane.memory_probe import host_snapshot


def fixture():
    np=pytest.importorskip("numpy")
    trimesh=pytest.importorskip("trimesh")
    mesh=trimesh.creation.box()
    mesh.visual=trimesh.visual.texture.TextureVisuals(uv=np.zeros((len(mesh.vertices),2)))
    def normalization(m):
        return np.asarray(m.vertices,np.float32),np.asarray(m.vertex_normals,np.float32),{"fixture":True}
    projection=SimpleNamespace(blender_normalized_geometry=normalization)
    views=[np.full((4,4,5),.25,np.float32) for _ in range(6)]
    maps=[{"position":np.ones((4,4,3),np.float32),"depth":np.ones((4,4),np.float32),
           "cosine":np.ones((4,4),np.float32),"world_to_camera":np.ones((3,4),np.float64)} for _ in range(6)]
    return np,projection,mesh,views,maps


def test_capture_exact_raw_inputs_and_binding(tmp_path):
    np,projection,mesh,views,maps=fixture()
    d=tmp_path/"capture"
    rec=r.capture_inputs(d,projection,mesh,views,maps,8,view_weights=[1.]*6,kind="synthetic_fixture",source_device="cpu")
    reconstructed,v,m,loaded=r._load_inputs(d,projection)
    assert loaded==rec
    for original,replay in zip(views,v):
        assert original.dtype==replay.dtype and np.array_equal(original,replay)
    for original,replay in zip(maps,m):
        assert all(np.array_equal(original[k],replay[k]) and original[k].dtype==replay[k].dtype for k in original)
    baked=np.arange(8*8*5,dtype=np.uint8).reshape(8,8,5)
    observed=np.ones((8,8),dtype=bool)
    receipt=r.capture_outputs(d,baked,observed)
    raw,read=r._read_capture(d,"output")
    assert read==receipt and read["input_sha256"]==rec["sha256"]
    assert np.array_equal(raw["baked"],baked) and np.array_equal(raw["observed"],observed)
    with pytest.raises(FileExistsError):r.capture_outputs(d,baked,observed)
    with pytest.raises(FileExistsError):
        r.capture_inputs(d,projection,mesh,views,maps,8,view_weights=[1.]*6,kind="synthetic_fixture",source_device="cpu")
    # Alter a real byte, not only metadata; exact NPZ checksum must fail.
    p=d/"input.npz";body=bytearray(p.read_bytes());body[100]^=1;p.write_bytes(body)
    with pytest.raises((ValueError,RuntimeError)):r._load_inputs(d,projection)


def test_reject_missing_or_painted_over_prediction(tmp_path):
    np,projection,mesh,views,maps=fixture()
    for invalid in (views[:5],[x[...,:3] for x in views],[np.full_like(x,np.nan) for x in views]):
        with pytest.raises(ValueError):
            r.capture_inputs(tmp_path/"bad",projection,mesh,invalid,maps,8,view_weights=[1.]*6,
                             kind="synthetic_fixture",source_device="cpu")
    with pytest.raises(ValueError):r.capture_inputs(tmp_path/"bad",projection,mesh,views,maps,8,view_weights=[1.]*6,
                                                   kind="derived_from_glb",source_device="cpu")


def test_memory_cgroup_v1_v2_and_unknown(tmp_path):
    root=tmp_path/"cgroup";proc=tmp_path/"proc";root.mkdir();proc.mkdir()
    (proc/"status").write_text("VmRSS:\t123 kB\nVmHWM:\t456 kB\n")
    # Truly missing aggregate data is null, not filled from process RSS.
    r0=host_snapshot(root,proc)
    assert r0["cgroup_current_bytes"] is None and r0["cgroup_kernel_peak_bytes"] is None and r0["cgroup_source"] is None
    assert r0["process_rss_bytes"]==123*1024 and r0["process_kernel_hwm_bytes"]==456*1024
    (proc/"cgroup").write_text("9:memory:/modal\n")
    v1=root/"memory/modal";v1.mkdir(parents=True)
    for f,v in (("memory.usage_in_bytes","100"),("memory.max_usage_in_bytes","180"),("memory.limit_in_bytes","300")):
        (v1/f).write_text(v)
    r1=host_snapshot(root,proc)
    assert r1["cgroup_source"]=="v1-process" and r1["cgroup_current_bytes"]==100 and r1["cgroup_kernel_peak_bytes"]==180
    (proc/"cgroup").write_text("0::/task\n")
    v2=root/"task";v2.mkdir()
    for f,v in (("memory.current","110"),("memory.peak","220"),("memory.max","max")):
        (v2/f).write_text(v)
    r2=host_snapshot(root,proc)
    assert r2["cgroup_source"]=="v2-process" and r2["cgroup_current_bytes"]==110 and r2["cgroup_kernel_peak_bytes"]==220
    assert r2["cgroup_limit_bytes"] is None


def test_replay_raw_channel_compare_flags_mismatch():
    np=pytest.importorskip("numpy")
    base=np.zeros((8,8,5),np.uint8);other=base.copy();other[0,0,4]=7
    observed=np.ones((8,8),dtype=bool);o=observed.copy();o[0,0]=False
    compare=r._comparison(base,observed,other,o)
    assert compare["max_abs_per_channel"]==[0,0,0,0,7]
    assert compare["observed_mask_differences"]==1 and compare["different_values"]==1
