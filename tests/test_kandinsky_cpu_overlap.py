"""Offline architecture, artifact and cancellation regressions."""
import os
from pathlib import Path
from unittest.mock import patch
import json
import sys
import subprocess
from time import monotonic,sleep

import pytest

from kandinsky3d_lane import contracts as c
from kandinsky3d_lane import __main__ as cli
from kandinsky3d_lane.arch_adapter import sm89_build,sm89_renderer
from kandinsky3d_lane.cpu_stage import ExactDijkstra,write_stage,read_stage,pack_graph,unpack_graph,CpuStage

def test_l40s_plan_is_offline_and_distinct(monkeypatch,capsys):
    monkeypatch.setattr(cli,"cli",lambda *_:pytest.fail("Modal contacted"))
    assert cli.main(["plan","--gpu","L40S","--optimization","cpu-overlap"])==0
    plan=json.loads(capsys.readouterr().out)
    assert plan["expected_sm"]=="89" and plan["geometry_attention"]=="fa2"
    assert plan["compute_region"] is None and plan["retries"]==0 and plan["gpu_timeout_s"]==900
    assert c.plan("both")["gpu"]=="RTX-PRO-6000"
    assert c.plan("both")["optimization"]=="baseline"
    assert set(c.cache_keys("L40S")).isdisjoint(c.cache_keys("RTX-PRO-6000"))
    with pytest.raises(SystemExit):cli.main(["plan","--mode","geo","--optimization","cpu-overlap"])

@pytest.mark.parametrize("gpu,name,cap",[("L40S","NVIDIA L40S",(8,9)),("RTX-PRO-6000","NVIDIA RTX PRO 6000 Blackwell Server Edition",(12,0))])
def test_exact_gpu_identity(gpu,name,cap):
    c.validate_gpu(gpu,1,name,cap)
    for count,n,cc in ((2,name,cap),(1,"NVIDIA L4",cap),(1,name,(8,6))):
        with pytest.raises(RuntimeError): c.validate_gpu(gpu,count,n,cc)

def test_sm89_build_overlay_preserves_baseline():
    path=Path(__file__).resolve().parents[1]/"kandinsky3d_lane/build.sh"
    baseline=path.read_text("utf-8")
    candidate=sm89_build(baseline)
    assert "TORCH_CUDA_ARCH_LIST=8.9" in candidate and 'assert "sm89" in md.version' in candidate
    assert candidate.replace("TORCH_CUDA_ARCH_LIST=8.9","TORCH_CUDA_ARCH_LIST=12.0").replace('assert "sm89" in md.version','assert "sm120" in md.version')==baseline
    assert path.read_text("utf-8")==baseline
    with pytest.raises(RuntimeError):sm89_build(candidate)
    renderer='"RTX PRO 6000" in d.name\nExpected exactly one RTX PRO 6000 CUDA device'
    assert sm89_renderer(renderer)=='"L40S" in d.name\nExpected exactly one L40S CUDA device'
    with pytest.raises(RuntimeError):sm89_renderer("unrecognized upstream")

def test_dijkstra_exact_reuse_and_input_mismatch():
    np=pytest.importorskip("numpy")
    graph=[[(1,1.)],[(0,1.)]]
    seeds=np.array([True,False])
    calls=[]
    def original(g,s):
        calls.append((g,s))
        return np.array([0.,1.]),np.array([0,0])
    cached=ExactDijkstra(original)
    first=cached(graph,seeds);first[1][0]=99
    for _ in range(2):
        a,b=cached(graph,seeds.copy())
        assert np.array_equal(a,[0.,1.]) and np.array_equal(b,[0,0])
    assert len(calls)==1 and cached.hits==2
    with pytest.raises(RuntimeError):cached(graph,~seeds)

def test_private_npz_integrity_graph(tmp_path):
    np=pytest.importorskip("numpy")
    graph=[[(1,1.1234567891234),(2,4.)],[(0,1.1234567891234)],[]]
    packed=pack_graph(graph)
    receipt=write_stage(tmp_path,"test",packed,{"input":"fixture"})
    arrays,read=read_stage(tmp_path,"test")
    assert read==receipt and graph==unpack_graph(arrays)
    arrays["graph_neighbors"][0]=99
    with pytest.raises(ValueError):unpack_graph(arrays)
    path=tmp_path/"test.npz"
    with path.open("ab") as f:f.write(b"bad")
    with pytest.raises(RuntimeError):read_stage(tmp_path,"test")
    # No receipt means no published usable artifact.
    with pytest.raises(FileNotFoundError):read_stage(tmp_path,"not-published")

@pytest.mark.skipif(os.name!="posix",reason="Linux subprocess")
def test_cpu_process_failure_and_owned_cleanup(tmp_path,monkeypatch):
    np=pytest.importorskip("numpy")
    trimesh=pytest.importorskip("trimesh")
    original=subprocess.Popen
    def fail(cmd,**kw):
        return original([sys.executable,"-c","print('fixture failure',flush=True);raise SystemExit(7)"],**kw)
    monkeypatch.setattr(subprocess,"Popen",fail)
    with CpuStage(trimesh.creation.box(),32,{}) as stage:
        directory=stage.directory
        with pytest.raises(RuntimeError,match="fixture failure"):
            stage._wait("uv")
    assert not directory.exists()


@pytest.mark.skipif(os.name!="posix",reason="Linux process-group cleanup")
def test_cpu_stage_deadline_kills_children_and_preserves_other_process(tmp_path,monkeypatch):
    pytest.importorskip("numpy")
    trimesh=pytest.importorskip("trimesh")
    import kandinsky3d_lane.cpu_stage as stage_module
    original=subprocess.Popen
    childpid=tmp_path/"child.pid"
    survivor=original([sys.executable,"-c","import time;time.sleep(10)"],start_new_session=True)
    code=("import sys,time,pathlib,subprocess; "
          "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(10)']); "
          "pathlib.Path(sys.argv[1]).write_text(str(p.pid));time.sleep(10)")
    monkeypatch.setattr(stage_module,"UV_DEADLINE",1)
    monkeypatch.setattr(subprocess,"Popen",lambda cmd,**kw:original([sys.executable,"-c",code,str(childpid)],**kw))
    try:
        with CpuStage(trimesh.creation.box(),32,{}) as stage:
            with pytest.raises(TimeoutError):stage._wait("uv")
        assert survivor.poll() is None and childpid.exists()
        pid=int(childpid.read_text())
        deadline=monotonic()+2
        while monotonic()<deadline:
            try:
                if Path(f"/proc/{pid}/stat").read_text().split(") ",1)[1][0]=="Z": break
            except FileNotFoundError: break
            sleep(.05)
        else: pytest.fail("CPU stage descendant still running")
    finally:
        survivor.terminate();survivor.wait(timeout=3)
