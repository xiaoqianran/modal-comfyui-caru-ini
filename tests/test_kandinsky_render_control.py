"""Offline process supervision regression; no Blender or GPU required."""
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic,sleep

import pytest
from kandinsky3d_lane.render_control import supervised_run, validate_conditioning

pytestmark=pytest.mark.skipif(os.name!="posix",reason="Linux worker supervision")


def test_success_keeps_diagnostics(capsys):
    result=supervised_run([sys.executable,"-c","print('KANDI_RENDER stage=complete',flush=True)"],
                          capture_output=True,text=True,timeout=5)
    assert result.returncode==0
    assert "stage=complete" in result.stdout
    assert "process_exit code=0" in capsys.readouterr().out


def test_conditioning_rejects_finite_blank_aov():
    np=pytest.importorskip("numpy")
    p=np.ones((4,4,3),np.float32)
    n=np.ones_like(p)
    v={"position":p,"depth":np.ones((4,4),np.float32),"cosine":np.ones((4,4),np.float32),
       "world_to_camera":np.ones((3,4),np.float32)}
    assert validate_conditioning(([v]*6,[n]*6,[p]*6),4,fixture=True)["valid_aov_views"]==6
    for normal,cosine in ((np.zeros_like(n),v["cosine"]),(n,np.zeros((4,4),np.float32))):
        with pytest.raises(RuntimeError,match="blank"):
            validate_conditioning(([dict(v,cosine=cosine)]*6,[normal]*6,[p]*6),4,fixture=True)


def test_nonzero_exit(capsys):
    result=supervised_run([sys.executable,"-c","import sys;print('failed',flush=True);sys.exit(7)"],
                          capture_output=True,text=True,timeout=5)
    assert result.returncode==7 and "failed" in result.stdout


def test_timeout_stops_only_owned_process_tree(tmp_path,capsys):
    child_file=tmp_path/"child.pid"
    survivor=subprocess.Popen([sys.executable,"-c","import time;time.sleep(20)"],start_new_session=True)
    source=("import subprocess,sys,time,pathlib; "
            "c=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)']); "
            "pathlib.Path(sys.argv[1]).write_text(str(c.pid)); "
            "print('KANDI_RENDER stage=device_discovery',flush=True);time.sleep(20)")
    try:
        with pytest.raises(TimeoutError,match="last stage=device_discovery") as exc:
            supervised_run([sys.executable,"-c",source,str(child_file)],
                           capture_output=True,text=True,timeout=1)
        assert "terminated process group" in str(exc.value)
        assert survivor.poll() is None
        assert child_file.is_file()
        pid=int(child_file.read_text())
        deadline=monotonic()+2
        while monotonic()<deadline:
            state=Path(f"/proc/{pid}/stat")
            try:
                if state.read_text().split(") ",1)[1][0]=="Z":
                    break
            except FileNotFoundError:
                break
            sleep(.05)
        else:
            pytest.fail("descendant still running after timeout")
    finally:
        survivor.terminate()
        survivor.wait(timeout=3)
