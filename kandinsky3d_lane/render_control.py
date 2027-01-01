"""Fail-closed subprocess supervision for the pinned Blender bridge.

Only used in Linux workers / local Linux CPU fixtures. The upstream view order,
conditioning shaders and EXR reader remain upstream code.
"""
from collections import deque
from contextlib import contextmanager
import os
import re
from pathlib import Path
import signal
import subprocess
import tempfile
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch


def _group_signal(pid, sig):
    try:
        os.killpg(pid, sig)
        return True
    except ProcessLookupError:
        return False


def _terminate_group(process, grace=1.0):
    # The Blender leader and any subprocesses share a newly created session.
    # Reap the leader and kill the remaining group even if the leader exited.
    if _group_signal(process.pid, signal.SIGTERM):
        deadline = monotonic() + grace
        while monotonic() < deadline:
            process.poll()
            if not _group_signal(process.pid, 0):
                break
            sleep(.05)
        _group_signal(process.pid, signal.SIGKILL)
    process.wait(timeout=3)


def supervised_run(command, *, capture_output, text, timeout):
    """Upstream subprocess.run-compatible adapter with finite deadline & logs."""
    if os.name != "posix" or not capture_output or not text or not 0 < timeout <= 240:
        raise ValueError("Blender requires Linux, captured text, and a bounded timeout (<=240s)")
    tail = deque(maxlen=32)  # bounded diagnostic (~128 KiB)
    start = monotonic()
    with tempfile.TemporaryDirectory(prefix="kandi-blender-log-") as work:
        path = Path(work)/"blender.log"
        # A file rather than a PIPE avoids deadlock on noisy child processes.
        # Separate handles allow streaming output without blocking readline().
        with path.open("wb", buffering=0) as output, path.open("rb", buffering=0) as reader:
            process = subprocess.Popen(
                command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
                stdin=subprocess.DEVNULL,
            )
            print(f"KANDI_RENDER process_started pid={process.pid} deadline_s={timeout}", flush=True)
            last_phase, phase_at, partial = None, start, ""
            def drain():
                nonlocal last_phase,phase_at,partial
                # Drain bounded blocks, even for very long Blender lines.
                for _ in range(16):
                    block = reader.read(4096)
                    if not block:
                        return
                    message = block.decode("utf-8", errors="replace")
                    tail.append(message)
                    print(message, end="", flush=True)
                    chunks=(partial+message).split("\n")
                    partial=chunks.pop()[-4096:]
                    for line in chunks:
                        match=re.search(r"KANDI_RENDER stage=([a-z_]+)",line)
                        if match:
                            last_phase,phase_at=match.group(1),monotonic()
            try:
                while True:
                    drain()
                    if process.poll() is not None:
                        break
                    reason = None
                    if monotonic() - start >= timeout:
                        reason=f"overall deadline {timeout:g}s exceeded"
                    elif last_phase=="device_discovery" and monotonic()-phase_at>=30:
                        reason="CUDA device discovery exceeded 30s"
                    elif path.stat().st_size > (32 << 20):
                        reason="Blender diagnostic output exceeded 32 MiB"
                    if reason:
                        _terminate_group(process)
                        drain()
                        raise TimeoutError(
                            f"Blender {reason}; last stage={last_phase}; terminated process group {process.pid}; "
                            f"last output:\n{''.join(tail)[-8000:]}"
                        )
                    sleep(.1)
                drain()
                if _group_signal(process.pid, 0):
                    _terminate_group(process)
                    raise RuntimeError("Blender exited but left live subprocesses; terminated the group")
                result = subprocess.CompletedProcess(command, process.returncode,
                                                     stdout="".join(tail)[-8000:], stderr="")
                print(f"KANDI_RENDER process_exit code={result.returncode} wall_s={monotonic()-start:.3f}", flush=True)
                return result
            except BaseException:
                _terminate_group(process)
                raise


def validate_conditioning(result, resolution, *, fixture=False):
    """Reject missing/empty AOV signal, not just NaN or wrong shapes."""
    import numpy as np
    views,normals,positions=result
    if len(views)!=6 or len(normals)!=6 or len(positions)!=6:
        raise RuntimeError("expected six conditioning views")
    valid_views=0
    for index,(view,normal,position) in enumerate(zip(views,normals,positions)):
        expected=((normal,(resolution,resolution,3)),(position,(resolution,resolution,3)),
                  (view["position"],(resolution,resolution,3)),
                  (view["cosine"],(resolution,resolution)),(view["depth"],(resolution,resolution)),
                  (view["world_to_camera"],(3,4)))
        if any(x.shape!=shape or not np.isfinite(x).all() for x,shape in expected):
            raise RuntimeError(f"invalid conditioning passes at view {index}")
        hit=np.linalg.norm(position,axis=-1)>1e-5
        signal=bool(hit.any() and np.any(np.linalg.norm(normal[hit],axis=-1)>.1)
                    and np.any(np.abs(view["cosine"][hit])>1e-4))
        valid_views+=signal
        if fixture and not signal:
            raise RuntimeError(f"cube fixture has blank normal/cosine AOV at view {index}")
    if not valid_views:
        raise RuntimeError("all six normal/cosine AOVs are blank")
    return {"valid_aov_views":valid_views,"total_views":6}


@contextmanager
def guarded_renderer(bridge):
    from .stabilize_blender_bytecode import PATCH_LEVEL
    if getattr(bridge,"KANDI_RENDER_PATCH_LEVEL",None)!=PATCH_LEVEL:
        raise RuntimeError("Blender bridge runtime patch missing (possibly stale wheel bytecode)")
    # Patch only the imported upstream Blender module's subprocess binding,
    # not the process-wide subprocess module or unrelated workflow stages.
    adapter=SimpleNamespace(run=supervised_run, TimeoutExpired=subprocess.TimeoutExpired)
    with patch.object(bridge, "subprocess", adapter):
        yield
