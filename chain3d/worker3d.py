import atexit, signal
import json, os, sys, subprocess, time, shutil, uuid, urllib.request, urllib.error
from pathlib import Path
from contextlib import contextmanager

BASE=Path("/opt/chain")
REF=Path("/data/model-results/wangp-3d/market-resident-pid-gpu-1230/reference.png")
URL="http://127.0.0.1:8188/api/"

def request(endpoint, body=None):
    payload=json.dumps(body).encode() if body is not None else None
    try:
        with urllib.request.urlopen(urllib.request.Request(URL+endpoint,payload,{"Content-Type":"application/json"}),timeout=10) as r:
            return json.load(r)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read().decode()[:3000]) from exc

@contextmanager
def server(out, fingerprint):
    shutil.copyfile(BASE/"nodes.py","/opt/ComfyUI/custom_nodes/caru_chain.py")
    env=dict(os.environ,CHAIN_DIR=str(out),CHAIN_CACHE=json.dumps(fingerprint),CHAIN_PYTHON=sys.executable)
    env["TRITON_CACHE_DIR"]="/tmp/chain-triton"
    proc=subprocess.Popen(["/opt/graph/bin/python","main.py","--cpu","--cache-classic",
                           "--listen","127.0.0.1","--port","8188","--disable-auto-launch"],
                          cwd="/opt/ComfyUI",env=env,start_new_session=True)
    try:
        for _ in range(180):
            if proc.poll() is not None: raise RuntimeError("ComfyUI startup failed")
            try:
                request("system_stats")
                break
            except OSError: time.sleep(1)
        else: raise TimeoutError("ComfyUI")
        for name in ("CaruVecShape","CaruDirect11","CaruSupraTex","CaruInspect3D"):
            if name not in request("object_info/"+name): raise RuntimeError(name)
        yield proc
    finally:
        try: os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError: pass
        try: proc.wait(timeout=10)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()

def check(data=None):
    import wangp_runner as w
    with server("/tmp",None):
        print("COMFY_NODES_OK",flush=True)
    proof=w.preflight(REF.read_bytes() if data is None else data,"sprint3d","vecshape")
    return {k:proof[k] for k in ("status","input","fingerprint")}

def submit(graph):
    response=request("prompt",{"prompt":graph})
    pid=response["prompt_id"]
    print("PROMPT",pid,flush=True)
    for _ in range(800):
        result=request("history/"+pid).get(pid)
        if result:
            if result["status"]["status_str"]!="success": raise RuntimeError(str(result["status"])[-2200:])
            return pid,result["outputs"]
        time.sleep(1)
    raise TimeoutError(pid)

from contextlib import ExitStack
import hashlib, zipfile

_stack = ExitStack()
atexit.register(_stack.close)
_proc = _identity = None
ROOT = Path("/tmp/chain-jobs")
LOCAL = Path("/tmp/chain-triton")

def cache_path():
    driver=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader"])
    import triton, torch
    abi=f"{torch.__version__}-{triton.__version__}-{sys.version_info[:2]}".encode()
    return Path("/kernel-cache")/(hashlib.sha256(driver+abi).hexdigest()+".zip")

def restore_cache(path):
    LOCAL.mkdir(exist_ok=True)
    if path.is_file():
        try:
            with zipfile.ZipFile(path) as z:
                z.extractall(LOCAL)
                print("TRITON_RESTORE",len(z.namelist()),flush=True)
        except (OSError,zipfile.BadZipFile) as exc:
            shutil.rmtree(LOCAL,ignore_errors=True)
            LOCAL.mkdir(exist_ok=True)
            print("TRITON_CACHE_MISS",exc,flush=True)

def save_cache(path):
    import modal
    tmp=path.with_suffix(".partial-"+uuid.uuid4().hex)
    try:
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for f in LOCAL.rglob("*"):
                if f.is_file() and not f.is_symlink() and not f.name.endswith(".lock"):
                    z.write(f,f.relative_to(LOCAL))
        print("TRITON_SAVED",len(z.namelist()),tmp.stat().st_size,flush=True)
        tmp.replace(path)
        modal.Volume.from_name("comfy-chain3d-triton",version=2).commit()
    except Exception as exc:
        print("TRITON_SKIP",exc,flush=True)

def run(proof, data=None, staged=False):
    import wangp_runner as w
    global _proc, _identity
    data=REF.read_bytes() if data is None else data
    if proof["status"]!="passed" or proof["input"]!=w.check_image(data):
        raise RuntimeError("CPU proof mismatch")
    ROOT.mkdir(exist_ok=True)
    out=ROOT/uuid.uuid4().hex
    out.mkdir()
    try:
        (out/"reference.png").write_bytes(data)
        cold=_proc is None or _proc.poll() is not None or _identity!=proof["fingerprint"]
        if cold:
            _stack.close()
            path=cache_path()
            restore_cache(path)
            _proc=_stack.enter_context(server(ROOT,proof["fingerprint"]))
            _identity=proof["fingerprint"]
        result=collect(out,proof,staged)
        if cold: save_cache(path)
        return result
    except BaseException:
        _stack.close()
        _proc=None
        raise
    finally:
        shutil.rmtree(out,ignore_errors=True)

def collect(out,proof,staged):
    import modal, wangp_runner as w
    records=[]
    start=time.monotonic()
    graphs=("01_shape","02_direct","03_supra","merged") if staged else ("merged",)
    for name in graphs:
        graph=json.loads((BASE/(name+".json")).read_text())
        graph["1"]["inputs"]["image"]=out.name
        pid,outputs=submit(graph)
        print("GRAPH_OK",name,outputs,flush=True)
        records.append(dict(name=name,prompt=pid,outputs=outputs))
    elapsed=time.monotonic()-start
    info=w.inspect_glb(out/"result.glb",require_native_camera=False)
    dest=Path("/data/model-results/comfy-chain3d")/out.name
    dest.mkdir(parents=True)
    for file in ("result.glb","result.png","shape.json"):
        shutil.copyfile(out/file,dest/file)
    (dest/"report.json").write_text(json.dumps(dict(records=records,glb=info,proof=proof,seconds=elapsed),indent=2))
    modal.Volume.from_name("model-store",version=2).commit()
    return dict(folder=str(dest),glb=info,seconds=elapsed)
