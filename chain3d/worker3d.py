import atexit, signal
import json, os, sys, subprocess, time, shutil, uuid, urllib.request, urllib.error
from pathlib import Path
from contextlib import contextmanager

BASE=Path("/opt/chain")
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

def require_reference(data):
    if not isinstance(data, bytes) or not data:
        raise ValueError("Explicit nonempty RGBA PNG reference bytes required")

def check(data):
    require_reference(data)
    import wangp_runner as w
    w.check_image(data)
    with server("/tmp",None):
        print("COMFY_NODES_OK",flush=True)
    proof=w.preflight(data,"sprint3d","vecshape")
    return {**{k:proof[k] for k in ("status","input","fingerprint")},
            "source_sha":os.environ["CHAIN_SOURCE_SHA"],
            "comfy_source":os.environ["CHAIN_COMFY_SOURCE"]}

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
    driver=subprocess.check_output(["nvidia-smi","--query-gpu=name,compute_cap,driver_version","--format=csv,noheader,nounits"],text=True).strip().splitlines()
    if len(driver)!=1:
        raise RuntimeError("Expected one physical GPU")
    name, capability, version=[part.strip() for part in driver[0].split(",")]
    if "RTX PRO 6000" not in name or capability!="12.0":
        raise RuntimeError("Expected RTX PRO6000 SM120")
    import triton, torch
    abi=dict(torch=torch.__version__,triton=triton.__version__,python=list(sys.version_info[:2]),
             driver=version,gpu=name,capability=capability,runtime=os.environ["CHAIN_SOURCE_SHA"],
             graph=os.environ["CHAIN_COMFY_SOURCE"],packed=False)
    key=hashlib.sha256(json.dumps(abi,sort_keys=True).encode()).hexdigest()
    return Path("/kernel-cache")/("chain3d-v2-"+key+".zip")

def restore_cache(path):
    LOCAL.mkdir(exist_ok=True)
    if path.is_file():
        try:
            with zipfile.ZipFile(path) as z:
                import stat
                from pathlib import PurePosixPath
                # This executable cache is written only by trusted code in an
                # isolated owned Volume. Reject risky entry paths/types and
                # unreasonable expansion before extracting into the job.
                names=set()
                size=0
                for item in z.infolist():
                    rel=PurePosixPath(item.filename)
                    mode=(item.external_attr >> 16) & 0o170000
                    if (not rel.parts or rel.is_absolute() or ".." in rel.parts or "\\" in item.filename
                            or ":" in item.filename or item.filename in names or mode not in (0,stat.S_IFREG,stat.S_IFDIR)):
                        raise ValueError("Unsafe Triton cache entry")
                    names.add(item.filename)
                    size+=item.file_size
                    if len(names)>50000 or size>4*1024**3:
                        raise ValueError("Excessive Triton cache expansion")
                z.extractall(LOCAL)
                print("TRITON_RESTORE",len(z.namelist()),flush=True)
        except (OSError,zipfile.BadZipFile,ValueError) as exc:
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

def run(proof, data, staged=False):
    require_reference(data)
    import wangp_runner as w
    global _proc, _identity
    reference=w.check_image(data)
    if (proof["status"]!="passed" or proof["input"]!=reference
            or proof.get("source_sha")!=os.environ["CHAIN_SOURCE_SHA"]
            or proof.get("comfy_source")!=os.environ["CHAIN_COMFY_SOURCE"]):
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
