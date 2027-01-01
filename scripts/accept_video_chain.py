"""Private, bounded Modal acceptance of the video workflow. No web endpoint."""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
WORKFLOW = "custom-pika-relay-foley"
GRAPH = "/root/comfy/ComfyUI/user/default/workflows/custom-pika-relay-foley/video_pika_relay_foley_api.json"


from vendor_nodes.caru_video_uhd import UHD_WHEEL


def _accept_graph(data, uhd_ab=False):
    graph = json.loads(data)
    if uhd_ab:
        node = graph["uhd"]
        if (node["class_type"], node["inputs"].get("upscale_method"),
                node["inputs"].get("crop")) != ("ImageScale", "lanczos", "center"):
            raise ValueError("UHD trial requires the original center-crop Lanczos graph")
        node["class_type"] = "CaruUhdPillowAB"
        del node["inputs"]["upscale_method"], node["inputs"]["crop"]
    return graph


def _wire_result(report):
    """Serialize before remote RPC so clients need no Torch classes."""
    return json.dumps(report,ensure_ascii=False)


def _http(path, data=None, timeout=10):
    payload = json.dumps(data).encode() if data is not None else None
    request = urllib.request.Request("http://127.0.0.1:8188"+path, data=payload,
                                     headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(request,timeout=timeout) as f:
        return json.load(f)


def _launch(log, output_dir, cpu):
    import subprocess, sys, time
    from pathlib import Path
    for folder in (output_dir,"/tmp/video-chain-temp","/tmp/video-chain-user"):
        Path(folder).mkdir(parents=True,exist_ok=True)
    args=["comfy","launch","--","--listen","127.0.0.1","--port","8188",
          "--output-directory",str(output_dir),"--temp-directory","/tmp/video-chain-temp",
          "--user-directory","/tmp/video-chain-user","--disable-auto-launch",
          "--offline","--disable-api-nodes","--max-concurrent-workflows","1"]
    if cpu:
        args.append("--cpu")
    proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        end=time.monotonic()+180
        while time.monotonic()<end:
            if proc.poll() is not None:
                raise RuntimeError(f"Comfy process exited {proc.returncode}")
            try:
                return proc,_http("/object_info",timeout=10)
            except OSError:
                time.sleep(2)
        raise TimeoutError("Comfy startup timeout")
    except BaseException:
        _stop(proc)
        raise


def _stop(proc):
    import os, signal, subprocess
    if proc and proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait(timeout=5)


def _schema(graph,info,check_models=False):
    # The real Comfy object_info contract, including dynamically flattened
    # fields. Full prompt server validation takes place before any sampling.
    requirements = {}
    for key,node in graph.items():
        schema=info[node["class_type"]]
        inputs=schema["input"]
        accepted={**inputs.get("required",{}),**inputs.get("optional",{})}
        missing=[n for n in inputs.get("required",{}) if n not in node["inputs"]]
        if missing:
            raise RuntimeError(f"{key} missing required inputs {missing}")
        for name,value in node["inputs"].items():
            if name not in accepted and name.split(".")[0] not in accepted:
                # Old hidden SaveVideo.codec is intentionally preserved from
                # upstream templates, and can be absent from object_info.
                if name=="codec" and node["class_type"]=="SaveVideo":
                    continue
                raise RuntimeError(f"{key} unknown input {name}")
            if isinstance(value,list) and len(value)==2 and isinstance(value[0],str) and isinstance(value[1],int):
                source=info[graph[value[0]]["class_type"]]
                if not 0<=value[1]<len(source["output"]):
                    raise RuntimeError(f"{key} invalid upstream slot {value}")
            if check_models and name in ("unet_name","clip_name","vae_name","lora_name"):
                options=accepted[name][0]
                if isinstance(options,list) and value not in options:
                    raise RuntimeError(f"{key} model is not linked: {value}")
        requirements[key]=node["class_type"]
    return requirements


def _cpu_check(uhd_ab=False):
    import importlib.metadata as md
    import tempfile, time
    from pathlib import Path
    import torch, torchaudio, torchvision
    started=time.monotonic()
    log_path=Path("/tmp/video-accept-cpu.log")
    log_path.touch()
    proc=None
    try:
        links = _link_models()
        assert torch.version.cuda.startswith("13.4")
        assert "+cu134" in torch.__version__ and "+cu134" in torchaudio.__version__
        test=torch.ones(1,100)
        assert torchaudio.functional.resample(test,100,50).shape[-1]==50
        boxes=torch.tensor([[0.,0.,1.,1.],[0.,0.,1.,1.]])
        assert torchvision.ops.nms(boxes,torch.tensor([1.,0.5]),0.5).tolist()==[0]
        sys.path.insert(0,"/root/comfy/ComfyUI/custom_nodes")
        from hunyuan_foley_frames import fit_waveform
        wave=fit_waveform(torch.ones(1,248000),48000,124,24)
        assert wave["waveform"].shape==(1,1,248000)
        with log_path.open("w") as log:
            proc,info=_launch(log,"/tmp/video-accept-cpu-output",True)
            graph=_accept_graph(Path(GRAPH).read_text(), uhd_ab)
            node_types=_schema(graph,info,True)
            return {"ok":True,"schema":node_types,"seconds":time.monotonic()-started,"cached_files":links,
                    "cuda_build":torch.version.cuda,"cpu_ops_verified":True,
                    "cuda_available":torch.cuda.is_available(),
                    "versions":{p:md.version(p) for p in
                                ("torch","torchvision","torchaudio","transformers","diffusers","descript-audiotools")}}
    except BaseException as exc:
        return {"ok":False,"error":repr(exc),"log":log_path.read_text(errors="replace")[-25000:]}
    finally:
        _stop(proc)


def _link_models():
    """Use the production cache receipts and only local HF snapshots."""
    from huggingface_hub import hf_hub_download
    conf=json.loads(Path("/root/workflows/custom-pika-relay-foley/models.json").read_text())
    cache=Path("/data/hf")
    revisions=json.loads((cache/".workflow-revisions"/(WORKFLOW+".json")).read_text())
    receipt=json.loads((cache/".workflow-hf-sizes"/(WORKFLOW+".json")).read_text())
    root=Path("/root/comfy/ComfyUI/models")
    for model in conf["models"]:
        key=f'{model["repo_id"]}/{model["filename"]}'
        rev=revisions[key]
        if rev!=model["revision"] or receipt[key]["revision"]!=rev:
            raise RuntimeError(f"Cache revision mismatch {key}")
        cached=Path(hf_hub_download(repo_id=model["repo_id"],filename=model["filename"],
            revision=rev,cache_dir=str(cache),local_files_only=True))
        if cached.stat().st_size!=receipt[key]["size"]:
            raise RuntimeError(f"Cache size mismatch {key}")
        target=root/model["model_dir"]/(model.get("local_filename") or Path(model["filename"]).name)
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(cached)
    return len(conf["models"])


def _uhd_probe():
    """Model-free on-device preflight, no Volume or network for inputs."""
    import importlib.metadata as md
    import torch
    if torch.cuda.device_count() != 1 or not any(x in torch.cuda.get_device_name(0) for x in ("B200", "B300")):
        raise RuntimeError("Unexpected GPU allocation")
    run = subprocess.run([sys.executable, "/root/comfy/ComfyUI/custom_nodes/caru_video_uhd/probe.py"],
                         capture_output=True, text=True, timeout=100)
    if run.returncode:
        raise RuntimeError("UHD model-free probe failed: " + (run.stdout+run.stderr)[-4000:])
    receipts = [json.loads(line.split("UHD_AB ",1)[1]) for line in run.stdout.splitlines() if "UHD_AB {" in line]
    if len(receipts)!=2 or any(r.get("equal") is not True for r in receipts):
        raise RuntimeError("Missing UHD preflight comparison evidence")
    return _wire_result({"ok":True,"tests":receipts,"hardware":subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"],text=True).strip(),
                         "cuda_build":torch.version.cuda,"capability":torch.cuda.get_device_capability(0),"versions":{p:md.version(p)
                         for p in ("torch","Pillow","numpy","cvcuda-cu13")}})


def _gpu_check(run_id, uhd_ab=False):
    import hashlib, json, os, pathlib, subprocess, threading, time, traceback, uuid
    from fractions import Fraction
    import torch
    import modal
    root=pathlib.Path("/results")/run_id
    root.mkdir(parents=True,exist_ok=False)
    output=root/"output"
    output.mkdir()
    report={"ok":False,"run_id":run_id,"container_id":os.getenv("MODAL_TASK_ID"),
            "requested_gpu":"B200+","stages":{}}
    proc=None
    sampler=None
    stop=threading.Event()
    samples=[]
    start=time.monotonic()
    result_volume=modal.Volume.from_name("comfy-video-accept-1230-01",version=2)
    def sample():
        while not stop.is_set():
            try:
                out=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,memory.total","--format=csv,noheader,nounits"],text=True,timeout=4)
                used,total=map(int,out.strip().split(","))
                host={}
                for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
                    if line.startswith(("MemTotal:","MemAvailable:")):
                        key,size,_=line.split()
                        host[key]=int(size)*1024
                cg={}
                for key in ("memory.current","memory.peak"):
                    path=pathlib.Path("/sys/fs/cgroup")/key
                    if path.exists():
                        cg[key]=int(path.read_text())
                samples.append({"t":time.monotonic()-start,"vram_used_mib":used,"vram_total_mib":total,"host":host,"cgroup":cg})
            except Exception as exc:
                samples.append({"t":time.monotonic()-start,"error":str(exc)})
            stop.wait(1)
    try:
        if torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0) and "B300" not in torch.cuda.get_device_name(0):
            raise RuntimeError("Unexpected GPU allocation")
        if uhd_ab:
            report["uhd_preflight"]=json.loads(_uhd_probe())
        report["actual_gpu"]=torch.cuda.get_device_name(0)
        report["hardware"]=subprocess.check_output(
            ["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"],text=True).strip()
        print("VIDEO GPU",report["hardware"],flush=True)
        report["torch"]=str(torch.__version__)
        report["cuda"]=torch.version.cuda
        sampler=threading.Thread(target=sample,daemon=True);sampler.start()
        t=time.monotonic();report["cached_files"]=_link_models();report["stages"]["cache_links"]=time.monotonic()-t
        print("VIDEO cache_links",report["cached_files"],report["stages"]["cache_links"],flush=True)
        with (root/"comfy.log").open("w") as log:
            t=time.monotonic();proc,info=_launch(log,output,False);report["stages"]["startup"]=time.monotonic()-t
            print("VIDEO startup",report["stages"]["startup"],flush=True)
            graph=_accept_graph(pathlib.Path(GRAPH).read_text(), uhd_ab)
            report["schema"]=_schema(graph,info,True)
            graph["final"]["inputs"]["filename_prefix"]="video/accept-natural-stream"
            client=uuid.uuid4().hex
            # WebSocket only on localhost. It provides actual per-node execution timestamps.
            import asyncio, aiohttp
            async def execute():
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(f"http://127.0.0.1:8188/ws?clientId={client}") as ws:
                        t=time.monotonic()
                        submit=_http("/prompt",{"prompt":graph,"client_id":client})
                        pid=submit["prompt_id"];report["prompt_id"]=pid
                        timeline=[]
                        deadline=t+940
                        while time.monotonic()<deadline:
                            try:
                                message=await ws.receive(timeout=3)
                                if message.type==aiohttp.WSMsgType.TEXT:
                                    e=json.loads(message.data)
                                    if e.get("type") in ("executing","execution_start","execution_error","execution_success","execution_cached"):
                                        timeline.append({"t":time.monotonic()-t,"event":e["type"],"data":e.get("data")})
                                        report["timeline"]=timeline
                                        print("VIDEO event",e["type"],e.get("data",{}).get("node"),
                                              round(time.monotonic()-t,3),flush=True)
                                        if e["type"]=="execution_error":
                                            raise RuntimeError("Comfy execution_error: "+str(e.get("data")))
                                        if e["type"]=="execution_success":
                                            break
                                        if e["type"]=="executing" and e.get("data",{}).get("node") is None:
                                            break
                                elif message.type in (aiohttp.WSMsgType.CLOSED,aiohttp.WSMsgType.ERROR):
                                    raise RuntimeError("Comfy websocket ended during inference")
                            except asyncio.TimeoutError:
                                if proc.poll() is not None:
                                    raise RuntimeError("Comfy process exited during inference")
                                history=_http("/history/"+pid)
                                if pid in history and history[pid].get("status",{}).get("completed"):
                                    break
                        else:
                            raise TimeoutError("Video workload exceeded 940s")
                        report["stages"]["prompt_to_result"]=time.monotonic()-t
                        history=_http("/history/"+pid)
                        report["history"]=history
                        if not history.get(pid,{}).get("status",{}).get("completed"):
                            raise RuntimeError("Comfy did not return a completed prompt")
            asyncio.run(execute())
        files=list(output.rglob("*.mp4"))
        if len(files)!=1:
            raise RuntimeError(f"Expected one output video, got {len(files)}")
        if uhd_ab:
            rows=[line.split("UHD_AB ",1)[1] for line in (root/"comfy.log").read_text(errors="replace").splitlines()
                  if "UHD_AB {" in line]
            if len(rows)!=1:
                raise RuntimeError("Missing or duplicate UHD A/B receipt")
            report["uhd_ab"]=json.loads(rows[0])
            if report["uhd_ab"]["equal"] is not True or report["uhd_ab"]["frames"]!=124:
                raise RuntimeError("UHD A/B did not check every original frame")
        report["output"]=str(files[0].relative_to(root))
        report["ok"]=True
    except BaseException as exc:
        report["error"]=repr(exc)
        report["traceback"]=traceback.format_exc()
    finally:
        _stop(proc)
        stop.set()
        if sampler:sampler.join(timeout=6)
        report["seconds"]=time.monotonic()-start
        valid=[x["vram_used_mib"] for x in samples if "vram_used_mib" in x]
        report["peak_vram_mib"]=max(valid) if valid else None
        (root/"telemetry.json").write_text(json.dumps(samples))
        (root/"report.json").write_text(json.dumps(report,indent=2))
        manifest={}
        for file in root.rglob("*"):
            if file.is_file():
                h=hashlib.sha256()
                with file.open("rb") as r:
                    for block in iter(lambda:r.read(1024*1024),b""):
                        h.update(block)
                manifest[str(file.relative_to(root))]={"size":file.stat().st_size,"sha256":h.hexdigest()}
        (root/"manifest.json").write_text(json.dumps(manifest,indent=2))
        result_volume.commit()
    # Modal RPC must return plain JSON: TorchVersion is a str subclass that
    # requires torch when unpickled on a CPU-only client.
    return _wire_result(report)


def main():
    import modal
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=("cpu","gpu","uhd-probe"),required=True)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--record",required=True)
    parser.add_argument("--uhd-ab", action="store_true",
                        help="Isolated CV-CUDA vs Pillow same-frame test; never changes production graphs")
    args=parser.parse_args()
    # The historical private B200 run is evidence, not authorization for a
    # new ordinary persistent-Volume run. Do not build or start an App here.
    from runtime_policy import require_recovered_media_storage
    require_recovered_media_storage(WORKFLOW)
    if args.stage=="uhd-probe":
        args.uhd_ab=True
    record=Path(args.record).resolve()
    record.mkdir(parents=True,exist_ok=True)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    files=[ROOT/"comfyui.py",ROOT/"workflows"/WORKFLOW/"models.json",
           ROOT/"workflows"/WORKFLOW/"video_pika_relay_foley_api.json",
           Path(__file__).resolve()]
    if args.uhd_ab:
        files.extend((ROOT/"vendor_nodes"/"caru_video_uhd"/name) for name in ("__init__.py","probe.py"))
    (record/"intent.json").write_text(json.dumps({
        "run_id":args.run_id,"stage":args.stage,"source_commit":commit,
        "files":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "sdk":modal.__version__,"python":sys.version,"uhd_ab":args.uhd_ab,
        "gpu":"B200+" if args.stage!="cpu" else None,
        "timeout":{"gpu":1200,"cpu":300,"uhd-probe":120}[args.stage],"retries":0,
        "volume":"comfy-video-accept-1230-01" if args.stage=="gpu" else None,
    },indent=2),encoding="utf8")
    os.environ.update(WORKFLOW=WORKFLOW,COMFYUI_DELIVERY_MODE="cpu",COMFYUI_RUNTIME_PROFILE="batch",
                      COMFYUI_SNAPSHOT_MODE="off",COMFYUI_WARMUP_MODE="off")
    # Set the acceptance-only image option before importing the composed image.
    os.environ["COMFYUI_VIDEO_UHD_AB"] = "1" if args.uhd_ab else "0"
    from comfyui import image
    app=modal.App("comfy-video-accept-"+args.stage+"-"+args.run_id)
    if args.stage=="uhd-probe":
        f=app.function(image=image,serialized=True,gpu="B200+",cpu=4,memory=8192,min_containers=0,
                       max_containers=1,retries=0,timeout=120,startup_timeout=300,
                       scaledown_window=5,single_use_containers=True)(_uhd_probe)
    elif args.stage=="cpu":
        model=modal.Volume.from_name("model-store",version=2)
        f=app.function(image=image,serialized=True,cpu=2,memory=8192,min_containers=0,max_containers=1,
                         volumes={"/data":model.with_mount_options(sub_path="/comfyui")},
                         retries=0,timeout=300,startup_timeout=600,scaledown_window=5,single_use_containers=True)(_cpu_check)
    else:
        model=modal.Volume.from_name("model-store",version=2)
        results=modal.Volume.from_name("comfy-video-accept-1230-01",version=2,create_if_missing=True)
        f=app.function(image=image,serialized=True,gpu="B200+",cpu=8,memory=65536,
                         volumes={"/data":model.with_mount_options(sub_path="/comfyui"),"/results":results},
                         min_containers=0,max_containers=1,retries=0,timeout=1200,startup_timeout=300,
                         scaledown_window=5,single_use_containers=True)(_gpu_check)
    with modal.enable_output(), app.run():
        (record/"app-id.txt").write_text(app.app_id)
        print("ACCEPT APP",app.app_id,flush=True)
        if args.stage=="uhd-probe":
            call=f.spawn()
        elif args.stage=="cpu":
            call=f.spawn(args.uhd_ab)
        else:
            call=f.spawn(args.run_id,args.uhd_ab)
        (record/"call-id.txt").write_text(call.object_id)
        print("ACCEPT CALL",call.object_id,flush=True)
        wire=call.get()
        result=json.loads(wire) if isinstance(wire,str) else wire
        (record/"result.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
        print(json.dumps(result,ensure_ascii=False),flush=True)
    if not result["ok"]:
        raise SystemExit(1)

if __name__=="__main__":
    main()
