"""Offline plan, one approved CPU preparation, one approved L40S diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import uuid

from .fixed_color import plan,fixed_inputs,validate_run_id,CPU_TIMEOUT,GPU_TIMEOUT,STARTUP_TIMEOUT,PREP_NAMES,BASE_IMAGE_ID,BASE_PROFILE,BASE_ENV,source_fingerprints
from .cpu_stage import MAX_STAGE_BYTES

def sha(data):return hashlib.sha256(data).hexdigest()

def source_commit():
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if not re.fullmatch("[a-f0-9]{40}",commit) or subprocess.check_output(["git","status","--porcelain"],text=True).strip():
        raise RuntimeError("fixed diagnostic requires a clean immutable source worktree")
    return commit

def write_json(path,value):
    path.write_text(json.dumps(value,indent=2),encoding="utf-8")

def safe_record(value):
    if not re.fullmatch("[a-f0-9]{64}",value["sha256"]) or not 0<value["bytes"]<=MAX_STAGE_BYTES:
        raise ValueError("invalid bounded artifact receipt")
    return value

def download(volume,remote,path,record):
    safe_record(record)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".partial")
    if path.exists():
        raise FileExistsError("refusing overwrite "+str(path))
    h=hashlib.sha256();size=0
    with temp.open("xb") as f:
        for chunk in volume.read_file(remote):
            size+=len(chunk)
            if size>record["bytes"]:raise RuntimeError("artifact exceeds expected length")
            h.update(chunk);f.write(chunk)
    if size!=record["bytes"] or h.hexdigest()!=record["sha256"]:
        raise RuntimeError("readback digest or size mismatch: "+remote)
    temp.replace(path)

def check_cpu_result(result,commit):
    if (result["plan"]!=plan() or result["source_commit"]!=commit or result["source_fingerprints"]!=source_fingerprints() or
        not re.fullmatch("[a-f0-9]{64}",result["receipt_sha256"])):
        raise RuntimeError("CPU receipt configuration/source mismatch")
    validate_run_id(result["prep_id"])
    ready=result["ready"]
    gate=ready["cpu_overlap_gate"]
    if (ready["gpu"]!="L40S" or ready["expected_sm"]!="89" or ready["optimization"]!="cpu-overlap"
        or ready["native_sm89_elfs"]!=5 or ready["native_imports"]!=4 or ready["pipeline_imports"]!=2
        or ready["ops"]!="0.1.5+torch271.cu128.abi1.sm89" or ready["torch"]!="2.7.1+cu128"
        or not ready["flash_attn"].startswith("2.8.3.post1")
        or "f87164bb919f5597cb94f7485196be6ac7842b71d7bf8e9f8e9133b9045ab5ea" not in ready["wheel_manifest"]
        or ready["renderer"]!="Blender 5.3.1" or ready["renderer_cpu"]!={"valid_aov_views":6,"total_views":6}
        or gate["pbr_max_abs_per_channel"]!=[0]*5 or gate["observed_texels"]<=0 or gate["dijkstra_reuses"]!=2):
        raise RuntimeError("actual CPU readiness/DEF fixture did not pass")
    p=result["prepared"]
    if set(p["files"])!=set(PREP_NAMES) or p["resolution"]!=2048 or not re.fullmatch("[a-f0-9]{64}",p["prepared_sha256"]):
        raise RuntimeError("fixed CPU prep artifact contract failed")
    for rec in p["files"].values():safe_record(rec)

class RecordImage:
    def __init__(self,image,fn,path,expected=None):
        self.image=image;self.fn=fn;self.path=path;self.expected=expected
    def spawn(self,*args):
        actual=self.image.object_id
        write_json(self.path,{"expected":self.expected,"actual":actual})
        if not re.fullmatch("im-[A-Za-z0-9]+",actual) or self.expected and self.expected!=actual:
            raise RuntimeError("hydrated GPU image differs from passed CPU image")
        return self.fn.spawn(*args)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","prepare","run"))
    p.add_argument("--image",type=Path)
    p.add_argument("--mesh",type=Path)
    p.add_argument("--profile")
    p.add_argument("--env",default="main")
    p.add_argument("--prep-dir",type=Path)
    p.add_argument("--out",type=Path,default=Path("outputs/kandi-fixed-color"))
    p.add_argument("--approve-cpu",action="store_true")
    p.add_argument("--approve-once",action="store_true")
    a=p.parse_args(argv)
    if a.action=="plan":
        # Never contact Modal, even if credentials happen to be installed.
        print(json.dumps(plan(),indent=2));return 0
    if not a.profile or not a.image or not a.mesh:
        p.error("explicit profile and exact fixed image/mesh required")
    if a.profile!=BASE_PROFILE or a.env!=BASE_ENV:p.error("fixed-color cached image is bound to yuqueaaa/main")
    if a.action=="prepare" and not a.approve_cpu:p.error("requires approved CPU preparation")
    if a.action=="run" and (not a.approve_once or not a.prep_dir):p.error("requires passed CPU receipt and one approved GPU attempt")
    raw=a.image.read_bytes();mesh=a.mesh.read_bytes()
    fixed_inputs(raw,mesh)
    commit=source_commit()
    from . import __main__ as runner,cloud
    from .stage import STORE
    import modal
    if runner.cli("profile","current").stdout.strip()!=a.profile:raise RuntimeError("active Modal profile differs; no App started")
    if a.action=="prepare":
        rid=uuid.uuid4().hex
        dest=a.out/rid;dest.mkdir(parents=True,exist_ok=False)
        print("CPU preparation receipt directory:",dest,flush=True)
        write_json(dest/"intent.json",{"source_commit":commit,"profile":a.profile,"env":a.env,"prep_id":rid,"plan":plan()})
        cpu_app,prepare,_,_,image=cloud.fixed_color_apps(BASE_IMAGE_ID)
        fn=RecordImage(image,prepare,dest/"cpu-image-identity.json")
        result=runner.bounded(cpu_app,fn,(raw,mesh,rid,commit),a.env,CPU_TIMEOUT+STARTUP_TIMEOUT,dest,"preflight")
        check_cpu_result(result,commit)
        write_json(dest/"result.json",result);print(json.dumps(result,indent=2));return 0
    prep=a.prep_dir
    result=json.loads((prep/"result.json").read_text("utf-8"))
    intent=json.loads((prep/"intent.json").read_text("utf-8"))
    lifecycle=json.loads((prep/"preflight-lifecycle.json").read_text("utf-8"))
    image_identity=json.loads((prep/"cpu-image-identity.json").read_text("utf-8"))["actual"]
    check_cpu_result(result,commit)
    if intent!={"source_commit":commit,"profile":a.profile,"env":a.env,"prep_id":result["prep_id"],"plan":plan()}:
        raise RuntimeError("CPU intent does not match this request")
    if not re.fullmatch("im-[A-Za-z0-9]+",image_identity) or not lifecycle["release_verified"] or lifecycle["state"]!="stopped" or lifecycle["owned_containers"]!=0:
        raise RuntimeError("CPU App not verified stopped")
    app=lifecycle["app_id"]
    info=json.loads(runner.cli("app","info",app,"--env",a.env,"--json").stdout)
    owned=json.loads(runner.cli("container","list","--app-id",app,"--env",a.env,"--json").stdout)
    if info["app_id"]!=app or info["lifecycle"]["state"]!="stopped" or owned!=[]:
        raise RuntimeError("independent CPU release check failed")
    volume=modal.Volume.from_name(STORE,environment_name=a.env)
    prep_id=result["prep_id"]
    base=f"kandinsky3d/fixed-color/{prep_id}"
    # Cheap read-only proof that the immutable CPU receipt exists remotely.
    remote_receipt=b""
    for chunk in volume.read_file(base+"/prepared/receipt.json"):
        remote_receipt+=chunk
        if len(remote_receipt)>1<<20:raise RuntimeError("unexpected CPU receipt size")
    if sha(remote_receipt)!=result["receipt_sha256"]:
        raise RuntimeError("remote CPU receipt hash mismatch")
    _,_,gpu_app,infer,image=cloud.fixed_color_apps(BASE_IMAGE_ID)
    rid=uuid.uuid4().hex
    # A failed attempt intentionally consumes this approved one-shot lock.
    with (prep/"approved-gpu-once.lock").open("x",encoding="utf-8") as lock:lock.write(rid+"\n")
    dest=a.out/rid;dest.mkdir(parents=True,exist_ok=False)
    print("GPU diagnostic receipt directory:",dest,flush=True)
    write_json(dest/"cpu-preflight-reference.json",{"prep_id":prep_id,"source_commit":commit,"cpu_app_id":app,
                "cpu_image_id":image_identity,"receipt_sha256":result["receipt_sha256"],"profile":a.profile})
    fn=RecordImage(image,infer,dest/"gpu-image-identity.json",expected=image_identity)
    report=runner.bounded(gpu_app,fn,(raw,mesh,prep_id,result["receipt_sha256"],rid,commit),a.env,GPU_TIMEOUT+STARTUP_TIMEOUT,dest,"infer")
    write_json(dest/"result.json",report)
    if report["status"]!="ok" or report["source_fingerprints"]!=source_fingerprints() or report["run_id"]!=rid or report["prep_id"]!=prep_id or report["color_diagnosis"]["diffusion_calls"]!=1 or report["color_diagnosis"]["same_gpu_bakes"]!=2:
        raise RuntimeError("diagnostic did not complete one diffusion + two bakes")
    required={"input.npz","input.json","diffusion.safetensors","diffusion.json","output.npz","output.json","prefill.npz","prefill.json"}
    expected=set(required)
    if not report["color_diagnosis"]["bake_bitwise_equal"]:expected.update(("baseline.npz","baseline.json"))
    if not report["color_diagnosis"]["prefill_bitwise_equal"]:expected.update(("baseline-prefill.npz","baseline-prefill.json"))
    if set(report["capture_files"])!=expected or set(report["asset_files"])!={"textured.glb"}:
        raise RuntimeError("unexpected private artifact manifest")
    path=base+"/runs/"+rid
    cap=dest/"capture"
    # GPU has already been released. Stream all bytes once, verify SHA.
    for name,record in report["capture_files"].items():
        download(volume,path+"/capture/"+name,cap/name,record)
    for name,record in result["prepared"]["files"].items():
        download(volume,base+"/prepared/"+name,cap/name,record)
    download(volume,path+"/textured.glb",dest/"textured.glb",report["asset_files"]["textured.glb"])
    (dest/"prep-receipt.json").write_bytes(remote_receipt)
    from .contracts import inspect_glb
    checked=inspect_glb((dest/"textured.glb").read_bytes(),pbr=True)
    if checked["sha256"]!=report["textured_glb"]["sha256"]:raise RuntimeError("GLB readback failed")
    print(json.dumps(report,indent=2));return 0

if __name__=="__main__":raise SystemExit(main())
