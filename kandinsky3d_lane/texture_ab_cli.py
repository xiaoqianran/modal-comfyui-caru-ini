"""No-cloud plan or explicitly approved single fixed-latent L40S A/B."""
import argparse
import hashlib
import json
from pathlib import Path
import uuid
from .texture_ab_cloud import plan,FILES,PRIOR_APP,PRIOR_REL,GPU_TIMEOUT,STARTUP_TIMEOUT
from .fixed_color_cli import source_commit,write_json,download,RecordImage
from .fixed_color import BASE_PROFILE,BASE_ENV,source_fingerprints,verify_file

def verify_local(path):
    for name,rec in FILES.items():verify_file(path/name,rec)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","run"))
    p.add_argument("--capture",type=Path)
    p.add_argument("--profile")
    p.add_argument("--env",default="main")
    p.add_argument("--approve-once",action="store_true")
    p.add_argument("--out",type=Path,default=Path("outputs/kandi-texture-ab"))
    a=p.parse_args(argv)
    if a.action=="plan":print(json.dumps(plan(),indent=2));return 0
    if (not a.approve_once or a.profile!=BASE_PROFILE or a.env!=BASE_ENV or not a.capture):
        p.error("explicit approved once L40S, exact capture, yuqueaaa/main profile required")
    verify_local(a.capture)
    commit=source_commit()
    from . import __main__ as runner
    from .texture_ab_cloud import make_app
    from .stage import STORE
    import modal
    if runner.cli("profile","current").stdout.strip()!=a.profile:
        raise RuntimeError("active Modal profile differs; no App started")
    info=json.loads(runner.cli("app","info",PRIOR_APP,"--env",a.env,"--json").stdout)
    containers=json.loads(runner.cli("container","list","--app-id",PRIOR_APP,"--env",a.env,"--json").stdout)
    if info["app_id"]!=PRIOR_APP or info["lifecycle"]["state"]!="stopped" or containers!=[]:
        raise RuntimeError("prior fixed diagnostic not independently released")
    owned=json.loads(runner.cli("container","list","--env",a.env,"--json").stdout)
    if owned!=[]:raise RuntimeError("existing account container present; no GPU started")
    vol=modal.Volume.from_name(STORE,environment_name=a.env,create_if_missing=False,version=2)
    for name in ("input.json","diffusion.json"):
        remote=b""
        for chunk in vol.read_file("kandinsky3d/"+PRIOR_REL+"/"+name):
            remote+=chunk
            if len(remote)>FILES[name]["bytes"]:raise RuntimeError("unexpected remote capture receipt length")
        if remote!=(a.capture/name).read_bytes():raise RuntimeError("remote capture receipt mismatch")
    rid=uuid.uuid4().hex
    # One-shot lock is shared with the exact capture, not the runner worktree.
    with (a.capture/"approved-texture-ab-once.lock").open("x",encoding="utf-8") as lock:lock.write(rid+"\n")
    dest=a.out/rid;dest.mkdir(parents=True,exist_ok=False)
    print("GPU diagnostic receipt directory:",dest,flush=True)
    write_json(dest/"intent.json",{"run_id":rid,"source_commit":commit,"source_fingerprints":source_fingerprints(),"plan":plan()})
    app,infer,image,vol=make_app()
    fn=RecordImage(image,infer,dest/"gpu-image-identity.json")
    report=None
    error=None
    try:
        report=runner.bounded(app,fn,(rid,commit,source_fingerprints()),a.env,GPU_TIMEOUT+STARTUP_TIMEOUT,dest,"texture-ab")
    except BaseException as exc:
        error=exc
    life_path=dest/"texture-ab-lifecycle.json"
    if not life_path.is_file():
        raise RuntimeError("missing lifecycle receipt; inspect before retry") from error
    life=json.loads(life_path.read_text("utf-8"))
    if not life.get("release_verified") or life.get("state")!="stopped" or life.get("owned_containers")!=0:
        raise RuntimeError("App release not verified; no artifact retrieval") from error
    actual=json.loads(runner.cli("app","info",life["app_id"],"--env",a.env,"--json").stdout)
    owned=json.loads(runner.cli("container","list","--app-id",life["app_id"],"--env",a.env,"--json").stdout)
    account=json.loads(runner.cli("container","list","--env",a.env,"--json").stdout)
    write_json(dest/"release-independent.json",{"app_info":actual,"owned":owned,"account":account})
    if actual.get("app_id")!=life["app_id"] or actual["lifecycle"]["state"]!="stopped" or owned!=[]:
        raise RuntimeError("independent GPU release failed") from error
    # Read actual volume receipt only after stopped/owned empty, even upon failure.
    remote_path=f"kandinsky3d/texture-ab/{rid}/"
    raw=b""
    try:
        for chunk in vol.read_file(remote_path+"receipt.json"):
            raw+=chunk
            if len(raw)>1<<20:raise RuntimeError("unexpected receipt length")
        durable=json.loads(raw)
    except BaseException:
        if error:raise error
        raise
    if durable["run_id"]!=rid or durable["source_commit"]!=commit or durable["source_fingerprints"]!=source_fingerprints() or durable["plan"]!=plan():
        raise RuntimeError("durable receipt mismatches source/run/config")
    if report is not None and report!=durable:raise RuntimeError("RPC and durable report differ")
    (dest/"result.json").write_bytes(raw)
    allowed={"baseline.safetensors","candidate.safetensors"}
    if not set(durable["artifacts"])<=allowed:
        raise RuntimeError("unexpected output paths")
    if durable["status"]=="ok" and (durable["completed_calls"]!=2 or set(durable["artifacts"])!=allowed or not durable["baseline_parity"]["pass"]):
        raise RuntimeError("success report misses A/B gate")
    for name,record in durable["artifacts"].items():
        download(vol,remote_path+name,dest/name,record)
    print(json.dumps(durable,indent=2),flush=True)
    if error:raise error
    return 0 if durable["status"]=="ok" else 2

if __name__=="__main__":raise SystemExit(main())
