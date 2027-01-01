"""Local runner. plan never contacts Modal, imports its SDK, or allocates a GPU."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from .contracts import MODES, GPU_TIMEOUT, MAX_IMAGE, MAX_GLB, FACE_LIMIT, GPU_PROFILES, OPTIMIZATIONS, alpha_image, inspect_glb, plan


def cli(*args,check=True):
    return subprocess.run([sys.executable,"-m","modal",*args],encoding="utf-8",capture_output=True,
                          env={**os.environ,"PYTHONUTF8":"1","PYTHONIOENCODING":"utf-8"},
                          check=check,timeout=20)


def release(app_id,env):
    if not re.fullmatch(r"ap-[A-Za-z0-9]+",app_id):
        raise RuntimeError("missing owned App ID; do not stop apps by display name")
    # Idempotent by immutable App ID, NEVER by account-global cleanup. Already stopped can exit 1.
    cli("app","stop",app_id,"--yes","--env",env,check=False)
    for _ in range(8):
        info=json.loads(cli("app","info",app_id,"--env",env,"--json").stdout)
        containers=json.loads(cli("container","list","--app-id",app_id,"--env",env,"--json").stdout)
        if info.get("app_id")==app_id and info["lifecycle"]["state"]=="stopped":
            if containers==[]:
                return {"app_id":app_id,"state":"stopped","owned_containers":0}
            # Image builders can outlive an App stop. Stop only containers whose
            # CLI receipt independently identifies this exact stopped App.
            for container in containers:
                cid=container.get("container_id","")
                if container.get("app_id")!=app_id or not re.fullmatch(r"ta-[A-Za-z0-9]+",cid):
                    raise RuntimeError("unverified container ownership; no container stopped")
                cli("container","stop",cid,"--yes",check=False)
        time.sleep(2)
    raise RuntimeError(f"release not confirmed for {app_id}; inspect this ID immediately")


def bounded(app,func,args,env,seconds,directory,label):
    app_id=None
    rec={"stage":label,"release_verified":False}
    dest=directory/(label+"-lifecycle.json")
    app_name="kandi-"+label+"-"+directory.name
    def save(): dest.write_text(json.dumps(rec,indent=2))
    try:
        with app.run(name=app_name,environment_name=env,detach=False):
            app_id=app.app_id
            rec["app_id"]=app_id
            save()
            print("App ID:",app_id,flush=True)
            job=func.spawn(*args)
            rec["call_id"]=job.object_id
            save()
            try:
                return job.get(timeout=seconds)
            except BaseException:
                try: job.cancel(terminate_containers=True)
                finally: app.stop()
                raise
    finally:
        app_id=app_id or app.app_id
        if not app_id:
            # Build failures can precede context entry and therefore the App ID
            # receipt. This UUID-scoped name identifies only this new App.
            matches=[x["app_id"] for x in json.loads(cli("app","list","--env",env,"--json").stdout)
                     if x.get("description")==app_name]
            if len(matches)>1: raise RuntimeError("ambiguous App ID; no account-wide stop")
            app_id=matches[0] if matches else None
        if app_id:
            rec.update(release(app_id,env),release_verified=True)
            save()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","prepare","build-check","run"))
    p.add_argument("--mode",choices=MODES,default="both")
    p.add_argument("--gpu",choices=GPU_PROFILES,default="RTX-PRO-6000")
    p.add_argument("--optimization",choices=OPTIMIZATIONS,default="baseline")
    p.add_argument("--profile")
    p.add_argument("--env",default="main")
    p.add_argument("--image",type=Path)
    p.add_argument("--candidate",action="store_true",help="explicitly select experimental GPU lane")
    p.add_argument("--mesh",type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--reproducible",action="store_true",help="also seed global texture VAE RNG for controlled A/B")
    p.add_argument("--out",type=Path,default=Path("outputs/kandinsky3d"))
    a=p.parse_args(argv)
    if a.mode=='geo' and a.optimization!='baseline': p.error('CPU overlap applies to texture-containing modes only')
    if a.action=="plan":
        p=plan(a.mode,a.gpu,a.optimization)
        p["global_texture_seed"]=a.seed if a.reproducible else None
        print(json.dumps(p,indent=2))
        return 0
    if not a.profile: p.error("provide --profile with the intended active Modal profile")
    image=mesh=b""
    if a.action=="run":
        if not a.image or not a.image.is_file() or a.image.stat().st_size>MAX_IMAGE:
            p.error("valid bounded RGBA PNG required")
        image=a.image.read_bytes()
        alpha_image(image)
        if a.mode=="tex":
            if not a.mesh or not a.mesh.is_file() or a.mesh.stat().st_size>MAX_GLB: p.error("bounded GLB required")
            mesh=a.mesh.read_bytes()
            if inspect_glb(mesh)["triangles"]>FACE_LIMIT: p.error("texture input above 150k faces")
        elif a.mesh: p.error("only --mode tex accepts an input mesh")
        if not a.candidate:
            p.error("Kandinsky remains experimental; --candidate required after new GPU approval")
    if cli("profile","current").stdout.strip()!=a.profile:
        p.error("active Modal profile differs; no App started")
    from . import cloud
    rid=uuid.uuid4().hex
    dest=a.out/rid
    dest.mkdir(parents=True,exist_ok=False)
    print("receipt directory:",dest,flush=True)
    if a.action=="prepare":
        fn,args=(cloud.public_tex,(a.gpu,a.optimization)) if a.mode=="tex" else (cloud.weights,(a.mode,a.gpu,a.optimization))
        r=bounded(cloud.public if a.mode=="tex" else cloud.prep,fn,args,a.env,2000,dest,"prepare")
    else:
        ab,ready,ga,infer=cloud.select_gpu(a.gpu)
        r=bounded(ab,ready,(a.mode,a.optimization),a.env,300,dest,"preflight")
        if a.action=="run":
            r=bounded(ga,infer,(a.mode,image,mesh,rid,a.seed,a.optimization,a.reproducible),a.env,GPU_TIMEOUT+150,dest,"infer")
            for name,expected in r["files"].items():
                import modal
                from .stage import STORE
                volume=modal.Volume.from_name(STORE,environment_name=a.env)
                data=b"".join(volume.read_file(f"kandinsky3d/outputs/{rid}/{name}"))
                if inspect_glb(data,pbr=name=="textured.glb")!=expected:
                    raise RuntimeError(f"download verification failed: {name}")
                (dest/name).write_bytes(data)
    (dest/"result.json").write_text(json.dumps(r,indent=2))
    print(json.dumps(r,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
