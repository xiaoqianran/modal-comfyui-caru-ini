"""Prepare/reuse the same historical shared model-store V2 chain cache.
No GPU and no network/cloud contact until --execute.
"""
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from .app3d import NATIVE, VOLUME_NAME, authorize, verify_sources, native_imports
else:
    from app3d import NATIVE, VOLUME_NAME, authorize, verify_sources, native_imports


def pinned_inputs():
    verify_sources()
    native_imports()  # installs the copied runtime import path locally
    from runtime.config.model_cache import component_specs
    spec=json.loads((NATIVE/"model.vecshape.candidate.json").read_text(encoding="utf-8"))
    lock=json.loads((NATIVE/"weight-lock.vecshape.json").read_text(encoding="utf-8"))
    components=component_specs(spec)
    if set(components)!=set(lock):
        raise RuntimeError("Component weight-lock mismatch")
    for name,component in components.items():
        if set(component["allow_patterns"])!=set(lock[name]):
            raise RuntimeError("Component file-lock mismatch "+name)
    sources=sorted([dict(repo_id=component["model"],revision=component["revision"],
        include=",".join(lock[name])) for name,component in components.items()],
        key=lambda x:x["repo_id"])
    return spec,lock,sources


def inspect_cache(spec,lock,full=False):
    from runtime.config.model_cache import cache_root,verify_cache
    marker=cache_root(spec)/"model-ready.json"
    if not marker.exists():
        return {"ready":False,"reason":"missing_marker"}
    # A present but mismatched/corrupt marker is never overwritten here.
    paths,fingerprint=verify_cache(spec,phase="chain3d_cache_check")
    size=0
    for component,files in lock.items():
        for name,expected in files.items():
            path=paths[component]/name
            if not path.resolve().is_relative_to(Path("/data").resolve()):
                raise ValueError("Locked file escapes shared model volume")
            count=path.stat().st_size
            if count!=expected["size"]:
                raise ValueError("Locked size mismatch "+name)
            size+=count
            if full:
                if expected["sha256"]:
                    with path.open("rb") as f:
                        if hashlib.file_digest(f,"sha256").hexdigest()!=expected["sha256"]:
                            raise ValueError("Locked SHA256 mismatch "+name)
                else:
                    sha=hashlib.sha1(f"blob {count}\0".encode())
                    with path.open("rb") as f:
                        for chunk in iter(lambda:f.read(8*1024*1024),b""): sha.update(chunk)
                    if sha.hexdigest()!=expected["git_blob"]:
                        raise ValueError("Locked git blob mismatch "+name)
    return dict(ready=True,fingerprint=fingerprint,bytes=size,
                validation="full_hash" if full else "manifest_sizes")


def verify_manifest(spec,lock,manifest):
    from runtime.config.model_cache import component_specs
    components=component_specs(spec)
    models=manifest["models"]
    by_repo={m["repo_id"]:m for m in models}
    if len(by_repo)!=len(models) or set(by_repo)!={c["model"] for c in components.values()}:
        raise ValueError("Pinned repository set mismatch")
    matched={}
    for name,component in components.items():
        model=by_repo[component["model"]]
        files=model["files"]
        if model["revision"]!=component["revision"] or set(files)!=set(lock[name]):
            raise ValueError("Pinned revision/file set mismatch "+name)
        for file,expected in lock[name].items():
            if files[file]["size"]!=expected["size"] or (expected["sha256"] and files[file].get("sha256")!=expected["sha256"]):
                raise ValueError("Download manifest hash/size mismatch "+file)
        matched[name]=model
    return matched


def publish(spec,lock,manifest,base):
    import modal
    from runtime.config.model_cache import cache_root
    from runtime.config.cache_publication import publish_cache
    volume=modal.Volume.from_name(VOLUME_NAME,version=2)
    volume.reload()
    # Concurrent preparation may have created the marker. Never replace an
    # existing cache silently; inspect first, fail closed on mismatch.
    earlier=inspect_cache(spec,lock,full=False)
    if earlier["ready"]: return earlier
    if base!="/data/shared-hf":
        raise ValueError("Unexpected shared download namespace")
    models=verify_manifest(spec,lock,manifest)
    for component,model in models.items():
        root=Path(base)/model["repo_id"]/model["revision"]/"model"
        for name,expected in lock[component].items():
            file=root/name
            if not file.resolve().is_relative_to(Path("/data").resolve()):
                raise ValueError("Downloaded file escapes shared model volume")
            with file.open("rb") as f:
                if expected["sha256"]:
                    digest=hashlib.file_digest(f,"sha256").hexdigest()
                else:
                    h=hashlib.sha1(f"blob {expected['size']}\0".encode())
                    for chunk in iter(lambda:f.read(8*1024*1024),b""): h.update(chunk)
                    digest=h.hexdigest()
            if digest!=(expected["sha256"] or expected["git_blob"]):
                raise ValueError("Downloaded file hash mismatch "+name)
    result=publish_cache(spec,models,base,cache_root(spec),volume)
    return {**result,"validation":"full_hash","bytes":sum(x["size"] for v in lock.values() for x in v.values())}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile")
    parser.add_argument("--workspace")
    parser.add_argument("--environment",default="main")
    parser.add_argument("--academic-research",action="store_true")
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--download",action="store_true",help="Allow missing weights to download; otherwise check cached data only")
    parser.add_argument("--audit",action="store_true",help="Hash every locked file on an existing cache (CPU)")
    parser.add_argument("--workers",type=int,choices=range(1,9),default=3)
    args=parser.parse_args(argv)
    spec,lock,sources=pinned_inputs()
    print("PLAN "+json.dumps(dict(execute=args.execute,download=args.download,
        volume=VOLUME_NAME,version=2,sub_path="/inference",cache_root="/data/shared-hf",
        service_cache=spec["cache_directory"],sources=sources,workers=args.workers,
        files=sum(map(len,lock.values())),bytes=sum(x["size"] for v in lock.values() for x in v.values()))),flush=True)
    if not args.execute: return
    modal=authorize(args)
    volume=modal.Volume.from_name(VOLUME_NAME,version=2)
    image=(modal.Image.debian_slim(python_version="3.12").env({"PYTHONPATH":"/opt"})
        .add_local_dir(str(NATIVE/"runtime"),"/opt/runtime",ignore=["**/__pycache__/**","**/*.pyc","**/*.pyo"])
        .add_local_file(str(NATIVE.parent/"app3d.py"),"/opt/app3d.py",copy=False)
        .add_local_file(str(NATIVE.parent/"prepare_cache.py"),"/opt/prepare_cache.py",copy=False))
    options=dict(image=image,volumes={"/data":volume.with_mount_options(sub_path="/inference")},
        cpu=3,memory=4096,timeout=1800,startup_timeout=300,min_containers=0,max_containers=1,
        retries=0,buffer_containers=0,single_use_containers=True,scaledown_window=2)
    app=modal.App("comfy-chain3d-cache-check")
    check=app.function(**options)(inspect_cache)
    with modal.enable_output(),app.run(environment_name=args.environment):
        print("APP_ID",app.app_id,flush=True)
        current=check.remote(spec,lock,args.audit)
    print("CACHE",json.dumps(current),flush=True)
    if current["ready"] or not args.download: return
    from modal_benchmark.hf import create_downloader
    downloader=create_downloader(app=modal.App("comfy-chain3d-cache-download"),
        volume_name=VOLUME_NAME,volume_version=2,mount_path="/data",sub_path="/inference",
        secret_name=spec["hf_secret_name"],verification_mode="xet",max_workers=args.workers)
    result=downloader.download(sources,workers=args.workers,cache_root="/data/shared-hf")
    if (result.get("status")!="VERIFIED" or result.get("verification_mode")!="xet"
            or result.get("base")!="/data/shared-hf"):
        raise RuntimeError("Model download did not establish expected shared cache")
    verify_manifest(spec,lock,result["manifest"])
    publisher=downloader.app.function(**options)(publish)
    with modal.enable_output(),downloader.app.run(environment_name=args.environment):
        print("APP_ID",downloader.app.app_id,flush=True)
        print("CACHE",json.dumps(publisher.remote(spec,lock,result["manifest"],result["base"])),flush=True)

if __name__=="__main__":
    main()
