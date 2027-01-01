"""Code-only CPU gate and one explicitly approved, region-scoped H3 acceptance.

No Modal Volume, snapshot, mount, H3 bytes in Image, public server, or large Function payload.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from .world_orbit import profile_files
    from .world_regions import world_regions, modal_region, check_sandbox, worker_environment, add_cli_args, cli_regions, confirmed as region_confirmed
else:
    from world_orbit import profile_files
    from world_regions import world_regions, modal_region, check_sandbox, worker_environment, add_cli_args, cli_regions, confirmed as region_confirmed

COMFY_REV = "908b255d84823bcd8449ce149bdd1ef3706a6490"
APP = "world-orbit-jp-sandbox-1231"
TORCH = "https://download.pytorch.org/whl/cu130/torch-2.14.1%2Bcu130-cp311-cp311-manylinux_2_28_x86_64.whl#sha256=9023b6a538714e370fe9e027fc20c5c600bbe3759b79d9a1a6f07e73c40db8d0"
VISION = "https://download.pytorch.org/whl/cu130/torchvision-0.29.1%2Bcu130-cp311-cp311-manylinux_2_28_x86_64.whl#sha256=b4d79217f8ea6758a458e3eed666abaf256e277bbce1deabdd4ca7e69cf749f6"
SCRIPTS = Path(__file__).resolve().parent
REMOTE = "/tmp/world-orbit"


def image(base=None):
    import modal
    # Only code and ordinary prebuilt dependency wheels live in the Image.
    base = base if base is not None else (modal.Image.debian_slim(python_version="3.11")
            .apt_install("git", "ffmpeg", "libgomp1", "libgl1", "libglib2.0-0")
            .uv_pip_install(TORCH, VISION, "uv==0.14.0", uv_version="0.14.0")
            )
    return (base.uv_pip_install("uv==0.14.0", uv_version="0.14.0")
            .run_commands("git clone --depth 1 --branch v0.50.0 https://github.com/Comfy-Org/ComfyUI.git /opt/ComfyUI",
                          f"test $(git -C /opt/ComfyUI rev-parse HEAD) = {COMFY_REV}",
                          "uv pip install --system --only-binary :all: -r /opt/ComfyUI/requirements.txt",
                          "uv pip install --system --only-binary :all: huggingface-hub==1.33.0 hf-xet",
                          "python -c 'import torch; assert torch.__version__ == \"2.14.1+cu130\"'"))


def run(mode, output=None, reference=None, confirmed=False, profile="orbit", *, sandbox=None, regions=None):
    import modal
    regions = world_regions(regions)
    gpu = mode == "accept"
    if gpu and (not confirmed or not output or not reference):
        raise ValueError("accept requires confirmed licensed region use, physically China local output, input and output")
    if gpu:
        output = Path(output)
        if output.exists():
            raise FileExistsError(output)
        from PIL import Image
        with Image.open(reference) as im:
            if im.format != "PNG" or im.size != (768,768):
                raise ValueError("owned reference must be a 768 x 768 PNG")
    timeout = 1500 if gpu else 220
    sb = sandbox
    if sb is None:
        app = modal.App.lookup(APP, create_if_missing=True)
        with modal.enable_output():
            sb = modal.Sandbox.create("sleep",str(timeout),app=app, region=modal_region(regions), image=image(),
                                   cpu=4 if gpu else 2, memory=(16384,65536) if gpu else 8192,
                                   gpu="RTX-PRO-6000" if gpu else None, timeout=timeout)
    try:
        region = check_sandbox(sb, regions)
        print("PLACEMENT",region,flush=True)
        if sb.exec("mkdir", "-p", REMOTE + "/input").wait():
            raise RuntimeError("cannot create scratch directories")
        for src, dest in ((SCRIPTS/"world_orbit_sandbox_worker.py","worker.py"),
                          (SCRIPTS/"world_regions.py","world_regions.py"),
                          (SCRIPTS/"world_orbit.py","world_orbit.py")):
            sb.filesystem.copy_from_local(src,REMOTE+"/"+dest)
        graph, models = profile_files(profile)
        sb.filesystem.write_text(json.dumps(graph),REMOTE+"/graph.json")
        sb.filesystem.write_text(json.dumps(models),REMOTE+"/models.json")
        if gpu:
            sb.filesystem.copy_from_local(reference,REMOTE+"/input/reference.png")
        p=sb.exec("python",REMOTE+"/worker.py","generate" if gpu else "preflight",
                  timeout=timeout-20, env=worker_environment(regions))
        for line in p.stdout: print(line,end="",flush=True)
        if p.wait(): raise RuntimeError("scratch native worker failed: " + p.stderr.read()[-1800:])
        if gpu:
            receipt = json.loads(sb.filesystem.read_text(REMOTE+"/receipt.json"))
            output.mkdir(parents=True,exist_ok=False)
            for name, expected in receipt["files"].items():
                path=Path(name)
                if path.is_absolute() or ".." in path.parts or expected["size"]>5*1024**3:
                    raise ValueError("invalid artifact declaration")
                local=output/path
                local.parent.mkdir(parents=True, exist_ok=True)
                sb.filesystem.copy_to_local(REMOTE+"/"+name,local)
                with local.open("rb") as f:
                    if local.stat().st_size!=expected["size"] or hashlib.file_digest(f,"sha256").hexdigest()!=expected["sha256"]:
                        raise ValueError("artifact integrity mismatch")
            (output/"receipt.json").write_text(json.dumps(receipt,indent=2))
    finally:
        if sandbox is None:
            sb.terminate()
            print("SANDBOX_TERMINATED",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("preflight","accept"))
    p.add_argument("--profile",choices=("orbit","camera-motion"),default="orbit")
    p.add_argument("--reference", type=Path)
    p.add_argument("--output", type=Path)
    add_cli_args(p)
    args=p.parse_args()
    regions = cli_regions(args)
    confirmed = region_confirmed(args, regions)
    if args.mode=="accept":
        # Separate short CPU container gate precedes any GPU allocation.
        if not confirmed:
            p.error("accept requires explicit license, placement and local storage authorization")
        run("preflight",profile=args.profile,regions=regions)
    run(args.mode,args.output,args.reference,confirmed, profile=args.profile,regions=regions)


if __name__=="__main__":
    main()
