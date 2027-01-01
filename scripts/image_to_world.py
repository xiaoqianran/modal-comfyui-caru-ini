"""Run from repository root with python -m scripts.image_to_world."""
import argparse
import sys
from contextlib import contextmanager
from pathlib import Path

from scripts import world_orbit_sandbox as h3
from scripts.world_regions import world_regions, modal_region, add_cli_args, cli_regions, confirmed as region_confirmed
from fvdb_mesh import worldmirror2_sandbox as mirror


@contextmanager
def shared_runtime(gpu, regions=None):
    regions = world_regions(regions)
    import modal
    limit = 2100 if gpu else 480
    app = modal.App.lookup(h3.APP, create_if_missing=True)
    with modal.enable_output():
        sb = modal.Sandbox.create(
            "sleep", str(limit), app=app, image=h3.image(mirror.image()),
            region=modal_region(regions), gpu="RTX-PRO-6000" if gpu else None,
            cpu=4, memory=(16384, 65536), timeout=limit,
        )
    try:
        print("SANDBOX", sb.object_id, flush=True)
        yield sb
    finally:
        sb.terminate()
        print("SANDBOX_TERMINATED", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "preflight", "accept"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile", choices=("orbit", "camera-motion"), default="orbit")
    add_cli_args(parser)
    args = parser.parse_args(argv)
    regions = cli_regions(args)
    confirmed = region_confirmed(args, regions)
    h3.profile_files(args.profile)
    if args.mode == "plan":
        print(f"{args.profile} -> 16 PNG views -> WorldMirror 2.0 -> fVDB mesh.ply; compute candidates: " + ",".join(regions))
        return
    if args.mode == "accept":
        if not (confirmed and args.reference and args.output):
            parser.error("accept requires license/placement confirmation, reference and new output")
        if args.output.exists():
            parser.error("output must be new")
        from PIL import Image
        with Image.open(args.reference) as image:
            if image.format != "PNG" or image.size != (768, 768):
                parser.error("expected a 768x768 PNG")
            image.verify()
    with shared_runtime(False, regions) as cpu:
        h3.run("preflight", profile=args.profile, sandbox=cpu, regions=regions)
        mirror.run("preflight", sandbox=cpu, regions=regions)
    if args.mode == "accept":
        views = args.output / "h3"
        with shared_runtime(True, regions) as gpu:
            h3.run("accept", output=views, reference=args.reference,
                   confirmed=True, profile=args.profile, sandbox=gpu, regions=regions)
            mirror.run("accept", inputs=views, output=args.output / "world",
                       confirmed=True, sandbox=gpu, regions=regions)


if __name__ == "__main__":
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
    main()
