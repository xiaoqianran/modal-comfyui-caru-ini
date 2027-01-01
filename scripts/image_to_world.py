"""Run from repository root with python -m scripts.image_to_world."""
import argparse
from pathlib import Path

from scripts import world_orbit_sandbox as h3
from fvdb_mesh import worldmirror2_sandbox as mirror


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "preflight", "accept"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile", choices=("orbit", "camera-motion"), default="orbit")
    parser.add_argument("--confirm-licensed-jp-and-china-local", action="store_true")
    args = parser.parse_args(argv)
    h3.profile_files(args.profile)
    if args.mode == "plan":
        print(f"{args.profile} -> 16 PNG views -> WorldMirror 2.0 -> fVDB mesh.ply")
        return
    if args.mode == "accept":
        if not (args.confirm_licensed_jp_and_china_local and args.reference and args.output):
            parser.error("accept requires license/placement confirmation, reference and new output")
        if args.output.exists():
            parser.error("output must be new")
        from PIL import Image
        with Image.open(args.reference) as image:
            if image.format != "PNG" or image.size != (768, 768):
                parser.error("expected a 768x768 PNG")
            image.verify()
    h3.run("preflight", profile=args.profile)
    mirror.run("preflight")
    if args.mode == "accept":
        views = args.output / "h3"
        h3.run("accept", output=views, reference=args.reference, confirmed=True, profile=args.profile)
        mirror.run("accept", inputs=views, output=args.output / "world", confirmed=True)


if __name__ == "__main__":
    main()
