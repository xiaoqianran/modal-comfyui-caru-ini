"""Explicit allowed-region gate for the restricted H3/WM2 media pipeline only.

These are compute candidates, not verified availability or a grant of rights.
Ordinary ComfyUI deployments use a separate global-default setting.
"""
import os

# These Modal region selectors do not include US, EU, UK or South Korea.
# Schedule across the permitted candidates, not unbounded global placement.
# Actual region aliases other than JP/AWS remain unverified.
DEFAULT = ("jp", "ap-southeast", "ap-south", "au", "in", "ca")
ALLOWED = frozenset(DEFAULT)


def world_regions(value=None):
    if value is None:
        value = os.getenv("WORLD_COMPUTE_REGIONS", ",".join(DEFAULT))
    parts = value.split(",") if isinstance(value, str) else value
    regions = tuple(dict.fromkeys(str(part).strip().lower() for part in parts))
    if not regions or not set(regions) <= ALLOWED:
        raise ValueError("WORLD_COMPUTE_REGIONS must explicitly select permitted regions: "
                         + ", ".join(sorted(ALLOWED)))
    return regions


def modal_region(regions):
    regions = world_regions(regions)
    return regions[0] if len(regions) == 1 else list(regions)


def check_placement(regions, actual, provider):
    regions = world_regions(regions)
    if actual in regions:
        return actual
    # Strict jp selection + AWS's actually observed Tokyo alias. Never accept
    # broad ap or an ap-northeast report with no explicit jp selection.
    if actual == "ap-northeast" and "jp" in regions and provider == "CLOUD_PROVIDER_AWS":
        return actual
    raise RuntimeError("unexpected placement; no restricted model or media access")


def check_sandbox(sb, regions):
    process = sb.exec("sh", "-c", 'printf "%s\\n%s\\n" "$MODAL_REGION" "$MODAL_CLOUD_PROVIDER"')
    rows = process.stdout.read().splitlines()
    if process.wait() or len(rows) != 2:
        raise RuntimeError("cannot verify actual Sandbox placement")
    return check_placement(regions, rows[0].strip(), rows[1].strip())


def worker_environment(regions):
    return {"WORLD_COMPUTE_REGIONS": ",".join(world_regions(regions))}


def check_worker():
    requested = os.getenv("WORLD_COMPUTE_REGIONS")
    if not requested:
        raise RuntimeError("unexpected placement; missing scoped request")
    return check_placement(requested, os.getenv("MODAL_REGION", ""),
                           os.getenv("MODAL_CLOUD_PROVIDER", ""))


def add_cli_args(parser):
    parser.add_argument("--world-regions", help="Explicit permitted comma-separated candidate regions; defaults to the permitted pool")
    parser.add_argument("--confirm-licensed-regions-and-china-local", action="store_true")
    parser.add_argument("--confirm-licensed-jp-and-china-local", action="store_true",
                        help="Legacy confirmation, valid only for jp")


def cli_regions(args):
    # Preserve the exact scope of old JP-only invocations, never silently
    # widen a previously specific confirmation.
    if (args.world_regions is None and "WORLD_COMPUTE_REGIONS" not in os.environ
            and args.confirm_licensed_jp_and_china_local
            and not args.confirm_licensed_regions_and_china_local):
        return ("jp",)
    return world_regions(args.world_regions)


def confirmed(args, regions):
    return (args.confirm_licensed_regions_and_china_local
            or (args.confirm_licensed_jp_and_china_local and world_regions(regions) == ("jp",)))
