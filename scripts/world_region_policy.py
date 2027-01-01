"""Shared deployment policy for the currently pinned H3 + WorldMirror licenses."""
import os

# Explicit Modal placement options; broad "ap" includes South Korea.
# ap-northeast is only accepted as the reported alias of explicitly pinned jp.
REGIONS = ("jp", "ap-southeast", "ap-south", "au", "in", "ca", "me", "sa", "af", "mx")
ALIASES = {"jp": ("ap-northeast",), "au": ("ap-southeast",),
           "in": ("ap-south",)}


def selected_regions():
    raw = os.environ.get("WORLD_REGIONS", ",".join(REGIONS))
    regions = tuple(dict.fromkeys(x.strip() for x in raw.split(",") if x.strip()))
    if not regions or any(x not in REGIONS for x in regions):
        raise ValueError("WORLD_REGIONS must be a nonempty subset of " + ",".join(REGIONS))
    return regions


def placement_options():
    regions = selected_regions()
    return {"region": list(regions), "env": {"WORLD_REGIONS": ",".join(regions)}}


def require_region(actual):
    allowed = set(selected_regions())
    for region in tuple(allowed):
        allowed.update(ALIASES.get(region, ()))
    if actual not in allowed:
        raise RuntimeError("unexpected placement; refuse processing: " + repr(actual))
    return actual
