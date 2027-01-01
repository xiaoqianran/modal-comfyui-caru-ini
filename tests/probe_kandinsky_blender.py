"""Optional local CPU-only conditioning regression, no network/Modal.

Run with Python + trimesh, numpy, Pillow, OpenEXR, and the verified official
Linux Blender installations. Uses the pinned upstream renderer source checkout.
"""
import argparse
import importlib.util
import json
import os
import py_compile
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

import numpy as np
import trimesh
from kandinsky3d_lane.patch_blender import patch_renderer
from kandinsky3d_lane.stabilize_blender_bytecode import stabilize_bridge
from kandinsky3d_lane.render_control import guarded_renderer, validate_conditioning


def run_version(upstream, binary, resolution):
    with tempfile.TemporaryDirectory(prefix="kandi-cpu-fixture-") as tmp:
        tmp=Path(tmp)
        for name in ("blender.py","blender_six_view.py"):
            shutil.copyfile(upstream/name,tmp/name)
        # Reproduce pip's possible unchecked source cache before patching.
        py_compile.compile(str(tmp/"blender.py"),doraise=True,
                           invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
        patch_renderer(tmp)
        stabilize_bridge(tmp/"blender.py")
        spec=importlib.util.spec_from_file_location("kandi_fixture_bridge",tmp/"blender.py")
        bridge=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        mesh=trimesh.creation.box(extents=(.6,.8,1.0))
        mesh.visual=trimesh.visual.texture.TextureVisuals(uv=np.zeros((len(mesh.vertices),2)))
        start=perf_counter()
        # Explicitly CPU-only: this test does not initialize a CUDA renderer.
        os.environ["KANDI_RENDER_DEVICE"]="CPU"
        with guarded_renderer(bridge):
            rendered, normals, positions=bridge.render_six_view(mesh,tmp,blender_path=binary,
                                                              resolution=resolution,timeout_seconds=90)
        validate_conditioning((rendered,normals,positions),resolution,fixture=True)
        return rendered,normals,positions,perf_counter()-start


def compare(first,second):
    a,an,ap,sa=first
    b,bn,bp,sb=second
    summary={"baseline_cpu_s":sa,"candidate_cpu_s":sb,"views":[]}
    for i in range(6):
        hit_a=np.linalg.norm(ap[i],axis=-1)>1e-5
        hit_b=np.linalg.norm(bp[i],axis=-1)>1e-5
        both=hit_a & hit_b
        union=hit_a | hit_b
        if not both.any() or not union.any():
            raise ValueError("empty render")
        def p95(x,y,mask=both):
            return float(np.percentile(np.abs(x-y)[mask],95))
        passes={"position":(ap[i],bp[i]),"normal":(an[i],bn[i]),
                "depth":(a[i]["depth"],b[i]["depth"]),"cosine":(a[i]["cosine"],b[i]["cosine"]),
                "camera":(a[i]["world_to_camera"],b[i]["world_to_camera"])}
        r={"view":i,"mask_iou":float(both.sum()/union.sum()),
           "position_p95":p95(ap[i],bp[i]),"normal_p95":p95(an[i],bn[i]),
           "depth_p95":p95(a[i]["depth"],b[i]["depth"]),
           "cosine_p95":p95(a[i]["cosine"],b[i]["cosine"]),
           "camera_max_abs":float(np.max(np.abs(a[i]["world_to_camera"]-b[i]["world_to_camera"]))),
           "all_passes_exact":all(np.array_equal(x,y) for x,y in passes.values()),
           "max_abs_by_pass":{k:float(np.max(np.abs(x-y))) for k,(x,y) in passes.items()},
           "differing_values_by_pass":{k:int(np.count_nonzero(x!=y)) for k,(x,y) in passes.items()}}
        summary["views"].append(r)
    # These are only tiny synthetic CPU fixture checks, not GPU render quality
    # or any validation of generated 3D assets.
    summary["pass"]=all(x["mask_iou"]>=.999 and x["camera_max_abs"]<=1e-5 and
                        all(value<=1e-3 for key,value in x["max_abs_by_pass"].items() if key!="camera")
                        for x in summary["views"])
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--upstream",type=Path,required=True,help="pinned kandinsky3d/rendering dir")
    parser.add_argument("--baseline",required=True)
    parser.add_argument("--candidate",required=True)
    parser.add_argument("--resolution",type=int,default=32)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    report=compare(run_version(args.upstream,args.baseline,args.resolution),
                   run_version(args.upstream,args.candidate,args.resolution))
    args.out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    if not report["pass"]: raise SystemExit(1)


if __name__=="__main__":
    main()
