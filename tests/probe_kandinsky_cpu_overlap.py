"""Real pinned-upstream CPU-only A/B; no CUDA, Modal or model weights.

Uses upstream xatlas, UV raster/graph, Blender 5.3.1 and full DEF projection.
The only fake data is the intentional synthetic five-channel view texture.
"""
import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import perf_counter

import numpy as np
import trimesh
import torch

from kandinsky3d_lane.arch_adapter import sm89_renderer
from kandinsky3d_lane.cpu_stage import CpuStage,mesh_sha,unpack_graph
from kandinsky3d_lane.patch_blender import patch_renderer
from kandinsky3d_lane.stabilize_blender_bytecode import stabilize_bridge
from kandinsky3d_lane.render_control import guarded_renderer,validate_conditioning

def fixture():
    mesh=trimesh.creation.icosphere(subdivisions=3,radius=.35)
    mesh.vertices*=np.array([1.6,1.05,.9])
    extra=trimesh.creation.box(extents=(.12,.2,.15))
    extra.apply_translation((.55,0,.2))
    return trimesh.util.concatenate([mesh,extra])

def setup_source(upstream,temp):
    # Local CPU harness imports the exact pinned source modules without loading
    # the neural-network package __init__.py or installing GPU-only libraries.
    package=temp/"kandinsky3d"
    package.mkdir()
    (package/"__init__.py").touch()
    for name in ("uv_utils.py","uv_xatlas_worker.py","texture_projection.py","texture_projection_ops.py"):
        shutil.copyfile(upstream/name,package/name)
    sys.path.insert(0,str(temp))
    os.environ["PYTHONPATH"]=str(temp)+os.pathsep+str(Path(__file__).resolve().parents[1])+os.pathsep+os.environ.get("PYTHONPATH","")
    return importlib.import_module("kandinsky3d.uv_utils"),importlib.import_module("kandinsky3d.texture_projection")

def render(upstream,renderer,prepared,dirpath,resolution,l40=False):
    directory=dirpath/("l40s" if l40 else "pro6000")
    directory.mkdir()
    for name in ("blender.py","blender_six_view.py"):
        shutil.copyfile(upstream/"rendering"/name,directory/name)
    patch_renderer(directory)
    stabilize_bridge(directory/"blender.py")
    if l40:
        p=directory/"blender_six_view.py";p.write_text(sm89_renderer(p.read_text("utf-8")),encoding="utf-8")
    spec=importlib.util.spec_from_file_location("probe_"+directory.name,directory/"blender.py")
    bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
    os.environ["KANDI_RENDER_DEVICE"]="CPU"
    with guarded_renderer(bridge):
        passes=bridge.render_six_view(prepared,directory,blender_path=renderer,resolution=resolution,timeout_seconds=90)
    validate_conditioning(passes,resolution,fixture=True)
    return passes

def assert_passes_equal(a,b):
    r={}
    for i,(v1,v2,n1,n2,p1,p2) in enumerate(zip(a[0],b[0],a[1],b[1],a[2],b[2])):
        pairs={"depth":(v1["depth"],v2["depth"]),"position":(p1,p2),"normal":(n1,n2),
               "cosine":(v1["cosine"],v2["cosine"]),"world_to_camera":(v1["world_to_camera"],v2["world_to_camera"])}
        r[str(i)]={k:float(np.max(np.abs(x-y))) for k,(x,y) in pairs.items()}
        assert all(value==0 for value in r[str(i)].values()),r
    return r

def run(args):
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    torch.set_num_threads(4)
    source=fixture() if args.mesh is None else trimesh.load(args.mesh,force="scene",process=False).to_geometry()
    with tempfile.TemporaryDirectory(prefix="kandi-cpu-ab-") as tmp:
        tmp=Path(tmp)
        uv,projection=setup_source(args.upstream,tmp)
        started=perf_counter()
        baseline,base_validation=uv.prepare_mesh_uv(source,args.uv_resolution,work_dir=tmp,xatlas_timeout_seconds=120)
        base_uv_s=perf_counter()-started
        report={"faces":len(source.faces),"resolution":args.uv_resolution,"baseline_uv_s":base_uv_s,
                "source_sha256":mesh_sha(source),"cpu_overlap":{}}
        start=perf_counter()
        with CpuStage(source,args.uv_resolution,report["cpu_overlap"]) as stage:
            candidate,validation=stage.uv(source,args.uv_resolution)
            report["uv_candidate_wait_s"]=perf_counter()-start
            uv.validate_preserved_surface(source,candidate)
            report["independent_xatlas_same_atlas"]=mesh_sha(baseline,with_uv=True)==mesh_sha(candidate,with_uv=True)
            # Compare the raster/F2 context on the exact candidate atlas, so
            # xatlas's possible chart/packing nondeterminism cannot bias A/B.
            t=perf_counter()
            v,n,_=projection.blender_normalized_geometry(candidate)
            expected,raster_stats=projection.rasterize_uv_surface(candidate,v,n,args.uv_resolution)
            context=projection.build_f2_context(candidate,expected)
            report["baseline_raster_context_s"]=perf_counter()-t
            arrays,receipt=stage._wait("def")
            for key,value in expected.items():assert np.array_equal(value,arrays[key]),key
            for key in ("faces","vertices","uv","domain","labels","stats"):
                assert np.array_equal(context[key],arrays["context_"+key]),key
            assert receipt["raster_stats"]==raster_stats
            assert unpack_graph(arrays)==context["graph"]
            report["cpu_overlap"]["def_artifact"]=receipt
            report["raster_context_exact"]=True
            if not args.prepare_only:
                a=render(args.upstream,args.blender,candidate,tmp,args.render_resolution)
                b=render(args.upstream,args.blender,candidate,tmp,args.render_resolution,l40=True)
                report["aov_max_abs"]=assert_passes_equal(a,b)
                views=[]
                for i,pos in enumerate(a[2]):
                    mat=np.stack((.2+.5*np.clip(pos[...,0]+.5,0,1),
                                  .1+.7*np.clip(pos[...,1]+.5,0,1)),axis=-1)
                    color=np.clip(pos+.5,0,1)*.8+.01*i
                    views.append(np.concatenate((color,mat),axis=-1).astype(np.float32))
                if args.capture:
                    from kandinsky3d_lane.def_replay import capture_inputs,capture_outputs,capture_stage_artifacts
                    capture_inputs(args.capture,projection,candidate,views,a[0],args.uv_resolution,
                                   view_weights=[1.]*6,kind="synthetic_fixture",source_device="cpu")
                    capture_stage_artifacts(args.capture,stage.directory)
                t=perf_counter()
                expected_img,expected_obs,_=projection.run_def(candidate,views,a[0],args.uv_resolution,torch.device("cpu"),[1.]*6)
                report["baseline_def_s"]=perf_counter()-t
                if args.capture: capture_outputs(args.capture,expected_img,expected_obs)
                t=perf_counter()
                with stage.bind_projection(projection):
                    actual_img,actual_obs,_=projection.run_def(candidate,views,b[0],args.uv_resolution,torch.device("cpu"),[1.]*6)
                report["candidate_def_s"]=perf_counter()-t
                assert expected_obs.any() and np.array_equal(expected_obs,actual_obs)
                delta=np.abs(expected_img.astype(np.int16)-actual_img.astype(np.int16))
                report["pbr_max_abs_per_channel"]=delta.max(axis=(0,1)).tolist()
                report["pbr_different_values"]=int(np.count_nonzero(delta))
                report["observed_texels"]=int(expected_obs.sum())
                assert delta.max()==0
            report["pass"]=True
        return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--blender")
    p.add_argument("--mesh",type=Path)
    p.add_argument("--uv-resolution",type=int,default=128)
    p.add_argument("--render-resolution",type=int,default=128)
    p.add_argument("--prepare-only",action="store_true")
    p.add_argument("--capture",type=Path,help="optional exact private synthetic DEF capture")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.capture and a.prepare_only:p.error("capture requires full synthetic DEF fixture")
    if not a.prepare_only and not a.blender:p.error("--blender required for PBR A/B")
    report=run(a)
    a.out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
