"""Call upstream ComfyUI geometry node implementations and native texture pipeline."""
import gc
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
from time import perf_counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch
from .contracts import alpha_image, inspect_glb, FACE_LIMIT
from .stage import ROOT, directory, require_ready

SRC=Path("/opt/Kandinsky3D")
BLENDER="/opt/blender-4.5.18-linux-x64/blender"


def run(mode, image_bytes, mesh_bytes, run_id, seed, commit):
    import sys
    import tempfile
    import shutil
    # Reuse architecture-specific FlexGEMM tuning across containers, seeded
    # from the pinned upstream package's supplied cache on the first call.
    cache=ROOT/"autotune"/"py312-cu128-t271-sm120-b1965ad"/"autotune_cache.json"
    cache.parent.mkdir(parents=True,exist_ok=True)
    if not cache.exists():
        bundled=Path.home()/".flex_gemm"/"autotune_cache.json"
        if bundled.is_file(): shutil.copyfile(bundled,cache)
    os.environ["FLEX_GEMM_AUTOTUNE_CACHE_PATH"]=str(cache)
    import numpy as np
    import torch
    import trimesh
    from kandinsky3d.ops import custom_ops
    import libmesh, libsparse, librope, librepair_ops  # Provenance/image imports precede allocation.
    from kandinsky3d import Kandinsky3DTexturePipeline
    from kandinsky3d.pipelines.kandinsky3d_texture import pipeline_kandinsky3d_texture as texmod
    from kandinsky3d.rendering import blender as blender_bridge
    from .render_control import guarded_renderer, validate_conditioning
    from .contracts import plan
    os.environ["KANDI_RENDER_DEVICE"]="CUDA"  # No silent CPU fallback in paid execution.
    device=torch.cuda.get_device_name()
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_capability()!=(12,0) or "RTX PRO 6000" not in device:
        raise RuntimeError(f"unexpected GPU: {device}")
    if torch.__version__!="2.7.1+cu128" or torch.version.cuda!="12.8":
        raise RuntimeError("unexpected CUDA wheel ABI")
    require_ready(mode)
    image=alpha_image(image_bytes)
    out=ROOT/"outputs"/run_id
    out.mkdir(parents=True,exist_ok=False)
    report={**plan(mode),"run_id":run_id,"actual_gpu":device,"sm":"120","torch":str(torch.__version__),
            "seed":seed,"input_sha256":hashlib.sha256(image_bytes).hexdigest(),
            "geo_dtype":"FP16","tex_dtype":"BF16","stage_s":{},"files":{}}
    def emit():
        (out/"receipt.json").write_text(json.dumps(report,indent=2))
        commit()
    @contextmanager
    def timed(name):
        torch.cuda.synchronize()
        t=perf_counter()
        try: yield
        finally:
            torch.cuda.synchronize()
            report["stage_s"][name]=round(perf_counter()-t,4)
    def save(name,mesh,pbr):
        with timed(name+"_export"):
            data=mesh.export(file_type="glb")
            info=inspect_glb(data,pbr=pbr)
            (out/(name+".glb")).write_bytes(data)
            report["files"][name+".glb"]=info
    def no_build(*args,**kw):
        raise RuntimeError("native wheel missing; rebuild CPU image, not on a paid GPU")
    def wrap(name, fn):
        def called(*a,**kw):
            with timed(name):
                result=fn(*a,**kw)
                if name=="render":
                    report["render_passes"]=validate_conditioning(result,kw.get("resolution",512))
                return result
        return called
    torch.cuda.reset_peak_memory_stats()
    import subprocess
    from threading import Thread
    smi=subprocess.Popen(["nvidia-smi","--id=0","--query-gpu=memory.used","--format=csv,noheader,nounits",
                          "--loop-ms=500"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
    nvml_peak=[None]
    def sample():
        for line in smi.stdout:
            value=line.strip()
            if value.isdigit(): nvml_peak[0]=max(nvml_peak[0] or 0,int(value))
    reader=Thread(target=sample,daemon=True)
    reader.start()
    t=perf_counter()
    try:
        with patch.object(custom_ops,"load_ext",no_build), guarded_renderer(blender_bridge):
            if mode in ("geo","both"):
                # Real CUDA dispatch, not a mock. Fail before loading any model
                # if a native extension or the official Comfy node API fails.
                with timed("gpu_native_probe"):
                    import flex_gemm
                    p=torch.tensor([[.25,.25,.25],[.75,.75,.75]],device="cuda",dtype=torch.float32)
                    sparse,count=libsparse.pcd_knn(p,p,1,.1)
                    voxels=libmesh.voxels_from_points(p,8)
                    half=torch.ones((1,1,8),device="cuda",dtype=torch.float16)
                    swiglu=librope.swiglu(half,half)
                    edges=librepair_ops.boundary_edges_cuda(torch.tensor([[0,1,2]],device="cuda",dtype=torch.int64))
                    torch.cuda.synchronize()
                    if count.tolist()!=[1,1] or sparse.flatten().tolist()!=[0,1] or int(voxels.sum())!=2 or edges.shape!=(3,2):
                        raise RuntimeError("Kandinsky native kernel fixture mismatch")
                    if not torch.allclose(swiglu,torch.nn.functional.silu(half),atol=0.002,rtol=0.002):
                        raise RuntimeError("Kandinsky SwiGLU CUDA fixture mismatch")
                    report["gpu_native_probes"]=["pcd_knn","voxels_from_points","swiglu","boundary_edges"]
                with timed("comfy_node_probe"):
                    sys.path.insert(0,"/opt/ComfyUI")
                    spec=importlib.util.spec_from_file_location("official_kandi_nodes",SRC/"comfyui/__init__.py")
                    nodes=importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(nodes)
                    if nodes.LoadKandinsky3D.define_schema().node_id!="LoadKandinsky3D" or nodes.GenerateKandinsky3DMesh.define_schema().node_id!="GenerateKandinsky3DMesh":
                        raise RuntimeError("official Comfy node schema mismatch")
                    report["comfy_runtime_schemas"]=2
            if mode in ("tex","both"):
                # Before loading model weights, validate the same candidate
                # Cycles backend and all six trained views at low resolution.
                with timed("renderer_probe"), tempfile.TemporaryDirectory() as tmp:
                    box=trimesh.creation.box()
                    box.visual=trimesh.visual.texture.TextureVisuals(uv=np.zeros((len(box.vertices),2)))
                    fixture=texmod.render_six_view(box,tmp,blender_path=BLENDER,resolution=32,timeout_seconds=90)
                    report["renderer_probe"]=validate_conditioning(fixture,32,fixture=True)
            if mode in ("geo","both"):
                with timed("geo_load"):
                    from kandinsky3d import Kandinsky3DGeometryPipeline
                    from functools import partial
                    # Bypass repeated pageable host staging in the pinned
                    # loader. On 96GiB keep the geometry stages resident,
                    # but release them before the separate texture DiT.
                    load=partial(Kandinsky3DGeometryPipeline.from_pretrained,pinned_cpu_offload=False,local_files_only=True)
                    with patch.object(Kandinsky3DGeometryPipeline,"from_pretrained",load):
                        pipe=nodes.LoadKandinsky3D.execute(str(directory("geo")),str(directory("dino"))).result[0]
                    pipe.to("cuda")
                    report["geo_placement"]="cuda-resident"
                rgba=torch.from_numpy(np.array(image)).float().div_(255).unsqueeze(0)
                with timed("geo_generate"):
                    mesh=nodes.GenerateKandinsky3DMesh.execute(pipe,rgba[:,:,:,:3],1-rgba[:,:,:,3],
                         seed,target_faces=FACE_LIMIT if mode=="both" else 0).result[0]
                save("geometry",mesh,False)
                # Do not hold geo, DINO and the BF16 texture DiT on CUDA at the same time.
                del pipe, rgba
                gc.collect()
                torch.cuda.empty_cache()
                if mode=="both": emit()  # checkpoint geo before riskier UV/render stage
            else:
                info=inspect_glb(mesh_bytes)
                if info["triangles"]>FACE_LIMIT: raise ValueError("texture mesh exceeds explicit 150k-face budget")
                scene=trimesh.load(io.BytesIO(mesh_bytes),file_type="glb",force="scene",process=False)
                mesh=scene.to_geometry()
            if mode in ("tex","both"):
                if not isinstance(mesh,trimesh.Trimesh) or not 0<len(mesh.faces)<=FACE_LIMIT:
                    raise ValueError("invalid or >150k-face texture mesh; keep geometry, do not silently decimate")
                with timed("tex_load"):
                    tex=Kandinsky3DTexturePipeline.from_pretrained(str(directory("tex")),torch_dtype=torch.bfloat16,local_files_only=True)
                    tex.to("cuda")
                with ExitStack() as stack:
                    for obj,attr,label in ((texmod,"prepare_mesh_uv","uv"),(texmod,"render_six_view","render"),
                                            (tex,"generate_texture_maps","tex_diffusion"),(texmod,"run_def","bake")):
                        stack.enter_context(patch.object(obj,attr,wrap(label,getattr(obj,attr))))
                    result=tex(image,mesh,generator=torch.Generator(device="cuda").manual_seed(seed),blender_path=BLENDER,
                               xatlas_timeout_seconds=120,render_timeout_seconds=180)
                if len(result.mesh.faces)!=len(mesh.faces):
                    raise ValueError("texturing changed triangle count")
                save("textured",result.mesh,True)
        report["status"]="ok"
    except BaseException as e:
        report.update(status="failed",error=f"{type(e).__name__}: {e}"[:2048])
        raise
    finally:
        smi.terminate()
        try: smi.wait(timeout=3)
        except subprocess.TimeoutExpired: smi.kill(); smi.wait()
        reader.join(timeout=2)
        report["device_peak_mib_sampled_500ms"]=nvml_peak[0]
        report["compute_wall_s"]=round(perf_counter()-t,4)
        report["torch_peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
        report["torch_peak_reserved_bytes"]=torch.cuda.max_memory_reserved()
        emit()
    return report
