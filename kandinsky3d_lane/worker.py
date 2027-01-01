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
BLENDER="/opt/blender-5.3.1-linux-x64/blender"


def host_memory():
    """Linux worker memory evidence, not a pricing measurement."""
    import resource
    self_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    child_rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024
    result={"self_maxrss_bytes":self_rss,"reaped_child_maxrss_bytes":child_rss,
            "cgroup_current_bytes":None,"cgroup_peak_bytes":None,"cgroup_source":None}
    root=Path("/sys/fs/cgroup")
    try:
        entry=next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::"))
        group=root/entry.lstrip("/")
        # In a namespaced container, the mount may already be rooted at the
        # process cgroup. Only use a visible v2 memory-controller file.
        if not (group/"memory.current").is_file():
            group=root
            result["cgroup_source"]="mounted-root"
        else: result["cgroup_source"]="process-cgroup"
        for label,name in (("cgroup_current_bytes","memory.current"),("cgroup_peak_bytes","memory.peak")):
            try: result[label]=int((group/name).read_text().strip())
            except (OSError,ValueError): pass
    except (OSError,StopIteration): pass
    return result


def _check_fa2(torch):
    """Actual ragged FlashAttention2 CUDA dispatch vs per-sequence FP32 SDPA."""
    import torch.nn.functional as F
    from flash_attn import flash_attn_varlen_func, flash_attn_varlen_qkvpacked_func
    out={}
    cu=torch.tensor([0,3,8],dtype=torch.int32,device="cuda")
    grid=torch.arange(8*2*64,device="cuda",dtype=torch.float32).reshape(8,2,64)
    for dtype in (torch.float16,torch.bfloat16):
        q=(grid.sin()*.4).to(dtype)
        k=(grid.cos()*.5).to(dtype)
        v=((grid*.031).sin()).to(dtype)
        result=flash_attn_varlen_func(q,k,v,cu,cu,5,5,dropout_p=0.0,causal=False)
        packed=flash_attn_varlen_qkvpacked_func(torch.stack((q,k,v),dim=1),cu,5,dropout_p=0.0,causal=False)
        refs=[]
        for start,end in ((0,3),(3,8)):
            refs.append(F.scaled_dot_product_attention(
                q[start:end].float().transpose(0,1)[None],
                k[start:end].float().transpose(0,1)[None],
                v[start:end].float().transpose(0,1)[None])[0].transpose(0,1))
        ref=torch.cat(refs)
        deltas=[float((x.float()-ref).abs().max()) for x in (result,packed)]
        if not all(torch.isfinite(x).all() for x in (result,packed)) or max(deltas)>.01:
            raise RuntimeError(f"FlashAttention CUDA fixture mismatch {dtype}: {deltas}")
        out[str(dtype)]={"varlen":deltas[0],"qkvpacked":deltas[1]}
    return out


def run(mode, image_bytes, mesh_bytes, run_id, seed, commit, *, gpu_name="RTX-PRO-6000",
        optimization="baseline",reproducible=False):
    import sys
    import tempfile
    import shutil
    # Reuse architecture-specific FlexGEMM tuning across containers, seeded
    # from the pinned upstream package's supplied cache on the first call.
    from .contracts import gpu_profile,cache_keys,validate_gpu,plan
    spec=gpu_profile(gpu_name)
    plan(mode,gpu_name,optimization)
    cache=ROOT/"autotune"/cache_keys(gpu_name)[1]/"autotune_cache.json"
    cache.parent.mkdir(parents=True,exist_ok=True)
    if not cache.exists():
        bundled=Path.home()/".flex_gemm"/"autotune_cache.json"
        if bundled.is_file(): shutil.copyfile(bundled,cache)
    os.environ["FLEX_GEMM_AUTOTUNE_CACHE_PATH"]=str(cache)
    import numpy as np
    import torch
    device=torch.cuda.get_device_name()
    validate_gpu(gpu_name,torch.cuda.device_count(),device,torch.cuda.get_device_capability())
    total_memory=torch.cuda.get_device_properties(0).total_memory
    if total_memory < (90 if gpu_name=="RTX-PRO-6000" else 40)*2**30:
        raise RuntimeError(f"unexpected device memory for {gpu_name}: {total_memory}")
    if torch.__version__!="2.7.1+cu128" or torch.version.cuda!="12.8":
        raise RuntimeError("unexpected CUDA wheel ABI")
    import trimesh
    from kandinsky3d.ops import custom_ops
    import libmesh, libsparse, librope, librepair_ops  # Provenance/image imports precede allocation.
    from kandinsky3d import Kandinsky3DTexturePipeline
    from kandinsky3d.pipelines.kandinsky3d_texture import pipeline_kandinsky3d_texture as texmod
    from kandinsky3d.rendering import blender as blender_bridge
    from .render_control import guarded_renderer, validate_conditioning
    os.environ["KANDI_RENDER_DEVICE"]="CUDA"  # No silent CPU fallback in paid execution.
    require_ready(mode)
    image=alpha_image(image_bytes)
    out=ROOT/"outputs"/run_id
    out.mkdir(parents=True,exist_ok=False)
    report={**plan(mode,gpu_name,optimization),"run_id":run_id,"actual_gpu":device,"sm":spec["sm"],"torch":str(torch.__version__),
            "device_total_memory_bytes":total_memory,"global_texture_seed":seed if reproducible else None,
            "seed":seed,"input_sha256":hashlib.sha256(image_bytes).hexdigest(),
            "geo_dtype":"FP16","tex_dtype":"BF16","stage_s":{},"host_phase_memory":{},"files":{},
            "host_memory_requested_mib":16384,"host_memory_limit_mib":65536}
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
            report["host_phase_memory"][name]=host_memory()
    def save(name,mesh,pbr):
        with timed(name+"_export"):
            data=mesh.export(file_type="glb")
            info=inspect_glb(data,pbr=pbr)
            (out/(name+".glb")).write_bytes(data)
            report["files"][name+".glb"]=info
    def no_build(*args,**kw):
        raise RuntimeError("native wheel missing; rebuild CPU image, not on a paid GPU")
    cpu_stage=None
    def wrap(name, fn):
        def called(*a,**kw):
            if cpu_stage: cpu_stage.check()
            with timed(name):
                result=fn(*a,**kw)
                if name=="render":
                    report["render_passes"]=validate_conditioning(result,kw.get("resolution",512))
                if cpu_stage: cpu_stage.check()
                return result
        return called
    torch.cuda.reset_peak_memory_stats()
    import subprocess
    from threading import Thread
    smi=subprocess.Popen(["nvidia-smi","--id=0","--query-gpu=memory.used","--format=csv,noheader,nounits",
                          "--loop-ms=500"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
    nvml_peak=[None]
    host_current_peak=[None]
    def sample():
        for line in smi.stdout:
            value=line.strip()
            if value.isdigit():
                nvml_peak[0]=max(nvml_peak[0] or 0,int(value))
                current=host_memory()["cgroup_current_bytes"]
                if current is not None: host_current_peak[0]=max(host_current_peak[0] or 0,current)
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
                if gpu_name=="L40S":
                    with timed("fa2_probe"):
                        report["fa2_fp32_max_abs"]=_check_fa2(torch)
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
                with ExitStack() as stack:
                    if optimization=="cpu-overlap":
                        from .cpu_stage import CpuStage
                        from kandinsky3d import texture_projection as projection
                        report["cpu_overlap"]={}
                        # Launch CPU UV after geo release, before loading tex.
                        # Keep one GPU and one locally bounded CPU process.
                        cpu_stage=stack.enter_context(CpuStage(mesh,2048,report["cpu_overlap"]))
                        stack.enter_context(patch.object(texmod,"prepare_mesh_uv",cpu_stage.uv))
                        stack.enter_context(cpu_stage.bind_projection(projection))
                    with timed("tex_load"):
                        tex=Kandinsky3DTexturePipeline.from_pretrained(str(directory("tex")),torch_dtype=torch.bfloat16,local_files_only=True)
                        tex.to("cuda")
                    if cpu_stage:
                        cpu_stage.check()
                        if tex.config.uv_resolution!=2048:
                            raise RuntimeError("pinned texture checkpoint atlas resolution changed")
                        # Check independently failed CPU work between denoising
                        # steps, rather than spending the rest of a GPU request.
                        original_progress=tex.progress_bar
                        def checked_progress(iterable=None,total=None):
                            progress=original_progress(iterable=iterable,total=total)
                            if iterable is None: return progress
                            def iterate():
                                try:
                                    for item in progress:
                                        cpu_stage.check()
                                        yield item
                                finally:
                                    progress.close()
                            return iterate()
                        stack.enter_context(patch.object(tex,"progress_bar",checked_progress))
                    for obj,attr,label in ((texmod,"prepare_mesh_uv","uv"),(texmod,"render_six_view","render"),
                                            (tex,"generate_texture_maps","tex_diffusion"),(texmod,"run_def","bake")):
                        stack.enter_context(patch.object(obj,attr,wrap(label,getattr(obj,attr))))
                    # Opt-in fair A/B: upstream VAE posteriors use global RNG
                    # as well as the explicit diffusion generator.
                    if reproducible: torch.manual_seed(seed)
                    result=tex(image,mesh,generator=torch.Generator(device="cuda").manual_seed(seed),blender_path=BLENDER,
                               xatlas_timeout_seconds=120,render_timeout_seconds=180)
                cpu_stage=None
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
        report["host_memory_final"]=host_memory()
        report["host_cgroup_current_peak_sampled_500ms_bytes"]=host_current_peak[0]
        report["compute_wall_s"]=round(perf_counter()-t,4)
        report["torch_peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
        report["torch_peak_reserved_bytes"]=torch.cuda.max_memory_reserved()
        emit()
    return report
