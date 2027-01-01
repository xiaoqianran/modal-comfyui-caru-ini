"""Opt-in fixed-mesh, single-diffusion texture color diagnosis.

No normal runner default changes. Both DEF bakes use the same actual
predicted views, exact CPU-prepared atlas, and conditioning on one GPU.
"""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import hashlib
import io
import json
import re
import shutil
import struct

from .contracts import alpha_image,inspect_glb,FACE_LIMIT,LOCK
from .cpu_stage import CpuStage,bind_cached_projection,file_sha,mesh_sha,read_stage,write_stage,MAX_STAGE_BYTES
from .def_replay import capture_inputs,capture_outputs,_comparison
from .memory_probe import host_snapshot

BASE_IMAGE_ID="im-6vVSZirFiPKa2VBTn8bOAq"
BASE_PROFILE="yuqueaaa"
BASE_ENV="main"
FIXED_MESH_SHA="5cb3159434146001a7ddb7f7abd123935cec678478157897c9968913242054ef"
FIXED_IMAGE_SHA="1e284ff23629428940c5095cac4dbe8ffa161f748e3c71ecddf6984e01728535"
SEED=42
CPU_TIMEOUT=240
GPU_TIMEOUT=300
STARTUP_TIMEOUT=150
RESOLUTION=2048
QUALITY={"canvas_height":1536,"canvas_width":1024,"num_inference_steps":20,
         "guidance_scale":2.5,"material_guidance_scale":1.5,"n_rows":3,"n_cols":2,
         "uv_resolution":2048,"render_resolution":512,"align_image_to_mesh":True,"pbr_start":True}
PREP_NAMES=("uv.npz","uv.json","def.npz","def.json")


def plan():
    return {"mode":"fixed-texture-color","gpu":"L40S","expected_sm":"89","geometry_inference":0,
        "diffusion_calls":1,"same_gpu_def_bakes":2,"mesh_sha256":FIXED_MESH_SHA,"image_sha256":FIXED_IMAGE_SHA,
        "quality":QUALITY.copy(),"tex_dtype":"BF16","seed":SEED,
        "CPU":{"cores":4,"requested_mib":8192,"limit_mib":32768,"timeout_s":CPU_TIMEOUT,"startup_s":STARTUP_TIMEOUT},
        "GPU":{"cores":4,"requested_mib":16384,"limit_mib":65536,"timeout_s":GPU_TIMEOUT,"startup_s":STARTUP_TIMEOUT},
        "retries":0,"compute_region":None,"base_image_id":BASE_IMAGE_ID,"weights":LOCK["tex"]["id"]+"@"+LOCK["tex"]["revision"]}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def source_fingerprints():
    """Bind exact checked-out lane bytes across CPU and GPU imports."""
    folder=Path(__file__).resolve().parent
    return {str(p.relative_to(folder)).replace("\\","/"):file_sha(p)
            for p in sorted(folder.glob("*.py"))}


def array_sha(value):
    import numpy as np
    a=np.ascontiguousarray(value)
    h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def fixed_inputs(image_bytes,mesh_bytes):
    if _sha(image_bytes)!=FIXED_IMAGE_SHA or _sha(mesh_bytes)!=FIXED_MESH_SHA:
        raise ValueError("diagnostic must use exact prior PRO mesh and robot image")
    image=alpha_image(image_bytes)
    if image.size!=(1024,1024) or inspect_glb(mesh_bytes)["triangles"]!=FACE_LIMIT:
        raise ValueError("fixed fixture dimensions/face budget mismatch")
    return image


def load_source(mesh_bytes):
    import trimesh
    if _sha(mesh_bytes)!=FIXED_MESH_SHA:
        raise ValueError("wrong fixed mesh bytes")
    mesh=trimesh.load(io.BytesIO(mesh_bytes),file_type="glb",force="scene",process=False).to_geometry()
    if not isinstance(mesh,trimesh.Trimesh) or len(mesh.faces)!=FACE_LIMIT:
        raise ValueError("fixed texture-only mesh geometry mismatch")
    return mesh


def file_record(path):
    path=Path(path)
    n=path.stat().st_size
    if not 0<n<=MAX_STAGE_BYTES:
        raise RuntimeError("diagnostic artifact outside bounded size")
    return {"bytes":n,"sha256":file_sha(path)}


def verify_file(path,expected):
    if file_record(path)!=expected:
        raise RuntimeError("diagnostic artifact digest mismatch: "+str(Path(path).name))


def check_source_contract(path):
    """Fail before paid GPU if the pinned upstream capture hook sites drift."""
    import ast
    tree=ast.parse(Path(path).read_text("utf-8"))
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="Kandinsky3DTexturePipeline")
    funcs={x.name:x for x in cls.body if isinstance(x,ast.FunctionDef)}
    def calls(fn,match):
        return sum(isinstance(x,ast.Call) and match(x.func) for x in ast.walk(funcs[fn]))
    attr=lambda name:lambda x:isinstance(x,ast.Attribute) and x.attr==name
    name=lambda value:lambda x:isinstance(x,ast.Name) and x.id==value
    if (calls("generate_texture_maps",attr("_encode"))!=6 or calls("generate_texture_maps",name("randn_tensor"))!=1
        or calls("generate_texture_maps",attr("step"))!=1 or calls("__call__",name("run_def"))!=1
        or calls("__call__",name("prepare_mesh_uv"))!=1 or calls("__call__",name("render_six_view"))!=1
        or calls("__call__",attr("generate_texture_maps"))!=1):
        raise RuntimeError("pinned UV/diffusion/bake capture contract changed")
    return True


def prepare_mesh_artifacts(mesh,folder):
    """CPU only: compute one actual fixed atlas and DEF context, publish once."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    report={}
    t=perf_counter()
    with CpuStage(mesh,RESOLUTION,report) as stage:
        prepared,_=stage.uv(mesh,RESOLUTION)
        arrays,receipt=stage._wait("def")
        if receipt["prepared_sha256"]!=mesh_sha(prepared,with_uv=True) or receipt["uv_artifact_sha256"]!=stage.uv_receipt["sha256"]:
            raise RuntimeError("prepared DEF identity mismatch")
        stage.process.wait(timeout=5);stage.check()
        del arrays
        for name in PREP_NAMES:
            source=stage.directory/name
            dest=folder/name
            original=file_record(source);shutil.copyfile(source,dest);verify_file(dest,original)
        report["def_artifact"]=receipt
    report["prepared_wall_s"]=round(perf_counter()-t,5)
    return {"source_mesh_sha256":mesh_sha(mesh),"prepared_sha256":mesh_sha(prepared,with_uv=True),
        "resolution":RESOLUTION,"files":{name:file_record(folder/name) for name in PREP_NAMES},"metrics":report}


def load_preparation(projection,source,folder,receipt):
    """GPU reads exact CPU artifact, never recomputes xatlas."""
    import numpy as np
    import trimesh
    folder=Path(folder)
    if set(receipt["files"])!=set(PREP_NAMES) or receipt["source_mesh_sha256"]!=mesh_sha(source) or receipt["resolution"]!=RESOLUTION:
        raise RuntimeError("wrong CPU preparation provenance")
    for name in PREP_NAMES:verify_file(folder/name,receipt["files"][name])
    uv,ur=read_stage(folder,"uv");data,dr=read_stage(folder,"def")
    if (ur["source_sha256"]!=mesh_sha(source) or ur["prepared_sha256"]!=receipt["prepared_sha256"]
        or dr["prepared_sha256"]!=ur["prepared_sha256"] or dr["uv_artifact_sha256"]!=ur["sha256"]
        or ur["resolution"]!=RESOLUTION or dr["resolution"]!=RESOLUTION):
        raise RuntimeError("unbound fixed UV/DEF artifacts")
    prepared=source.copy()
    prepared.vertices=uv["vertices"];prepared.faces=uv["faces"]
    prepared.visual=trimesh.visual.texture.TextureVisuals(uv=uv["uv"])
    if (mesh_sha(prepared,with_uv=True)!=receipt["prepared_sha256"] or len(prepared.faces)!=len(source.faces)
        or not ur["upstream_validation"]["surface_preservation"]["triangle_geometry_equivalent"]
        or not ur["upstream_validation"]["validation"]["valid"]):
        raise RuntimeError("fixed UV changed source geometry or failed upstream validation")
    v,n,_=projection.blender_normalized_geometry(prepared)
    if not all(np.array_equal(x,a[k]) for a in (uv,data) for k,x in (("normalized_vertices",v),("normalized_normals",n))):
        raise RuntimeError("fixed CPU/GPU normalized geometry differs")
    return prepared,ur,data,dr


class DiffusionTrace:
    """Observe, do not alter actual VAE samples, RNG, noise and first sample."""
    def __init__(self):
        self.tensors={};self.tensor_info={};self.encode_inputs=[]
        self.positions=[];self.calls=0;self.noises=0;self.steps=0
    @staticmethod
    def _fingerprint(value):
        import torch
        cpu=value.detach().to(device="cpu",copy=True).contiguous()
        raw=cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
        return cpu,{"sha256":_sha(raw),"dtype":str(cpu.dtype),"shape":list(cpu.shape),"bytes":len(raw)}
    def keep(self,name,value):
        import torch
        if name in self.tensors:raise RuntimeError("duplicate diffusion capture tensor")
        cpu,meta=self._fingerprint(value)
        if cpu.is_floating_point() and not torch.isfinite(cpu).all():
            raise RuntimeError("nonfinite diffusion capture tensor "+name)
        self.tensors[name]=cpu;self.tensor_info[name]=meta
    @contextmanager
    def bind(self,tex,texmod,*,seed=SEED):
        import numpy as np
        import torch
        from PIL import Image
        original_gen=tex.generate_texture_maps
        original_encode=tex._encode
        original_noise=texmod.randn_tensor
        original_step=tex.scheduler.step
        def generate(image,position_maps,normal_maps,**kwargs):
            if self.calls:raise RuntimeError("diagnostic may run only one material diffusion")
            self.calls+=1
            generator=kwargs.get("generator")
            if generator is None or generator.initial_seed()!=seed or not isinstance(image,Image.Image) or image.mode!="RGBA":
                raise RuntimeError("diffusion input or fixed generator changed")
            if len(position_maps)!=6 or len(normal_maps)!=6:
                raise RuntimeError("expected six exact diffusion maps")
            self.keep("aligned_rgba",torch.from_numpy(np.array(image)))
            self.positions=[array_sha(a) for a in position_maps]
            for i,(p,n) in enumerate(zip(position_maps,normal_maps)):
                if np.asarray(p).shape!=(512,512,3) or np.asarray(n).shape!=(512,512,3):
                    raise RuntimeError("fixed diffusion conditioning resolution changed")
                self.keep(f"normal_{i}",torch.from_numpy(np.array(n)))
            self.keep("rng_global_cpu_before",torch.get_rng_state())
            if generator.device.type=="cuda":self.keep("rng_global_cuda_before",torch.cuda.get_rng_state(generator.device))
            self.keep("rng_generator_before",generator.get_state())
            result=original_gen(image,position_maps,normal_maps,**kwargs)
            self.keep("rng_global_cpu_after",torch.get_rng_state())
            if generator.device.type=="cuda":self.keep("rng_global_cuda_after",torch.cuda.get_rng_state(generator.device))
            self.keep("rng_generator_after",generator.get_state())
            return result
        def encode(image):
            index=len(self.encode_inputs)
            _,info=self._fingerprint(image)
            self.encode_inputs.append(info)
            latent=original_encode(image)
            self.keep(f"vae_posterior_{index}",latent)
            return latent
        def noise(*args,**kw):
            if self.noises:raise RuntimeError("diffusion initial noise unexpectedly repeated")
            self.noises+=1
            generator=kw.get("generator")
            if generator is None or generator.initial_seed()!=seed:
                raise RuntimeError("initial noise generator changed")
            self.keep("rng_generator_before_noise",generator.get_state())
            value=original_noise(*args,**kw)
            self.keep("initial_noise",value)
            self.keep("rng_generator_after_noise",generator.get_state())
            return value
        def step(prediction,timestep,sample,*args,**kw):
            if not self.steps:
                # This is the actual initialized latent after PBR material
                # override, before the scheduler's first denoising update.
                self.keep("initial_dit_latents",sample)
                self.keep("scheduler_timesteps",tex.scheduler.timesteps)
                self.keep("scheduler_sigmas",tex.scheduler.sigmas)
            self.steps+=1
            return original_step(prediction,timestep,sample,*args,**kw)
        with patch.object(tex,"generate_texture_maps",generate),patch.object(tex,"_encode",encode),patch.object(texmod,"randn_tensor",noise),patch.object(tex.scheduler,"step",step):
            yield
        if self.calls!=1 or self.noises!=1 or len(self.encode_inputs)!=6 or self.steps!=QUALITY["num_inference_steps"]:
            raise RuntimeError("actual diffusion/VAE/noise/scheduler call counts changed")
    def save(self,folder,rendered,input_receipt):
        from safetensors.torch import save_file
        if [array_sha(r["position"]) for r in rendered]!=self.positions:
            raise RuntimeError("diffusion position maps differ from actual bake AOV")
        folder=Path(folder)
        path=folder/"diffusion.safetensors"
        if path.exists():raise FileExistsError("diffusion capture already exists")
        save_file(self.tensors,str(path))
        manifest={"capture_input_sha256":input_receipt["sha256"],"position_maps":"same exact rendered positions in input.npz",
            "position_sha256":self.positions,"encode_input_fingerprints":self.encode_inputs,"tensors":self.tensor_info,
            "calls":self.calls,"noise_calls":self.noises,"scheduler_steps":self.steps,"seed":SEED,
            "vae_posterior_order":["unused_canvas","source","mask","position","normal","material_start"],
            "artifact":file_record(path)}
        (folder/"diffusion.json").write_text(json.dumps(manifest,indent=2))
        return manifest


class BakeProbe:
    """Capture exact post-ownership uint8 F2 inputs with no second projection."""
    def __init__(self):
        self.channels=[];self.observed=None;self.projection=None
    @contextmanager
    def bind(self,projection):
        import numpy as np
        raw_fill=projection.f2_fill;raw_owner=projection.conflict_ownership
        def owner(baseline,*a,**kw):
            if self.projection is not None:raise RuntimeError("multiple ownership calls")
            self.projection={k:baseline[k] for k in ("rejection","skipped_views","calibrations")}
            return raw_owner(baseline,*a,**kw)
        def fill(image,observed,*a,**kw):
            if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[-1]!=3 or observed.dtype!=np.bool_ or observed.shape!=image.shape[:2]:
                raise RuntimeError("actual upstream F2 raw input format changed")
            if self.observed is None:self.observed=observed.copy()
            elif not np.array_equal(self.observed,observed):raise RuntimeError("F2 observed mask changed between PBR channels")
            if not self.channels:self.channels.append(image.copy())
            else:
                if not np.array_equal(image[...,0],image[...,1]) or not np.array_equal(image[...,0],image[...,2]):
                    raise RuntimeError("scalar PBR F2 input not replicated")
                self.channels.append(image[...,:1].copy())
            return raw_fill(image,observed,*a,**kw)
        with patch.object(projection,"conflict_ownership",owner),patch.object(projection,"f2_fill",fill):
            yield
        if len(self.channels)!=3 or self.projection is None:
            raise RuntimeError("actual PBR fill call count changed")
    def result(self,baked,obs):
        import numpy as np
        prefill=np.concatenate(self.channels,axis=-1)
        if not np.array_equal(self.observed,obs) or not obs.any() or not np.array_equal(prefill[obs],baked[obs]):
            raise RuntimeError("original F2 changed a directly observed PBR texel")
        return prefill,self.observed


def verify_glb_packing(data,baked):
    """Prove base color bytes and packed glTF G roughness/B metallic unchanged."""
    import numpy as np
    from PIL import Image
    info=inspect_glb(data,pbr=True)
    n=struct.unpack_from("<I",data,12)[0]
    doc=json.loads(data[20:20+n])
    if len(doc["materials"])!=1:raise RuntimeError("expected one fixed PBR material")
    mat=doc["materials"][0]["pbrMetallicRoughness"]
    if mat.get("baseColorFactor",[1,1,1,1])!=[1,1,1,1] or mat.get("metallicFactor",1)!=1 or mat.get("roughnessFactor",1)!=1:
        raise RuntimeError("unexpected material color/metal/roughness factor")
    def image(prop):
        texture=doc["textures"][mat[prop]["index"]]
        img=doc["images"][texture["source"]]
        view=doc["bufferViews"][img["bufferView"]]
        pos=28+n+view.get("byteOffset",0)
        with Image.open(io.BytesIO(data[pos:pos+view["byteLength"]])) as im:
            im.load()
            if im.format!="PNG" or im.mode!="RGB":raise RuntimeError("expected exact RGB PNG PBR packing")
            return np.array(im)
    base=image("baseColorTexture");mr=image("metallicRoughnessTexture")
    if not np.array_equal(base,baked[...,:3]) or not np.array_equal(mr[...,1],baked[...,3]) or not np.array_equal(mr[...,2],baked[...,4]):
        raise RuntimeError("GLB packing altered raw PBR texels")
    return {**info,"basecolor_png_exact":True,"roughness_g_exact":True,"metallic_b_exact":True,
        "basecolor_color_space":"glTF sRGB","metallic_roughness_color_space":"glTF linear"}


def validate_run_id(run_id):
    if not re.fullmatch("[a-f0-9]{32}",run_id):raise ValueError("invalid diagnostic run id")


def prepare_diagnostic(image_bytes,mesh_bytes,prep_id,source_commit,ready,root,commit):
    """One CPU call, exact fixed UV/DEF cache for the single future GPU."""
    validate_run_id(prep_id)
    if not re.fullmatch("[a-f0-9]{40}",source_commit):raise ValueError("invalid source commit")
    fixed_inputs(image_bytes,mesh_bytes)
    mesh=load_source(mesh_bytes)
    folder=Path(root)/"fixed-color"/prep_id/"prepared"
    report={"prep_id":prep_id,"source_commit":source_commit,"plan":plan(),"ready":ready,
            "prepared":prepare_mesh_artifacts(mesh,folder),"source_fingerprints":source_fingerprints()}
    path=folder/"receipt.json"
    path.write_text(json.dumps(report,indent=2))
    commit()
    return {**report,"receipt_sha256":file_sha(path)}


def run_diagnostic(image_bytes,mesh_bytes,prep_id,prep_receipt_sha,run_id,source_commit,root,vol):
    import gc
    import numpy as np
    import torch
    import subprocess
    import tempfile
    from threading import Thread
    from kandinsky3d import Kandinsky3DTexturePipeline,texture_projection as projection
    from kandinsky3d.ops import custom_ops
    from kandinsky3d.pipelines.kandinsky3d_texture import pipeline_kandinsky3d_texture as texmod
    from kandinsky3d.rendering import blender as blender_bridge
    from .contracts import validate_gpu
    from .stage import directory,require_ready
    from .render_control import guarded_renderer,validate_conditioning

    validate_run_id(prep_id);validate_run_id(run_id)
    image=fixed_inputs(image_bytes,mesh_bytes)
    source=load_source(mesh_bytes)
    device=torch.device("cuda")
    validate_gpu("L40S",torch.cuda.device_count(),torch.cuda.get_device_name(),torch.cuda.get_device_capability())
    if torch.__version__!="2.7.1+cu128" or torch.version.cuda!="12.8" or torch.cuda.get_device_properties(0).total_memory<40*2**30:
        raise RuntimeError("fixed diagnostic GPU ABI/memory changed")
    require_ready("tex");vol.reload()
    prep_folder=Path(root)/"fixed-color"/prep_id/"prepared"
    prep_path=prep_folder/"receipt.json"
    if file_sha(prep_path)!=prep_receipt_sha:raise RuntimeError("CPU preparation receipt not the approved one")
    prep=json.loads(prep_path.read_text())
    if prep["prep_id"]!=prep_id or prep["source_commit"]!=source_commit or prep["plan"]!=plan() or prep["source_fingerprints"]!=source_fingerprints():
        raise RuntimeError("prepared receipt source/settings changed")
    # Don't allocate another texture GPU to retry a failed diagnostic.
    out=Path(root)/"fixed-color"/prep_id/"runs"/run_id
    out.mkdir(parents=True,exist_ok=False)
    cap=out/"capture"
    report={"run_id":run_id,"prep_id":prep_id,"prep_receipt_sha256":prep_receipt_sha,
        "source_commit":source_commit,"plan":plan(),"actual_gpu":torch.cuda.get_device_name(),
        "actual_sm":"89","source_fingerprints":source_fingerprints(),"status":"running","stage_s":{},"host_stages":{}}
    peak=None;cgroup_peak=None
    smi=subprocess.Popen(["nvidia-smi","--id=0","--query-gpu=memory.used","--format=csv,noheader,nounits",
                          "--loop-ms=500"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
    def sample():
        nonlocal peak,cgroup_peak
        for line in smi.stdout:
            if line.strip().isdigit():
                peak=max(peak or 0,int(line))
                current=host_snapshot()["cgroup_current_bytes"]
                if current is not None:cgroup_peak=max(cgroup_peak or 0,current)
    reader=Thread(target=sample,daemon=True);reader.start()
    started=perf_counter();torch.cuda.reset_peak_memory_stats()
    @contextmanager
    def timed(name):
        torch.cuda.synchronize();t=perf_counter()
        try:yield
        finally:
            torch.cuda.synchronize()
            report["stage_s"][name]=round(perf_counter()-t,5)
            report["host_stages"][name]=host_snapshot()
    def no_build(*args,**kwargs):raise RuntimeError("no GPU native compilation in fixed diagnostic")
    def emit():
        (out/"receipt.json").write_text(json.dumps(report,indent=2))
        vol.commit()
    try:
        import os
        os.environ["KANDI_RENDER_DEVICE"]="CUDA"
        with patch.object(custom_ops,"load_ext",no_build),guarded_renderer(blender_bridge):
            with timed("prepared_read"):
                prepared,uv_receipt,data,def_receipt=load_preparation(projection,source,prep_folder,prep["prepared"])
            report["prepared_sha256"]=prep["prepared"]["prepared_sha256"]
            with timed("renderer_probe"),tempfile.TemporaryDirectory() as tmp:
                import trimesh
                box=trimesh.creation.box()
                box.visual=trimesh.visual.texture.TextureVisuals(uv=np.zeros((len(box.vertices),2)))
                result=texmod.render_six_view(box,tmp,blender_path="/opt/blender-5.3.1-linux-x64/blender",resolution=32,timeout_seconds=90)
                report["renderer_probe"]=validate_conditioning(result,32,fixture=True)
            with timed("tex_load"):
                tex=Kandinsky3DTexturePipeline.from_pretrained(str(directory("tex")),torch_dtype=torch.bfloat16,local_files_only=True)
                tex.to(device)
            if any(tex.config[key]!=value for key,value in QUALITY.items()) or tex.transformer.dtype!=torch.bfloat16:
                raise RuntimeError("pinned BF16 texture sampling settings changed")
            # Load the same prepared atlas rather than run UV again or
            # silently accept different geometry/normals between bakes.
            used_uv=False
            def fixed_uv(mesh,resolution,**kw):
                nonlocal used_uv
                if used_uv or mesh_sha(mesh)!=prep["prepared"]["source_mesh_sha256"] or resolution!=RESOLUTION:
                    raise RuntimeError("unexpected repeated/different fixed UV request")
                used_uv=True
                return prepared,uv_receipt["upstream_validation"]
            def cached(mesh,v,n,resolution):
                if resolution!=RESOLUTION or mesh_sha(mesh,with_uv=True)!=prep["prepared"]["prepared_sha256"]:
                    raise RuntimeError("cached bake received a different fixed atlas")
                return data,def_receipt
            original_render=texmod.render_six_view
            def render(*a,**kw):
                with timed("render"):
                    passes=original_render(*a,**kw)
                    report["render_passes"]=validate_conditioning(passes,kw.get("resolution",512))
                    if report["render_passes"]["valid_aov_views"]!=6:raise RuntimeError("diagnostic needs all six actual views")
                    return passes
            original_def=projection.run_def
            trace=DiffusionTrace();capture={};cache_report={}
            def captured_def(mesh,views,rendered,resolution,device,view_weights,conflict_threshold=.25,owner_factors=None):
                if capture or resolution!=RESOLUTION or mesh_sha(mesh,with_uv=True)!=prep["prepared"]["prepared_sha256"]:
                    raise RuntimeError("expected one fixed-mesh bake after one diffusion")
                with timed("capture_input"):
                    r=capture_inputs(cap,projection,mesh,views,rendered,resolution,view_weights=view_weights,
                        conflict_threshold=conflict_threshold,owner_factors=owner_factors,kind="actual_model_prediction",source_device=str(device))
                    report["diffusion_capture"]=trace.save(cap,rendered,r)
                probe=BakeProbe()
                with timed("cached_bake"),probe.bind(projection):
                    baked,obs,diag=original_def(mesh,views,rendered,resolution,device,view_weights,
                                               conflict_threshold=conflict_threshold,owner_factors=owner_factors)
                prefill,prefill_obs=probe.result(baked,obs)
                with timed("capture_cached_output"):
                    capture_outputs(cap,baked,obs)
                    write_stage(cap,"prefill",{"baked":prefill,"observed":prefill_obs},{"input_sha256":r["sha256"]})
                capture.update(mesh=mesh,views=views,rendered=rendered,device=device,weights=view_weights,
                    threshold=conflict_threshold,owners=owner_factors,baked=baked,obs=obs,prefill=prefill,
                    prefill_obs=prefill_obs,input=r,projection=probe.projection)
                return baked,obs,diag
            torch.manual_seed(SEED)
            generator=torch.Generator(device="cuda").manual_seed(SEED)
            with ExitStack() as stack:
                stack.enter_context(trace.bind(tex,texmod))
                stack.enter_context(bind_cached_projection(projection,cached,cache_report))
                stack.enter_context(patch.object(texmod,"prepare_mesh_uv",fixed_uv))
                stack.enter_context(patch.object(texmod,"render_six_view",render))
                stack.enter_context(patch.object(texmod,"run_def",captured_def))
                original_gen=tex.generate_texture_maps
                def timed_gen(*a,**kw):
                    with timed("tex_diffusion"):return original_gen(*a,**kw)
                stack.enter_context(patch.object(tex,"generate_texture_maps",timed_gen))
                result=tex(image,source,generator=generator,blender_path="/opt/blender-5.3.1-linux-x64/blender",
                           xatlas_timeout_seconds=120,render_timeout_seconds=180)
            if not used_uv or len(capture["mesh"].faces)!=FACE_LIMIT or trace.calls!=1:
                raise RuntimeError("fixed diagnostic geometry/diffusion call mismatch")
            report["cached_bake_reuse"]={k:cache_report[k] for k in ("dijkstra_reuses","dijkstra_compute_s")}
            with timed("textured_export"):
                glb=result.mesh.export(file_type="glb")
                report["textured_glb"]=verify_glb_packing(glb,capture["baked"])
                (out/"textured.glb").write_bytes(glb)
            # Model and outputs no longer need CUDA; free them before the
            # independent upstream baseline bake to reduce peak memory.
            del result,tex,original_gen,timed_gen,data,cached
            trace.tensors.clear()
            gc.collect();torch.cuda.empty_cache()
            if mesh_sha(capture["mesh"],with_uv=True)!=report["prepared_sha256"]:
                raise RuntimeError("fixed mesh/UV changed after cached bake")
            # No second diffusion; same capture's exact objects and the
            # original upstream projection functions, no cached DEF patch.
            probe=BakeProbe()
            with timed("baseline_bake"),probe.bind(projection):
                baseline,base_obs,base_diag=original_def(capture["mesh"],capture["views"],capture["rendered"],
                    RESOLUTION,capture["device"],capture["weights"],conflict_threshold=capture["threshold"],owner_factors=capture["owners"])
            del base_diag
            base_prefill,base_prefill_obs=probe.result(baseline,base_obs)
            pbr=_comparison(capture["baked"],capture["obs"],baseline,base_obs)
            before=_comparison(capture["prefill"],capture["prefill_obs"],base_prefill,base_prefill_obs)
            projection_same=capture["projection"]==probe.projection
            same=not(pbr["different_values"] or pbr["observed_mask_differences"])
            prefill_same=not(before["different_values"] or before["observed_mask_differences"])
            with timed("capture_baseline_output"):
                # When exactly equal, one stored payload suffices and both
                # SHA comparisons are recorded. Never persist giant duplicate arrays.
                if not same:write_stage(cap,"baseline",{"baked":baseline,"observed":base_obs},{"input_sha256":capture["input"]["sha256"]})
                if not prefill_same:write_stage(cap,"baseline-prefill",{"baked":base_prefill,"observed":base_prefill_obs},{"input_sha256":capture["input"]["sha256"]})
            report["color_diagnosis"]={"same_fixed_mesh":True,"diffusion_calls":trace.calls,"same_gpu_bakes":2,
                "pbr":pbr,"prefill":before,"projection_rejection_stats_equal":projection_same,
                "cached_projection":capture["projection"],"baseline_projection":probe.projection,
                "cached_raw_pbr_sha256":array_sha(capture["baked"]),"baseline_raw_pbr_sha256":array_sha(baseline),
                "cached_observed_sha256":array_sha(capture["obs"]),"baseline_observed_sha256":array_sha(base_obs),
                "cached_prefill_sha256":array_sha(capture["prefill"]),"baseline_prefill_sha256":array_sha(base_prefill),
                "baseline_payload":"output.npz (exact duplicate deduplicated)" if same else "baseline.npz",
                "baseline_prefill_payload":"prefill.npz (exact duplicate deduplicated)" if prefill_same else "baseline-prefill.npz",
                "bake_bitwise_equal":same,"prefill_bitwise_equal":prefill_same}
            report["capture_files"]={p.name:file_record(p) for p in sorted(cap.iterdir()) if p.is_file()}
            report["asset_files"]={"textured.glb":file_record(out/"textured.glb")}
            report["status"]="ok"
    except BaseException as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}"[:2048])
        raise
    finally:
        smi.terminate()
        try:smi.wait(timeout=3)
        except subprocess.TimeoutExpired:smi.kill();smi.wait()
        reader.join(timeout=2)
        report["compute_wall_s"]=round(perf_counter()-started,5)
        report["device_peak_mib_sampled"]=peak
        report["host_cgroup_current_peak_sampled_bytes"]=cgroup_peak
        report["host_final"]=host_snapshot()
        report["torch_peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
        report["torch_peak_reserved_bytes"]=torch.cuda.max_memory_reserved()
        emit()
    return report
