"""Native WanGP one-shot acceptance. No model/network fallback."""
import functools
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import time

SOURCE = "2f8de1aa48df28b53c6e7b0a775895307c83e584"
DIRECT3D_SHA = "58ff4c194972c83b12d3b1b836c32ced535979be126c1c7c39735e4d3736d286"
ROOT = Path("/opt/wangp-src")
SPEC = Path("/opt/wangp-spec.json")
MAX_IMAGE_BYTES = 10 * 1024 * 1024

def digest_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def settings(image, seed=42):
    return dict(model_type="pixal3d", prompt="Ornamental ceramic vessel", image_mode=1,
                video_prompt_type="I", image_refs=[str(image)], num_inference_steps=12,
                guidance_scale=7.5, seed=seed, batch_size=1, prompt_enhancer="",
                remove_background_images_ref=1, custom_settings={"max_faces":500000},
                spatial_upsampling="direct3d_v3",
                spatial_postprocessing_parameters={"direct3d_level":1024,"direct3d_max_faces":0},
                temporal_upsampling="supratex",
                temporal_postprocessing_parameters={"texture_size":4096,"texture_max_faces":0})

def source_configuration(roots):
    return {"attention_mode":"sdpa", "transformer_types":[],
        "transformer_quantization":"bf16","text_encoder_quantization":"bf16",
        "compile":"disabled","profile":1,"image_profile":1,"video_profile":1,"audio_profile":3,
        "image_preload_mode":"dynamic","video_preload_mode":"dynamic","audio_preload_mode":"default",
        "postprocessor_preload_mode":"dynamic","checkpoints_paths":[str(p) for p in roots],
        "enabled_plugins":[],"keep_models_loaded":True,"prompt_enhancer_quantization":"quanto_int8",
        "save_queue_if_crash":0,"metadata_type":"metadata","boost":1,
        "save_path":"outputs","image_save_path":"outputs","audio_save_path":"outputs"}

def check_image(data):
    from PIL import Image
    if not isinstance(data,bytes) or not 0 < len(data) <= MAX_IMAGE_BYTES:
        raise ValueError("Reference must be a nonempty PNG up to 10 MiB")
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or image.width*image.height > 4096*4096:
            raise ValueError("Reference must be a PNG up to 4096虏")
        image.load()
        if image.mode != "RGBA" or image.getextrema()[3][0] == 255:
            raise ValueError("Choose an isolated RGBA object with a transparent background")
        return {"size":list(image.size),"sha256":hashlib.sha256(data).hexdigest()}

def check_direct3d(path):
    with path.open("rb") as f:
        raw=f.read(8)
        length=struct.unpack("<Q",raw)[0]
        if not 1 < length < 50_000_000: raise ValueError("invalid safetensors header")
        header=json.loads(f.read(length))
    keys={k:v for k,v in header.items() if k != "__metadata__"}
    for prefix in ("stage512.","stage1024.","stage1536."):
        stage={k:v for k,v in keys.items() if k.startswith(prefix)}
        if not stage or not all(v["dtype"]=="BF16" for v in stage.values()):
            raise ValueError("Direct3D V3 checkpoint not 3-stage BF16")
        if not all(any(s in key for key in stage) for s in (".adaLN_input.",".adaLN_output.")):
            raise ValueError("Missing documented 1.1 decoder conversion")
    if digest_file(path) != DIRECT3D_SHA:
        raise ValueError("Direct3D V3 1.1 repack SHA256 mismatch")
    return {"sha256":DIRECT3D_SHA,"tensors":len(keys)}

def inspect_glb(path,*,require_native_camera=True):
    from PIL import Image
    with Path(path).open("rb") as f:
        magic, version, length=struct.unpack("<4sII",f.read(12))
        if magic!=b"glTF" or version!=2 or length!=Path(path).stat().st_size:
            raise ValueError("Invalid GLB")
        jlen,jtype=struct.unpack("<I4s",f.read(8))
        if jtype!=b"JSON": raise ValueError("Missing GLB JSON")
        doc=json.loads(f.read(jlen))
        blen,btype=struct.unpack("<I4s",f.read(8))
        if btype!=b"BIN\0": raise ValueError("Missing GLB BIN")
        base=f.tell()
        mats=doc["materials"]
        textures=doc["textures"]
        sizes=[]
        for name in ("baseColorTexture","metallicRoughnessTexture"):
            info=mats[0]["pbrMetallicRoughness"][name]
            view=doc["bufferViews"][doc["images"][textures[info["index"]]["source"]]["bufferView"]]
            f.seek(base+view.get("byteOffset",0))
            with Image.open(io.BytesIO(f.read(view["byteLength"]))) as img:
                img.load(); sizes.append(list(img.size))
        if sizes != [[4096,4096],[4096,4096]]:
            raise ValueError("PBR export is not 4096虏")
        faces=sum(doc["accessors"][p["indices"]]["count"]//3 for m in doc["meshes"] for p in m["primitives"] if p.get("mode",4)==4)
        if not faces or (require_native_camera and not doc.get("asset",{}).get("extras",{}).get("wangp_object_camera")):
            raise ValueError("Missing geometry or native object camera")
        return {"faces":faces,"texture_sizes":sizes,"bytes":length,"sha256":digest_file(path)}

def copy_native_preview(source_glb,destination):
    """Validate and preserve the native preview from either execution path."""
    import shutil
    from PIL import Image
    preview=Path(source_glb).with_suffix(".png")
    if not preview.is_file(): raise RuntimeError("Missing native PNG preview")
    with Image.open(preview) as im:
        im.load()
        if im.size!=(512,512) or im.format!="PNG":
            raise RuntimeError("Invalid native preview")
    shutil.copyfile(preview,destination)

def _cache():
    from runtime.config.model_cache import verify_cache
    spec=json.loads(SPEC.read_text())
    return verify_cache(spec,phase="wangp")

def preflight(data,uv_backend="xatlas",shape_backend="pixal3d",supra_static_kv=False,residency="staged",extra_inputs=()):
    import importlib.metadata as md
    import sys
    import subprocess
    import torch
    import xatlas
    import fast_simplification
    if torch.cuda.is_available(): raise RuntimeError("CPU preflight must not allocate GPU")
    if torch.__version__.split("+")[0]!="2.10.0" or torch.version.cuda!="13.0":
        raise RuntimeError("Unexpected official WanGP ABI")
    if subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()!=SOURCE:
        raise RuntimeError("WanGP source mismatch")
    sys.path.insert(0,str(ROOT))
    from shared.api import init, WanGPSession
    from shared.mesh3d.glb import mesh_to_glb
    # Native wgp.py requires GPU even during import; no simulated CUDA.
    versions={name:md.version(name) for name in ("torch","torchvision","torchaudio","triton","wgpkernels","sagegp","flash-attn","xatlas","fast-simplification","transformers","diffusers")}
    paths, fingerprint=_cache()
    from resident_3d import resolve_policy, checkpoint_plan
    policy=resolve_policy(shape_backend,residency)
    plan=checkpoint_plan(paths) if policy=="resident" else None
    receipt=check_direct3d(paths["model"]/"direct3d_v3_bf16.safetensors")
    uv_gate=None
    if uv_backend=="sprint3d":
        from uv_atlas import cpu_gate
        uv_gate=cpu_gate()
    kv_source=None
    if supra_static_kv:
        from supra_speedups import verify_source
        kv_source=verify_source(ROOT)
    shape_gate=None
    if shape_backend=="vecshape":
        import tempfile
        from vecshape_runner import run_child
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td); image=folder/"reference.png"; image.write_bytes(data)
            output=folder/"shape_gate.json"
            extras=[]
            for i,extra in enumerate(extra_inputs):
                check_image(extra)
                path=folder/f"reference-{i}.png"
                path.write_bytes(extra)
                extras.extend(["--extra-reference",path])
            run_child(["preflight",paths["vecshape"],paths["dinov2"],image,folder/"unused.obj",output,*extras])
            shape_gate=json.loads(output.read_text())
    return {"status":"passed","residency":policy,"weight_plan":plan,"shape_backend":shape_backend,"shape_gate":shape_gate,"source":SOURCE,"input":check_image(data),"fingerprint":fingerprint,
            "uv_backend":uv_backend,"uv_gate":uv_gate,
            "supra_static_kv_enabled":supra_static_kv,"supra_static_kv_source":kv_source,
            "direct3d":receipt,"versions":versions,"device":"cpu","gpu_session_tested":False}

def preflight_batch(items,uv_backend="sprint3d",shape_backend="vecshape",supra_static_kv=True):
    """Validate all frozen inputs in the same CPU container/ABI audit."""
    if not 1<=len(items)<=5 or len({name for name,_ in items})!=len(items):
        raise ValueError("Expected 1-5 unique batch items")
    inputs={name:check_image(data) for name,data in items}
    receipt=preflight(items[0][1],uv_backend,shape_backend,supra_static_kv,residency="staged",
                      extra_inputs=[data for _,data in items[1:]])
    receipt["inputs"]=inputs
    return receipt

def generate(run_id,data,fingerprint,uv_backend="xatlas",memory_request_mib=131072,shape_backend="pixal3d",supra_static_kv=False,residency="staged",resident_expected_shape=None):
    import sys
    import subprocess
    import torch
    import shutil
    import psutil
    import threading
    from runtime.config.storage import runtime_volume_name,VOLUME_VERSION
    import modal
    # Driver-only probe before WanGP installs its native pluggable allocator.
    # torch.cuda.get_device_properties would initialize CUDA too early.
    hardware=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,compute_cap,driver_version","--format=csv,noheader,nounits"],text=True).strip().splitlines()
    if len(hardware)!=1: raise RuntimeError("Expected exactly one GPU")
    gpu_name,vram_mib,capability,driver=[x.strip() for x in hardware[0].split(",")]
    if "RTX PRO 6000" not in gpu_name or capability!="12.0":
        raise RuntimeError("Expected RTX PRO6000 SM120")
    reference=check_image(data)
    paths, actual=_cache()
    if actual!=fingerprint: raise RuntimeError("Cache changed after CPU preflight")
    out=Path("/data/model-results/wangp-3d")/run_id
    out.mkdir(parents=True,exist_ok=False)
    volume=modal.Volume.from_name(runtime_volume_name(),version=VOLUME_VERSION)
    p=out/"reference.png"; p.write_bytes(data)
    events=[]
    started=time.perf_counter()
    receipt={"status":"running","source":SOURCE,"input":reference,"fingerprint":actual,
             "gpu":gpu_name,"vram_bytes":int(vram_mib)*1024**2,
             "stage_events":events,"shape_backend":shape_backend,"uv_backend":uv_backend,"memory_request_mib":memory_request_mib,"cpu_request":8}
    from resident_3d import resolve_policy, checkpoint_plan, admit, driver_memory, NativeStages, wait_shape, probe_shape, close_shape
    policy=resolve_policy(shape_backend,residency)
    resident=policy=="resident"
    if resident and set(resident_expected_shape or {})!={"dit","decoder","image_encoder"}:
        raise RuntimeError("Strict resident run lacks VecShape preflight inventory")
    child=None
    receipt["residency"]=policy
    receipt["supra_static_kv_enabled"]=supra_static_kv
    receipt["cuda_runtime"]=torch.version.cuda
    receipt["driver"]=driver
    mem_stop=threading.Event()
    peaks={"rss_bytes":0,"process_tree_rss_bytes":0,"gpu_bytes":0,"cgroup_current_bytes":None}
    def cgroup_value(name):
        try:
            raw=(Path("/sys/fs/cgroup")/name).read_text().strip()
            return int(raw) if raw!="max" else None
        except (ValueError,OSError):
            return None
    receipt["cgroup_memory_max_bytes"]=cgroup_value("memory.max")
    memory_stage={"active":None,"peaks":{}}
    def sample_memory():
        import pynvml
        pynvml.nvmlInit()
        handle=pynvml.nvmlDeviceGetHandleByIndex(0)
        process=psutil.Process()
        while not mem_stop.is_set():
            peaks["rss_bytes"]=max(peaks["rss_bytes"],process.memory_info().rss)
            tree=process.memory_info().rss
            for child in process.children(recursive=True):
                try: tree+=child.memory_info().rss
                except (psutil.NoSuchProcess,psutil.AccessDenied): pass
            peaks["process_tree_rss_bytes"]=max(peaks["process_tree_rss_bytes"],tree)
            current=cgroup_value("memory.current")
            if current is not None: peaks["cgroup_current_bytes"]=max(peaks["cgroup_current_bytes"] or 0,current)
            used=pynvml.nvmlDeviceGetMemoryInfo(handle).used
            peaks["gpu_bytes"]=max(peaks["gpu_bytes"],used)
            label=memory_stage["active"]
            if label is not None:
                stage_peaks=memory_stage["peaks"]
                stage_peaks[label]=max(stage_peaks.get(label,0),used)
            mem_stop.wait(0.2)
        pynvml.nvmlShutdown()
    monitor=threading.Thread(target=sample_memory,daemon=True)
    monitor.start()
    def persist():
        tmp=out/"receipt.tmp"
        tmp.write_text(json.dumps(receipt,indent=2))
        tmp.replace(out/"receipt.json")
        volume.commit()
    def timed(cls,name,label,*,mesh=False):
        old=getattr(cls,name)
        @functools.wraps(old)
        def wrapped(*a,**kw):
            torch.cuda.synchronize()
            beg=time.perf_counter()
            memory_stage["active"]=label
            result=old(*a,**kw)
            torch.cuda.synchronize()
            memory_stage["active"]=None
            event={"stage":label,"seconds":time.perf_counter()-beg,
                   "nvml_peak_bytes":memory_stage["peaks"].get(label)}
            if mesh:
                obj=result[0] if isinstance(result,tuple) else result
                event["faces"]=int(obj.faces.shape[0])
            events.append(event)
            print("STAGE "+json.dumps(event),flush=True)
            return result
        setattr(cls,name,wrapped)
    persist()
    try:
        shape_file=None
        if resident:
            from vecshape_runner import begin_child
            # Driver-only free-space check: do not initialize parent CUDA until WanGP installs its allocator.
            available=driver_memory()["free_bytes"]
            plan=checkpoint_plan(paths)
            admit(available,plan["selected_payload_bytes"])
            receipt["weight_plan"]=plan
            sr=out/"vecshape.json"; shape_file=out/"vecshape.ply"
            shape_started=time.perf_counter()
            child=begin_child(["resident",paths["vecshape"],paths["dinov2"],p,shape_file,sr])
        elif shape_backend=="vecshape":
            from vecshape_runner import run_child
            shape_file=out/"vecshape.obj"; sr=out/"vecshape.json"
            beg=time.perf_counter()
            memory_stage["active"]="vecshape_geometry"
            run_child(["gpu",paths["vecshape"],paths["dinov2"],p,shape_file,sr])
            memory_stage["active"]=None
            receipt["vecshape"]=json.loads(sr.read_text())
            event={"stage":"vecshape_geometry","seconds":time.perf_counter()-beg,"faces":receipt["vecshape"]["faces"],
                   "nvml_peak_bytes":memory_stage["peaks"].get("vecshape_geometry")}
            events.append(event)
            print("STAGE "+json.dumps(event),flush=True)
            persist()
        sys.path.insert(0,str(ROOT))
        from shared.api import init
        config=Path("/tmp/wangp-run/wgp_config.json")
        config.parent.mkdir(exist_ok=True)
        conf=source_configuration(paths.values())
        if resident: conf["vram_allocator"]="vmm"  # do not treat host-backed VMM addresses as physical VRAM
        config.write_text(json.dumps(conf))
        session_start=time.perf_counter()
        session=init(root=ROOT,config_path=config,output_dir=out/"native",
                     cli_args=["--offline","--attention","sdpa","--profile","1"]+(["--vram-allocator","vmm"] if resident else []),console_isatty=False)
        receipt["session_seconds"]=time.perf_counter()-session_start
        import wgp
        from shared.cuda_memory import VRAM_ALLOCATOR
        receipt["native_vram_allocator"]=VRAM_ALLOCATOR
        if torch.cuda.device_count()!=1 or torch.cuda.get_device_capability(0)!=(12,0):
            raise RuntimeError("Expected RTX PRO6000 CUDA capability")
        selections={}
        selections_to_check=(("direct3d_v3",1),("supratex_texture",1),("supratex_texture",2))
        if shape_backend=="pixal3d": selections_to_check=(("pixal3d",1),)+selections_to_check
        for name,sub in selections_to_check:
            selection=wgp.get_model_filename(name,quantization="bf16",dtype_policy="bf16",submodel_no=sub)
            if "bf16" not in str(selection).lower() or "int8" in str(selection).lower():
                raise RuntimeError("Unexpected main checkpoint selection: "+str(selection))
            selections[name+":"+str(sub)]=str(selection)
        receipt["model_selections"]=selections
        # Native offload loads remain unchanged; instrument their wall time.
        original_load=wgp.load_models
        @functools.wraps(original_load)
        def load_models(*a,**kw):
            begin=time.perf_counter()
            result=original_load(*a,**kw)
            torch.cuda.synchronize()
            event={"model_type":str(kw.get("model_type",a[0] if a else "")),"seconds":time.perf_counter()-begin}
            receipt.setdefault("load_events",[]).append(event)
            print("LOAD "+json.dumps(event),flush=True)
            return result
        wgp.load_models=load_models
        from models.supratex import supratex_main
        supra=supratex_main.model_factory
        if uv_backend=="sprint3d":
            from uv_atlas import install_supratex_adapter
            install_supratex_adapter(supratex_main,receipt,texture_size=4096)
            # Tiny real CUDA smoke test after native allocator installed, before expensive stages.
            from uv_atlas import atlas_mesh
            trial=torch.tensor([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]],dtype=torch.float32)
            tri=torch.tensor([[0,1,2],[0,2,3]],dtype=torch.int64)
            _,_,_,smoke=atlas_mesh(trial,tri,64,device="cuda")
            receipt["uv_gpu_smoke"]=smoke
            print("UV_GPU_SMOKE "+json.dumps(smoke),flush=True)
        from models.direct3d_v3.direct3d_v3_main import model_factory as direct
        if shape_backend=="pixal3d": timed(supra,"_geometry","pixal3d_geometry",mesh=True)
        timed(direct,"refine_mesh","direct3d_v3_1.1_geometry",mesh=True)
        timed(supra,"_texture","supratex_4096_pbr",mesh=True)
        stages=None
        if resident:
            native_start=time.monotonic()
            stages=NativeStages(wgp)
            native_end=time.monotonic()
            receipt["resident_load_seconds"]=stages.loads
            shape=wait_shape(child,sr)
            receipt["vecshape"]=shape
            overlap=time.perf_counter()-shape_started
            receipt["shape_and_native_preload_wall_seconds"]=overlap
            start,stop=shape["inference_monotonic"]
            receipt["shape_inference_overlap_with_native_load_seconds"]=max(0.,min(stop,native_end)-max(start,native_start))
            events.append({"stage":"vecshape_geometry","seconds":shape.get("seconds"),"faces":shape["faces"],
                           "timing_scope":"VecShape native inference (overlapped with other process; do not sum wall times)"})
            receipt["resident_gates"]={}
            def verify_residency(label, admission=False):
                if child.poll() is not None: raise RuntimeError("Resident shape worker no longer alive")
                gate=stages.verify()
                if admission: admit(gate["free_bytes"])
                gate["shape_pid"]=child.pid
                gate["shape_proof"]=probe_shape(child,sr,resident_expected_shape,gate)
                gate["shape_registered_bytes"]=gate["shape_proof"]["resident"]["total_bytes"]
                gate["scope"]="single admitted job; parent and held VecShape subprocess; not across containers"
                receipt["resident_gates"][label]=gate
            verify_residency("before_geometry",True)
            persist()
        from contextlib import nullcontext
        context=nullcontext()
        if supra_static_kv:
            from supra_speedups import static_observation_kv,verify_source
            receipt["supra_static_kv_source"]=verify_source(ROOT)
            # Install globally before queueing the job; the native sample
            # wrapper creates/clears its cache in the actual WanGP worker.
            context=static_observation_kv(supratex_main.completion,receipt)
        with context:
            if shape_backend=="vecshape":
                original_place=supratex_main.place_mesh
                @functools.wraps(original_place)
                def place(*a,**kw):
                    begin=time.perf_counter()
                    result=original_place(*a,**kw)
                    receipt["silhouette_fit"]={"iou":result.iou,"yaw":result.yaw,"pitch":result.pitch,
                        "camera_angle_x":result.camera_angle_x,"distance":result.distance,"seconds":time.perf_counter()-begin}
                    print("FIT "+json.dumps(receipt["silhouette_fit"]),flush=True)
                    return result
                supratex_main.place_mesh=place
                if resident:
                    from PIL import Image
                    from shared.mesh3d.glb import load_mesh, mesh_to_glb
                    from shared.mesh3d.render import preview as render_preview
                    from shared.utils.mesh_outputs import save_preview
                    from shared.attention import attention_shared_state
                    with Image.open(p) as inp, attention_shared_state():
                        ref=inp.convert("RGBA")
                        mesh=stages.direct.upscale(load_mesh(shape_file),"direct3d_v3",level=1024,max_faces=0,reference_image=ref,seed=42)
                        verify_residency("after_geometry")
                        mesh=stages.supra.texture(mesh,"supratex",reference_image=ref,texture_size=4096,max_faces=0,seed=42)
                        verify_residency("after_texture")
                        resident_glb=out/"result.glb"
                        resident_glb.write_bytes(mesh_to_glb(mesh.to("cpu")))
                        save_preview(render_preview(mesh).cpu(),str(resident_glb))
                else:
                    job=session.submit_media_postprocessing(shape_file,spatial_upsampling="direct3d_v3",
                        spatial_postprocessing_parameters={"direct3d_level":1024,"direct3d_max_faces":0},
                        temporal_upsampling="supratex",
                        temporal_postprocessing_parameters={"texture_size":4096,"texture_max_faces":0},
                        postprocessing_reference_images=[str(p)],seed=42)
            else:
                params=session.get_default_settings("pixal3d")
                params.update(settings(p))
                job=session.submit_task(params)
            if not resident:
                for event in job.events.iter(timeout=0.5):
                    if event.kind=="progress":
                        data=event.data
                        print("PROGRESS",getattr(data,"phase",""),getattr(data,"current_step",None),getattr(data,"total_steps",None),flush=True)
                result=job.result()
        if not resident and not result.success:
            raise RuntimeError("; ".join(str(e) for e in result.errors))
        if supra_static_kv and not receipt.get("supra_static_kv"):
            raise RuntimeError("SUPRA static K/V sampler was not observed")
        dest=out/"result.glb"
        if not resident:
            choices=[Path(f) for f in result.generated_files if str(f).lower().endswith(".glb")]
            if len(choices)!=1: raise RuntimeError("Expected one generated GLB")
            shutil.copyfile(choices[0],dest)
        if len(events)!=3: raise RuntimeError("Expected all three native stages")
        if uv_backend=="sprint3d" and (len(receipt.get("uv_atlas",[]))!=1 or receipt["uv_atlas"][0].get("backend")!="sprint3d_gpu_atlas"):
            raise RuntimeError("Expected one genuine GPU atlas; fallback is not accepted")
        mem_stop.set(); monitor.join(timeout=5)
        peaks["cgroup_peak_bytes"]=cgroup_value("memory.peak")
        receipt["peak_process_memory"]=peaks
        if child is not None:
            close_shape(child)
            if child.returncode != 0: raise RuntimeError("Resident VecShape worker failed to exit cleanly")
            child=None
        receipt.update(status="passed",total_seconds=time.perf_counter()-started,
                       glb=inspect_glb(dest,require_native_camera=shape_backend=="pixal3d"))
        if shape_backend=="vecshape" and "silhouette_fit" not in receipt:
            raise RuntimeError("Expected native camera fitting")
        copy_native_preview(dest if resident else choices[0],out/"preview.png")
        receipt["artifacts"]={name:digest_file(out/name) for name in ("reference.png","result.glb","preview.png")}
        persist()
        return receipt
    except BaseException as e:
        close_shape(child); child=None
        mem_stop.set(); monitor.join(timeout=5)
        peaks["cgroup_peak_bytes"]=cgroup_value("memory.peak")
        receipt["peak_process_memory"]=peaks
        receipt.update(status="failed",error=str(e),total_seconds=time.perf_counter()-started)
        persist()
        raise
    finally:
        close_shape(child)
