"""Strict dedicated single-card path. Do not change the library's shared/global defaults."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import secrets
import uuid
import struct
import subprocess
import time

GIB = 1 << 30
# This is an admission margin, not proof that every possible sparse mesh fits.
HEADROOM = 16 * GIB
EXPECTED = {
    "direct3d_v3": {"transformer", "transformer2", "transformer3", "image_encoder"},
    "supratex_texture": {"transformer", "shape_encoder", "texture_encoder", "texture_decoder",
                          "material_transformer", "text_encoder", "vision_encoder", "vae"},
}
# List only actual selected checkpoints, not everything in the shared Pixal cache.
FILES = {
    "vecshape": ("dit/model.safetensors", "vae_decoder/model.safetensors"),
    "dinov2": ("model.safetensors",),
    "model": ("direct3d_v3_bf16.safetensors", "dinov3_vith16plus/dinov3_vith16plus_lvd1689m_bf16.safetensors",
              "supratex_completion_bf16.safetensors", "trellis2/trellis2_shape_encoder_fp16.safetensors",
              "trellis2/trellis2_texture_encoder_fp16.safetensors", "trellis2/trellis2_texture_decoder_fp16.safetensors",
              "supratex/supratex_material_lora_bf16.safetensors", "supratex/supratex_material_embeddings_bf16.safetensors"),
    "qwen": ("qwen_image_21_7B_bf16.safetensors", "qwen_image_21/qwen_image_21_vae.safetensors"),
    "encoder": ("Qwen3-VL-8B-Instruct/Qwen3-VL-8B-Instruct_bf16.safetensors",),
}
def resolve_policy(shape, policy):
    if policy is None:
        return "resident" if shape == "vecshape" else "staged"
    if policy not in ("resident", "staged") or (policy == "resident" and shape != "vecshape"):
        raise ValueError("resident requires the VecShape + Direct3D + SUPRA route")
    return policy

def checkpoint_plan(roots):
    """CPU read of headers only. File payloads, not a prediction of live VRAM."""
    files = {}
    total = used = 0
    for group, names in FILES.items():
        for name in names:
            path = Path(roots[group]) / name
            size = path.stat().st_size
            with path.open("rb") as reader:
                n, = struct.unpack("<Q", reader.read(8))
                if not 1 < n <= min(size - 8, 64 << 20):
                    raise ValueError(f"bad safetensors header: {name}")
                header = json.loads(reader.read(n))
            dtypes = {}; active = 0; intervals = []
            for key, desc in header.items():
                if key == "__metadata__": continue
                a, b = desc["data_offsets"]
                if not 0 <= a <= b <= size - n - 8: raise ValueError(f"bad tensor offsets: {name}")
                intervals.append((a,b))
                d = desc["dtype"]; dtypes[d] = dtypes.get(d,0) + b-a
                if name != "direct3d_v3_bf16.safetensors" or not key.startswith("stage1536."):
                    active += b-a
            pos=0
            for a,b in sorted(intervals):
                if a != pos: raise ValueError(f"unexpected tensor layout: {name}")
                pos=b
            if not intervals or pos != size-8-n: raise ValueError(f"bad safetensors payload: {name}")
            files[group+"/"+name] = {"dtype_bytes":dtypes, "payload_bytes":pos, "selected_payload_bytes":active}
            total += pos; used += active
    return {"files":files, "selected_payload_bytes":used, "all_payload_bytes":total, "headroom_bytes":HEADROOM}

def gpu_uuid(value):
    """Compare a CUDA device UUID with the driver's GPU-UUID, not its local index."""
    if isinstance(value,bytes): value=value.decode("ascii")
    return str(uuid.UUID(str(value).removeprefix("GPU-")))


def driver_memory():
    """Device-level counters, unaffected by MMGP's torch memory-info hooks."""
    raw = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=uuid,memory.total,memory.free,memory.used",
         "--format=csv,noheader,nounits"], text=True).strip()
    gpu, *numbers = raw.split(",")
    total, free, used = (int(x.strip()) << 20 for x in numbers)
    if total <= 0 or not (0 <= free <= total and 0 <= used <= total) or free+used>total+(2<<20):
        raise RuntimeError("Invalid physical device memory counters")
    return {"uuid":gpu_uuid(gpu.strip()),"total_bytes":total,"free_bytes":free,"used_bytes":used}


def cuda_identity(torch):
    if torch.cuda.device_count()!=1: raise RuntimeError("Expected one CUDA device")
    prop=torch.cuda.get_device_properties(0)
    return {"uuid":gpu_uuid(prop.uuid),"total_bytes":prop.total_memory}


def admit(free_bytes, weight_bytes=0):
    if free_bytes < weight_bytes + HEADROOM:
        raise RuntimeError(f"Strict GPU residency: free {free_bytes/GIB:.2f} GiB, "
                           f"weights estimate {weight_bytes/GIB:.2f} GiB + activation reserve {HEADROOM/GIB:g} GiB. "
                           "Not falling back; explicitly select --residency staged if needed.")

@contextmanager
def _whole_profile(wgp, model_type):
    """Only intercept initialization in this dedicated process; retain all native model/LoRA hooks."""
    old = wgp.offload.profile
    calls = []
    def profile(pipe, *args, **kw):
        if set(pipe) != EXPECTED[model_type] or calls:
            raise RuntimeError("WanGP component contract changed: " + model_type)
        calls.append(True)
        # The pinned Qwen handler requests host gathers even on a 96-GiB card.
        # Undo *only* that opt-in on this instance before MMGP installs hooks.
        if model_type == "supratex_texture":
            emb = pipe["text_encoder"].embed_tokens
            if getattr(emb, "_mm_on_cpu", None) is not True:
                raise RuntimeError("Unexpected Qwen token table policy")
            emb._mm_on_cpu = False
        kw.update(budgets=0, minimumBudget=0, workingVRAM=None, autoPreload=False,
                  coTenantsMap={name:"*" for name in pipe}, pinPool=False, pinnedMemory=False,
                  cpuCompute=False, cpuComputeForce=False, inPlaceWeights=False,
                  extraModelsToQuantize=[], quantizeTransformer=False)
        if any(getattr(mod,"_budget",0) for mod in pipe.values()):
            raise RuntimeError("Component forces block streaming")
        return old(pipe, *args, **kw)
    wgp.offload.profile = profile
    try:
        yield
        if not calls: raise RuntimeError("Native MMGP profile was not constructed")
    finally:
        wgp.offload.profile = old

def _cuda_tensor(t, name):
    if (t.device.type != "cuda" or t.device.index != 0 or getattr(t,"_mm_mapped",False)
            or getattr(t,"is_quantized",False) or hasattr(t,"get_quantized_subtensors")):
        raise RuntimeError("Non-resident weight or buffer: "+name)

def inventory(modules):
    """Measure actual tensors once per storage; require every selected param/buffer on CUDA:0."""
    seen=set(); by_component={}
    for name, mod in modules.items():
        dtypes={}
        for kind, items in (("p",mod.named_parameters()),("b",mod.named_buffers())):
            for key, t in items:
                if not t.numel(): continue
                _cuda_tensor(t, name+"."+kind+"."+key)
                st=t.untyped_storage(); addr=st.data_ptr()
                if addr not in seen:
                    seen.add(addr); d=str(t.dtype); dtypes[d]=dtypes.get(d,0)+st.nbytes()
        if not dtypes: raise RuntimeError("No independent CUDA weights for "+name)
        by_component[name]=dtypes
    return by_component

def _lora_report(transformer):
    # MMGP retains CPU source factors; actual execution uses the *_GPU copies.
    from torch import is_tensor
    def tensors(v):
        if is_tensor(v): yield v
        elif isinstance(v,(list,tuple,dict)):
            for x in (v.values() if isinstance(v,dict) else v): yield from tensors(x)
    tables=getattr(transformer,"_loras_model_data",{})
    active=getattr(transformer,"_loras_active_adapters",())
    if not tables or not active: raise RuntimeError("SUPRA material LoRA not active")
    groups=0; storages={}
    for name,table in tables.items():
        if not any(a in table for a in active): continue
        copies=[t for key,value in table.items() if isinstance(key,str) and key.endswith("_GPU") for t in tensors(value)]
        if not copies: raise RuntimeError("Missing GPU LoRA factors: "+str(name))
        for t in copies:
            _cuda_tensor(t,str(name)); st=t.untyped_storage(); storages[st.data_ptr()]=st.nbytes()
        groups+=1
    if not groups: raise RuntimeError("No active GPU LoRA factor groups")
    return {"groups":groups,"storage_bytes":sum(storages.values())}

class NativeStages:
    """Use the same upstream postprocessor handlers; omit only the UI's between-stage unload policy."""
    def __init__(self, wgp):
        import torch
        from mmgp import allocator
        from shared.cuda_memory import VRAM_ALLOCATOR
        from postprocessing.direct3d_refiner.wgp_bridge import Direct3DRefinerBridge
        from postprocessing.supratex.texturer import SupraTexTexturer
        if VRAM_ALLOCATOR!="vmm" or allocator.active!="vmm":
            raise RuntimeError("Requires physical VMM allocation with spill disabled")
        self.direct=Direct3DRefinerBridge(); self.supra=SupraTexTexturer()
        self.managers={}; self.modules={}; self.loads={}
        for stage,handler in (("direct3d_v3",self.direct), ("supratex_texture",self.supra)):
            t=time.monotonic()
            with _whole_profile(wgp,stage):
                pipe=handler.runtime.model()
            manager=handler.runtime.offloadobj
            if stage=="supratex_texture":
                pipe.material._load_adapter()
                pipe.material.embeddings=pipe.material.embeddings.to("cuda:0")
            # No unused 1536 pass. Its CPU source stays untouched.
            include = EXPECTED[stage] - ({"transformer3"} if stage=="direct3d_v3" else set())
            for name in sorted(include): manager.ensure_model_loaded(name)
            torch.cuda.synchronize()
            if not include.issubset(manager.active_models_ids) or manager.in_place or manager.auto_preload is not None:
                raise RuntimeError("Native MMGP did not fully activate requested components")
            self.managers[stage]=(manager,include)
            self.modules.update({stage+"/"+n:manager.models[n] for n in sorted(include)})
            self.loads[stage]=time.monotonic()-t
    def verify(self):
        from mmgp import allocator
        import torch
        torch.cuda.synchronize()
        stat=allocator.stats()
        if stat["spilled"] or stat["driver_spilled"]: raise RuntimeError("GPU allocator spilled to system RAM")
        if any((not include.issubset(m.active_models_ids) or m.parked or m.in_place
                or m.auto_preload is not None or any(m.cotenants_map.get(k)!="*" for k in include)
                or any(m.cpu_blocks.get(k) for k in include)
                or any(m.blocks_of_modules.get(key) for key in m.blocks_of_modules
                       if "/" in key and key.split("/",1)[0] in include))
               for m,include in self.managers.values()):
            raise RuntimeError("Selected model was evicted")
        sizes=inventory(self.modules)
        pipe=self.supra.runtime.pipe
        _cuda_tensor(pipe.material.embeddings,"SUPRA material embeddings")
        lora=_lora_report(pipe.qwen.transformer)
        device=driver_memory()
        identity=cuda_identity(torch)
        if device["uuid"]!=identity["uuid"]:
            raise RuntimeError("WanGP CUDA and NVML devices differ")
        return {"dtype_bytes":sizes,"lora":lora,"registered_storage_bytes":sum(sum(s.values()) for s in sizes.values()),
                **device,"cuda_identity":identity,"spilled_bytes":stat["spilled"],"driver_spilled_bytes":stat["driver_spilled"]}

def wait_shape(proc, path, timeout=700):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if proc.poll() is not None: raise RuntimeError(f"Resident VecShape worker exited: {proc.returncode}")
        if path.is_file():
            rec=json.loads(path.read_text())
            if rec.get("status")!="passed" or (rec.get("resident") or {}).get("total_bytes",0)<=0 or rec.get("worker_pid")!=proc.pid:
                raise RuntimeError("Missing own VecShape CUDA residency evidence")
            return rec
        time.sleep(.1)
    raise TimeoutError("Resident VecShape worker did not produce the mesh")


def validate_shape_probe(probe, *, expected, pid, parent_pid, nonce, driver):
    """Independent torch allocation evidence is mandatory even if NVML maps the PID.

    NVML's process list may use a namespace invisible inside a Modal container.
    A local PID alone must never be matched to a host PID.
    """
    if (probe.get("nonce")!=nonce or probe.get("worker_pid")!=pid or probe.get("parent_pid")!=parent_pid):
        raise RuntimeError("Stale or foreign VecShape probe")
    inventory=probe.get("resident",{})
    if set(expected or {})!={"dit","decoder","image_encoder"} or inventory.get("modules")!=expected:
        raise RuntimeError("VecShape probe differs from preflight tensor inventory")
    weights=sum(x["parameter_bytes"]+x["buffer_bytes"] for x in expected.values())
    if inventory.get("total_bytes")!=weights or weights<=0:
        raise RuntimeError("Invalid VecShape weight total")
    cuda=probe.get("cuda",{})
    device=cuda.get("driver",{})
    identity=cuda.get("identity",{})
    if (device.get("uuid")!=driver["uuid"] or identity.get("uuid")!=driver["uuid"] or
            device.get("total_bytes")!=driver["total_bytes"] or not 0<identity.get("total_bytes",0)<=driver["total_bytes"]+(1<<20) or
            driver.get("cuda_identity",{}).get("uuid")!=driver["uuid"] or
            driver.get("cuda_identity",{}).get("total_bytes")!=identity["total_bytes"]):
        raise RuntimeError("VecShape and WanGP do not refer to the same physical GPU")
    allocated,reserved=cuda.get("allocated_bytes",0),cuda.get("reserved_bytes",0)
    if cuda.get("allocator_backend")!="native" or not weights<=allocated<=reserved<=device["total_bytes"]:
        raise RuntimeError("Missing native CUDA allocation for all VecShape weights")
    # Driver readings are MiB-rounded and taken independently; tolerate one MiB, not GiBs.
    combined=reserved+driver["registered_storage_bytes"]
    if (device.get("used_bytes",0)+(1<<20)<reserved or driver["used_bytes"]+(1<<20)<combined or
            not 0<=device.get("free_bytes",-1)<=device["total_bytes"]-reserved+(1<<20) or
            not 0<=driver.get("free_bytes",-1)<=driver["total_bytes"]-combined+(1<<20)):
        raise RuntimeError("Physical VRAM cannot contain both resident inventories")
    if driver.get("spilled_bytes")!=0 or driver.get("driver_spilled_bytes")!=0:
        raise RuntimeError("GPU allocator spilled to system RAM")
    nvml=probe.get("process_gpu_memory",{})
    if nvml.get("status")=="measured":
        chain=nvml.get("nspid",[])
        if not (len(chain)>1 and chain[-1]==pid and chain[0]!=pid and nvml.get("nvml_pid")==chain[0]
                and reserved<=(nvml.get("used_gpu_bytes",0)+(1<<20))<=device["total_bytes"]+(1<<20)):
            raise RuntimeError("Invalid NVML process attribution")
    elif nvml.get("status")!="unavailable" or not nvml.get("reason"):
        raise RuntimeError("Missing explicit NVML attribution status")
    return {"resident":inventory,"cuda":cuda,"process_gpu_memory":nvml,"worker_pid":pid,
            "method":"independent CUDA tensor inventory + native allocator + physical UUID/VRAM + liveness"}


def probe_shape(proc, path, expected, driver, timeout=30):
    if proc.poll() is not None: raise RuntimeError("Resident shape worker no longer alive")
    nonce=secrets.token_hex(16)
    proc.stdin.write(("probe "+nonce+"\n").encode("ascii")); proc.stdin.flush()
    probe_path=path.with_suffix(".probe.json")
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if proc.poll() is not None: raise RuntimeError("Resident shape worker exited during probe")
        if probe_path.is_file():
            rec=json.loads(probe_path.read_text())
            if rec.get("nonce")==nonce:
                return validate_shape_probe(rec,expected=expected,pid=proc.pid,parent_pid=os.getpid(),nonce=nonce,driver=driver)
        time.sleep(.05)
    raise TimeoutError("Resident VecShape probe timed out")


def close_shape(proc):
    if proc is None:return
    if proc.stdin and not proc.stdin.closed: proc.stdin.close()
    try: proc.wait(timeout=10)
    except subprocess.TimeoutExpired: proc.kill();proc.wait()
