"""Native CUDA worker. Tensor and camera objects stay alive across graph nodes."""
import json, os, sys, socket, time, traceback
from pathlib import Path
import wangp_runner as w
import torch
from PIL import Image

root = Path(os.environ["CHAIN_DIR"])
paths, fingerprint = w._cache()
if fingerprint != json.loads(os.environ["CHAIN_CACHE"]):
    raise RuntimeError("Cache changed since preflight")

from functools import lru_cache
import atexit, subprocess
from sparse_windows import packed_windows
from resident_3d import admit, checkpoint_plan, driver_memory, wait_shape, close_shape

@lru_cache(maxsize=1)
def load_native():
    sys.path.insert(0,str(w.ROOT))
    from shared.api import init
    config = root/"wgp_config.json"
    config.write_text(json.dumps(dict(w.source_configuration(paths.values()),vram_allocator="vmm")))
    session = init(root=w.ROOT,config_path=config,output_dir=root/"native",
                   cli_args=["--offline","--attention","sdpa","--profile","1","--vram-allocator","vmm"],
                   console_isatty=False)
    import wgp
    from models.supratex import supratex_main
    from uv_atlas import install_supratex_adapter
    from resident_3d import NativeStages
    from shared.mesh3d.glb import load_mesh, mesh_to_glb
    from shared.attention import attention_shared_state
    stats = {}
    install_supratex_adapter(supratex_main,stats,texture_size=4096)
    handlers = NativeStages(wgp)
    return session, handlers, stats

@lru_cache(maxsize=1)
def shape_service():
    from vecshape_runner import DEPS_ROOT, SOURCE_ROOT
    env = dict(os.environ, PYTHONPATH=DEPS_ROOT+":"+SOURCE_ROOT, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    proc = subprocess.Popen([sys.executable, "/opt/chain/shape_service.py", root,
                             paths["vecshape"],paths["dinov2"]], env=env,stdin=subprocess.PIPE)
    atexit.register(close_shape,proc)
    return proc


def stages(out):
    reference = out/"reference.png"
    obj = out/"shape.ply"
    receipt = out/"shape.json"
    reused = bool(load_native.cache_info().currsize)
    if not reused:
        admit(driver_memory()["free_bytes"],checkpoint_plan(paths)["selected_payload_bytes"])
    start = time.monotonic()
    proc = shape_service()
    proc.stdin.write((out.name+"\n").encode())
    proc.stdin.flush()
    session, handlers, stats = load_native()
    loaded = time.monotonic()
    shape = wait_shape(proc,receipt)
    if proc.poll() is not None or shape["job"]!=out.name or shape["faces"] <= 0 or not obj.stat().st_size:
        raise RuntimeError("VecShape failed to produce a valid PLY")
    yield {"faces":shape["faces"],"infer":shape["seconds"],"grid_cache":shape["grid_cache"],"shape_sequence":shape["sequence"],"reused":reused,
           "native_load_s":loaded-start,"export_s":shape["export_seconds"]}
    from shared.mesh3d.glb import load_mesh, mesh_to_glb
    from shared.attention import attention_shared_state
    stats.clear()
    ref = Image.open(reference).convert("RGBA")
    with attention_shared_state():
        with packed_windows(os.environ.get("CHAIN_PACKED","0")=="1") as metrics:
            mesh = handlers.direct.upscale(load_mesh(obj),"direct3d_v3",level=1024,max_faces=0,reference_image=ref,seed=42)
        torch.cuda.synchronize()
        faces = int(mesh.faces.shape[0])
        if not faces: raise ValueError("Empty refined geometry")
        yield {"faces":faces,"sparse":metrics,"loads":{} if reused else handlers.loads}
        mesh = handlers.supra.texture(mesh,"supratex",reference_image=ref,texture_size=4096,max_faces=0,seed=42)
        path = out/"result.glb"
        path.write_bytes(mesh_to_glb(mesh.to("cpu")))
        info = w.inspect_glb(path,require_native_camera=False)
        from shared.mesh3d.render import preview
        from shared.utils.mesh_outputs import save_preview
        save_preview(preview(mesh).cpu(),str(path))
        atlas, = stats["uv_atlas"]
        if atlas["backend"] != "sprint3d_gpu_atlas":
            raise RuntimeError("Unexpected UV backend")
        info["uv"] = {k:atlas[k] for k in ("flipped_faces","overlap_texels","adapter_seconds")}
        yield info

with socket.socket(fileno=int(sys.argv[1])) as sock, sock.makefile("rwb") as pipe:
    while line := pipe.readline():
        job = line.decode().strip()
        if len(job)!=32 or any(c not in "0123456789abcdef" for c in job):
            raise ValueError("Invalid job ID")
        generator = stages(root/job)
        for name in ("vecshape","direct11","supra"):
            if pipe.readline().decode().strip()!=name:
                raise RuntimeError("Invalid stage order")
            started=time.monotonic()
            try:
                record=dict(next(generator),ok=True,stage=name,seconds=time.monotonic()-started)
            except Exception as exc:
                traceback.print_exc()
                record=dict(ok=False,error=str(exc))
            print("STAGE_RESULT",record,flush=True)
            pipe.write((json.dumps(record)+"\n").encode())
            pipe.flush()
            if not record["ok"]: sys.exit(1)
        generator.close()
        torch.cuda.empty_cache()
