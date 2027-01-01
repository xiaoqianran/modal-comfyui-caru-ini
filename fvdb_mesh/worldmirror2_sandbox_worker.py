"""Regional scratch worker for WM2 -> existing direct fVDB fusion. No 3DGS training."""
from __future__ import annotations
import contextlib
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path("/tmp/world-mirror")
SOURCE = Path("/opt/hyworld")
PIN = "d78a16c91c7a56488894a1c8de4f5c7cc28aa8b0"
REPO = "tencent/HY-World-2.0"
MODEL = "HY-WorldMirror-2.0/model.safetensors"
CONFIG = "HY-WorldMirror-2.0/config.json"


def load_source():
    # Same SDPA fallback already tested by the earlier native WM2 B200 experiment.
    target = SOURCE/"hyworld2/worldrecon/hyworldmirror/models/layers/attention.py"
    old = "from flash_attn.flash_attn_interface import flash_attn_func as flash_attn_func_v2"
    replacement = ("def flash_attn_func_v2(q,k,v,dropout_p):\n"
                   "        return F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),"
                   "v.transpose(1,2),dropout_p=dropout_p).transpose(1,2).contiguous()")
    data=target.read_text()
    if data.count(old)!=1:
        raise RuntimeError("pinned attention import changed")
    target.write_text(data.replace(old,replacement))
    sys.path.insert(0,str(SOURCE))
    from hyworld2.worldrecon.pipeline import WorldMirrorPipeline
    return WorldMirrorPipeline


def verified_weights():
    from huggingface_hub import hf_hub_download
    dest=ROOT/"weights"
    weights=Path(hf_hub_download(REPO,MODEL,revision=PIN,local_dir=dest))
    with weights.open("rb") as f:
        if (weights.stat().st_size!=5053553272
                or hashlib.file_digest(f,"sha256").hexdigest()!="9fff06539d3d9e85338d7de1ffb5afffb7739fa5bf4d62b4b7c319b5ecdde54f"):
            raise ValueError("WM2 checkpoint SHA mismatch")
    config=Path(hf_hub_download(REPO,CONFIG,revision=PIN,local_dir=dest)).read_bytes()
    if len(config)!=842 or hashlib.sha1(b"blob 842\0"+config).hexdigest()!="ea1f6a963c9ab7a1fef594289c9dc6a95679d408":
        raise ValueError("WM2 config git blob mismatch")
    return dest


def main(mode):
    if __package__:
        from scripts.world_region_policy import require_region
    else:
        from world_region_policy import require_region
    require_region(os.environ.get("MODAL_REGION"))
    ROOT.mkdir(exist_ok=True)
    import torch, fvdb
    from fvdb_mesh.prepare import prepare,digest
    from fvdb_mesh.direct import fuse
    from world_orbit import inspect_outputs
    pipeline=load_source()
    assert all(hasattr(fvdb.Grid,k) for k in ("marching_cubes","integrate_tsdf_with_features"))
    if mode=="preflight":
        assert "sm_120" in str(torch._C._cuda_getArchFlags())
        print(json.dumps({"worldmirror2_import":True,"torch":str(torch.__version__),
                          "fvdb_import":True,"attention":"torch SDPA"}),flush=True)
        return
    if (torch.cuda.device_count()!=1 or torch.cuda.get_device_capability()!=(12,0)
            or "PRO 6000" not in torch.cuda.get_device_name()):
        raise RuntimeError("expected one RTX PRO 6000")
    begin=time.monotonic()
    weights=verified_weights()
    downloaded=time.monotonic()
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    output=ROOT/"prediction"
    with (ROOT/"local-engine.log").open("w") as local_log, contextlib.redirect_stdout(local_log), contextlib.redirect_stderr(local_log):
        pipe=pipeline.from_pretrained(str(weights),enable_bf16=True,use_fsdp=False,fsdp_cpu_offload=False)
        assert all(p.is_cuda for p in pipe.model.parameters())
        torch.cuda.synchronize()
        loaded=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        pipe(str(ROOT/"views"),str(output),target_size=518,strict_output_path=str(output),
             sky_mask_source="model",save_depth=True,save_normal=True,save_points=True,
             save_gs=True,save_camera=True,save_sky_mask=True)
        torch.cuda.synchronize()
        predicted=time.monotonic()
        peak=torch.cuda.max_memory_allocated()/2**30
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    inspection=inspect_outputs(output,16,require_baseline=True)
    records={p.relative_to(output).as_posix():[p.stat().st_size,digest(p)]
             for p in output.rglob("*") if p.is_file()}
    manifest=output/"manifest.json"
    manifest.write_text(json.dumps(records,indent=2))
    aligned=ROOT/"aligned"
    prepare(output,ROOT/"views",manifest,aligned,image_receipt=ROOT/"image-receipt.json",
            copy_splats=False,use_sky_mask=True)
    prepared=time.monotonic()
    mesh=ROOT/"mesh.ply"
    geometry=fuse(aligned/"scene.npz",mesh)
    torch.cuda.synchronize()
    done=time.monotonic()
    files=[mesh,*(p for p in output.rglob("*") if p.is_file()),aligned/"manifest.json"]
    report={"geometry":geometry,"inspection":inspection,"gpu":torch.cuda.get_device_name(),
            "engine":"official WM2 with verified-compatible SDPA adapter, direct fVDB",
            "seconds":{"download":downloaded-begin,"load":loaded-downloaded,"predict":predicted-loaded,
                       "prepare":prepared-predicted,"fuse":done-prepared,"total":done-begin},
            "peak_allocated_GiB":peak,"production_collision_ready":False,
            "artifacts":{p.relative_to(ROOT).as_posix():{"bytes":p.stat().st_size,"sha256":digest(p)} for p in files}}
    (ROOT/"report.json").write_text(json.dumps(report,indent=2))
    print("WORLD_MIRROR_FVDB_COMPLETE",flush=True)


if __name__=="__main__":
    main(sys.argv[1])
