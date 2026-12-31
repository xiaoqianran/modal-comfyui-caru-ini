"""Single model in one subprocess, so all allocations are freed before the next model."""
import gc
import json
import sys
import time
from pathlib import Path

def main(model, folder, output):
    import numpy as np
    import torch
    from .analytic_room import depth_error
    from .benchmark import checked_scene
    from .direct import fuse
    from .prediction_frames import convert
    from .prepare import digest
    clock=time.perf_counter
    start=clock()
    weights=Path("/data/weights")/model/"model.safetensors"
    images=folder/"images"
    pred=folder/model
    scene=folder/(model+"-scene")
    t=clock()
    torch.cuda.reset_peak_memory_stats()
    if model=="worldmirror3":
        from worldmirror3.pipeline import WorldMirrorPipeline
        from worldmirror3.runtime.config import InferenceConfig
        config=InferenceConfig(align=False,sky_filter=False,visibility_filter=False,target_size=512,
                               edge_threshold=0.,max_frames=16,export_format=("frames",))
        pipe=WorldMirrorPipeline.from_pretrained(checkpoint=weights,config=config)
    elif model=="delta3r":
        from delta3r.pipeline import Delta3RPipeline
        from wm_common.utils.export import export_sequence
        pipe=Delta3RPipeline(checkpoint=weights)
    else: raise ValueError(model)
    backend=pipe.backend
    if backend!="torch": raise ValueError(f"expected torch SDPA, got {backend}")
    torch.cuda.synchronize()
    loaded=clock()
    if model=="worldmirror3":
        pipe(str(images),str(pred))
        pipe.close()
    else:
        files=sorted(images.glob("*.png"))
        with torch.inference_mode():
            export_sequence(pred,files,pipe.iter_predictions(files,"kv"),dict(pipe.metadata,model=model),
                            mode="kv",formats=("frames",))
    torch.cuda.synchronize()
    predicted=clock()
    peak=torch.cuda.max_memory_allocated()/2**30
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    conv=convert(pred,scene)
    parsed=checked_scene(scene/"scene.npz")
    quality=depth_error(parsed,np.load(folder/"truth.npy",allow_pickle=False))
    prepared=clock()
    torch.cuda.reset_peak_memory_stats()
    mesh=output/(model+".ply")
    geom=fuse(scene/"scene.npz",mesh)
    torch.cuda.synchronize()
    fused=clock()
    info=dict(model=model,backend=backend,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
              frames=conv["frame_count"],shape=list(parsed["depth"].shape),
              load_s=round(loaded-t,3),predict_and_export_s=round(predicted-loaded,3),adapt_and_check_s=round(prepared-predicted,3),
              fusion_and_write_s=round(fused-prepared,3),worker_s=round(fused-start,3),
              prediction_peak_allocated_GiB=round(peak,3),fusion_peak_allocated_GiB=round(torch.cuda.max_memory_allocated()/2**30,3),
              geometry=geom,quality=quality,bytes=mesh.stat().st_size,sha256=digest(mesh))
    (output/(model+".json")).write_text(json.dumps(info,indent=2))
if __name__=="__main__": main(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
