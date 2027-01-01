"""One opt-in L40S invocation on the already validated SM89 image."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

from .fixed_color import BASE_IMAGE_ID,BASE_ENV,BASE_PROFILE,source_fingerprints,verify_file,file_record,validate_run_id
from .stage import STORE,ROOT

GPU_TIMEOUT=240
STARTUP_TIMEOUT=150
PRIOR_PREP="01ffd0f48fcd487e82b3aa55755b53b3"
PRIOR_RUN="4e887789ef894f459643696468322817"
PRIOR_APP="ap-UZ2JcTJXIlopLMCnxxxQh9"
PRIOR_REL=f"fixed-color/{PRIOR_PREP}/runs/{PRIOR_RUN}/capture"
FILES={
 "input.npz":{"bytes":74292834,"sha256":"caa19eb6087c1f654fd4c60979f5a25a6a998b21555a0088d142dce1af631f1a"},
 "input.json":{"bytes":697,"sha256":"31572aba9dbbfe8a133ddd272adef5b45347ac7de7311c1fd306abeb4e823a86"},
 "diffusion.safetensors":{"bytes":29896972,"sha256":"03105171686b731ac158ca3f8af713561696fd74a6fdbfde5001a476c76f8c13"},
 "diffusion.json":{"bytes":7989,"sha256":"b25e08690d0498dc84949089a098c25b5df0845b5632a305dd74e3d3cc01fc43"},
}

def plan():
    return {"app":"kandi-texture-ab-l40s","base_image":BASE_IMAGE_ID,"profile":BASE_PROFILE,"environment":BASE_ENV,
            "gpu":"L40S","gpu_count":1,"cpu":4,"memory_mib":[16384,65536],"timeout_s":GPU_TIMEOUT,
            "startup_timeout_s":STARTUP_TIMEOUT,"retries":0,"max_containers":1,"min_containers":0,
            "geometry_calls":0,"bake_calls":0,"diffusion_calls_max":2,"material_cfg":1.5,"albedo_cfg":[2.5,4.0],
            "capture":PRIOR_REL,"capture_files":FILES,"source_app":PRIOR_APP,
            "approval_scope":"one bounded inference job, no CPU cloud/download/retry"}

def make_app():
    import modal
    here=Path(__file__).resolve().parent
    base=modal.Image.from_id(BASE_IMAGE_ID)
    if base.object_id!=BASE_IMAGE_ID:raise RuntimeError("precompiled image identity mismatch")
    image=base.add_local_dir(here,"/root/kandinsky3d_lane",copy=True,ignore=["**/__pycache__/**","**/*.pyc"])
    volume=modal.Volume.from_name(STORE,environment_name=BASE_ENV,create_if_missing=False,version=2)
    app=modal.App("kandi-texture-ab-l40s")
    infer=app.function(image=image,gpu="L40S",cpu=4,memory=(16384,65536),timeout=GPU_TIMEOUT,
          startup_timeout=STARTUP_TIMEOUT,min_containers=0,max_containers=1,buffer_containers=0,
          retries=0,single_use_containers=True,scaledown_window=2,volumes={"/data":volume})(infer_ab)
    return app,infer,image,volume

def infer_ab(run_id,source_commit,expected_source):
    import modal
    volume=modal.Volume.from_name(STORE,environment_name=BASE_ENV,create_if_missing=False,version=2)
    return run_gpu(run_id,source_commit,expected_source,volume)

def run_gpu(run_id,source_commit,expected_source,volume):
    import re
    import os
    import subprocess
    from threading import Thread
    from importlib import metadata
    from contextlib import contextmanager
    import numpy as np
    import torch
    from safetensors.torch import save_file
    from .contracts import validate_gpu
    from .stage import require_ready,directory
    from .memory_probe import host_snapshot
    from .fixed_color import check_source_contract
    from .texture_ab import load_trace,replay_guidance_variant,baseline_parity,guidance_metrics,BASE_CFG,CANDIDATE_CFG
    validate_run_id(run_id)
    if not re.fullmatch("[a-f0-9]{40}",source_commit) or source_fingerprints()!=expected_source:
        raise RuntimeError("unapproved source commit or worker fingerprint changed")
    validate_gpu("L40S",torch.cuda.device_count(),torch.cuda.get_device_name(),torch.cuda.get_device_capability())
    if torch.__version__!="2.7.1+cu128" or torch.version.cuda!="12.8" or torch.cuda.get_device_properties(0).total_memory<40*2**30:
        raise RuntimeError("wrong engine/GPU ABI")
    if metadata.version("diffusers")!="0.35.1":
        raise RuntimeError("wrong pinned Diffusers version")
    if os.environ.get("HF_HUB_OFFLINE")!="1" or os.environ.get("TRANSFORMERS_OFFLINE")!="1":
        raise RuntimeError("offline weights mode lost")
    volume.reload()
    out=ROOT/"texture-ab"/run_id;out.mkdir(parents=True,exist_ok=False)
    report={"run_id":run_id,"source_commit":source_commit,"source_fingerprints":expected_source,
            "plan":plan(),"actual_gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__),
            "cuda":torch.version.cuda,"gpu_device_capability":list(torch.cuda.get_device_capability()),
            "sdpa_enabled":{"flash":torch.backends.cuda.flash_sdp_enabled(),"mem_efficient":torch.backends.cuda.mem_efficient_sdp_enabled(),
                            "math":torch.backends.cuda.math_sdp_enabled(),"cudnn":torch.backends.cuda.cudnn_sdp_enabled()},
            "stage_s":{},"artifacts":{},"completed_calls":0,"status":"running"}
    def write_report():
        path=out/"receipt.json";tmp=out/"receipt.json.partial"
        tmp.write_text(json.dumps(report,indent=2),encoding="utf-8");tmp.replace(path);volume.commit()
    @contextmanager
    def timed(name):
        torch.cuda.synchronize();t=perf_counter()
        try:yield
        finally:
            torch.cuda.synchronize();report["stage_s"][name]=round(perf_counter()-t,5)
    peak=[None];host_peak=[None];started=perf_counter()
    torch.cuda.reset_peak_memory_stats()
    smi=subprocess.Popen(["nvidia-smi","--id=0","--query-gpu=memory.used,driver_version","--format=csv,noheader,nounits","--loop-ms=500"],
                         stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
    def sample():
        for l in smi.stdout:
            fields=l.strip().split(",")
            if len(fields)==2 and fields[0].isdigit():
                peak[0]=max(peak[0] or 0,int(fields[0]));report["driver"]=fields[1].strip()
            m=host_snapshot()["cgroup_current_bytes"]
            if m is not None:host_peak[0]=max(host_peak[0] or 0,m)
    reader=Thread(target=sample,daemon=True);reader.start()
    try:
        with timed("capture_verify"):
            cap=ROOT/PRIOR_REL
            for name,rec in FILES.items():verify_file(cap/name,rec)
            trace=load_trace(cap,expected_input_sha256=FILES["input.npz"]["sha256"],
                             expected_trace_sha256=FILES["diffusion.safetensors"]["sha256"])
        with timed("load_pinned_bf16_model"):
            require_ready("tex")
            from kandinsky3d import Kandinsky3DTexturePipeline
            from kandinsky3d.pipelines.kandinsky3d_texture import pipeline_kandinsky3d_texture as texmod
            from kandinsky3d.ops import custom_ops
            from unittest.mock import patch
            check_source_contract("/opt/Kandinsky3D/kandinsky3d/pipelines/kandinsky3d_texture/pipeline_kandinsky3d_texture.py")
            def no_build(*a,**kw):raise RuntimeError("native wheel missing; no GPU build")
            with patch.object(custom_ops,"load_ext",no_build):
                pipe=Kandinsky3DTexturePipeline.from_pretrained(str(directory("tex")),torch_dtype=torch.bfloat16,local_files_only=True)
                pipe.to("cuda")
        def persist(label,res):
            path=out/(label+".safetensors")
            save_file({"views":torch.from_numpy(np.stack(res["views"])).contiguous(),
                       "final_latents":res["latents"].contiguous()},str(path))
            report["artifacts"][path.name]=file_record(path)
        results={}
        with timed("baseline_dit"):
            baseline=replay_guidance_variant(pipe,texmod,trace,BASE_CFG);results[BASE_CFG]=baseline
        report["completed_calls"]=1
        with timed("baseline_checkpoint"):
            persist("baseline",baseline)
            report["baseline_parity"]=baseline_parity(trace,baseline)
        report["status"]="baseline_passed" if report["baseline_parity"]["pass"] else "baseline_mismatch"
        write_report()
        if not report["baseline_parity"]["pass"]:
            print("Baseline parity failed; candidate not invoked",flush=True)
            return report
        with timed("candidate_dit"):
            candidate=replay_guidance_variant(pipe,texmod,trace,CANDIDATE_CFG);results[CANDIDATE_CFG]=candidate
        report["completed_calls"]=2
        with timed("candidate_checkpoint"):
            persist("candidate",candidate)
            report["metrics"]=guidance_metrics(trace,results)
        report["status"]="ok"
    except BaseException as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}"[:2048]);raise
    finally:
        smi.terminate()
        try:smi.wait(timeout=3)
        except subprocess.TimeoutExpired:smi.kill();smi.wait()
        reader.join(timeout=2)
        report["compute_wall_s"]=round(perf_counter()-started,5)
        report["gpu_nvml_peak_mib_sampled_500ms"]=peak[0]
        report["host_cgroup_peak_sampled_500ms_bytes"]=host_peak[0]
        report["host_final"]=host_snapshot()
        report["torch_peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
        report["torch_peak_reserved_bytes"]=torch.cuda.max_memory_reserved()
        write_report()
    return report
