"""Explicit opt-in fixed-buffer texture DiT A/B; not a production runner.

The captured VAE posteriors, raw noise and conditioning inputs are replayed.
Only albedo CFG changes; no weights download, image/mesh regeneration or bake.
The caller must already have an approved bounded inference worker and loaded
pinned texture model. This module's CLI only validates the capture on CPU.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
from unittest.mock import patch

from .def_replay import UPSTREAM, _read_capture
from .fixed_color import DiffusionTrace, QUALITY, SEED, array_sha, verify_file

POSTERIORS = ("unused_canvas", "source", "mask", "position", "normal", "material_start")
BASE_CFG = 2.5
CANDIDATE_CFG = 4.0


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _sha(value):
    return DiffusionTrace._fingerprint(value)[1]


def _canvas(tiles):
    import torch
    return torch.cat([torch.cat(tiles[i : i + 2], dim=2) for i in range(0, 6, 2)], dim=1)[None]


@dataclass
class FixedTrace:
    rgba: object
    positions: list
    normals: list
    views: list
    rendered: list
    tensors: dict
    receipt: dict
    source_sha256: str


def rebuild_encode_inputs(rgba, positions, normals):
    """Independent CPU reconstruction of pinned square 512-pixel input contract."""
    import torch
    _require(tuple(rgba.shape) == (512, 512, 4) and rgba.dtype == torch.uint8, "expected captured 512 RGBA")
    _require(len(positions) == len(normals) == 6, "expected six ordered views")
    for p, n in zip(positions, normals):
        for t in (p, n):
            _require(tuple(t.shape) == (512, 512, 3) and t.dtype == torch.float32 and
                     bool(torch.isfinite(t).all()), "invalid conditioning map")
        _require(float(p.abs().max()) <= 0.501 and float(n.min()) >= 0 and
                 float(n.max()) <= 1, "unexpected position/normal encoding")
    rgba = rgba.float() / 255
    rgb = rgba[..., :3].permute(2, 0, 1)
    mask = (rgba[..., 3] > 128.0 / 255.0).float()[None]
    source = rgb * mask
    signed_normal = _canvas([n.permute(2, 0, 1) for n in normals]) * 2 - 1
    roughness = torch.where((signed_normal == -1).all(dim=1, keepdim=True), -1., 1.)
    material = torch.cat([-torch.ones_like(roughness), roughness, -torch.ones_like(roughness)], dim=1)
    return [
        _canvas([source] * 6) * _canvas([mask.expand(3, -1, -1)] * 6) * 2 - 1,
        source[None] * 2 - 1,
        mask.expand(3, -1, -1)[None],
        _canvas([p.permute(2, 0, 1) for p in positions]),
        signed_normal,
        material,
    ]


def verify_trace(trace):
    import torch
    import numpy as np
    t, d = trace.tensors, trace.receipt
    inputs = rebuild_encode_inputs(trace.rgba, [torch.from_numpy(p) for p in trace.positions],
                                   [torch.from_numpy(n) for n in trace.normals])
    _require([_sha(x) for x in inputs] == d["encode_input_fingerprints"], "CPU/recorded VAE input mismatch")
    for i in range(6):
        expected = (1, 16, 64, 64) if i in (1, 2) else (1, 16, 192, 128)
        _require(tuple(t[f"vae_posterior_{i}"].shape) == expected and
                 t[f"vae_posterior_{i}"].dtype == torch.float32, "posterior contract changed")
    for k in ("initial_noise", "initial_dit_latents"):
        _require(tuple(t[k].shape) == (1, 32, 192, 128) and
                 t[k].dtype == torch.bfloat16, "initial latent contract changed")
    _require(torch.equal(t["initial_noise"][:, :16], t["initial_dit_latents"][:, :16]) and
             torch.equal(t["vae_posterior_5"].to(torch.bfloat16), t["initial_dit_latents"][:, 16:]),
             "recorded noise/PBR override mismatch")
    _require(tuple(t["scheduler_timesteps"].shape) == (20,) and
             tuple(t["scheduler_sigmas"].shape) == (21,), "scheduler count mismatch")
    raw_t = np.linspace(1000,1,20).astype(np.int64).astype(np.float32)
    mu = np.sqrt((192*128/4)/256)*.75 + .25
    raw_s = raw_t / 1000
    expected_s = np.append(mu/(mu+(1/raw_s-1)),0).astype(np.float32)
    _require(np.array_equal(raw_t,t["scheduler_timesteps"].numpy()) and
             np.max(np.abs(expected_s-t["scheduler_sigmas"].numpy()))<=1e-7,
             "recorded scheduler differs from pinned deterministic schedule")
    for i,n in enumerate(trace.normals):
        _require(np.array_equal(np.any(n!=0,axis=-1),trace.rendered[i]["depth"]>0),
                 f"normal/depth visibility disagreement at view {i}")
    return {"capture_input_sha256": trace.source_sha256, "vae_inputs_exact": 6,
            "pbr_initial_override_exact": True, "scheduler_steps": 20}


def load_trace(directory, *, expected_input_sha256, expected_trace_sha256):
    """Load only verified private actual capture; manifest and tensors must agree."""
    import numpy as np
    import torch
    from safetensors.torch import load_file
    directory = Path(directory)
    arrays, source = _read_capture(directory, "input")
    _require(source["contract"] == "kandinsky-def-capture-v1" and source["upstream"] == UPSTREAM and
             source["kind"] == "actual_model_prediction" and source["sha256"] == expected_input_sha256,
             "not the approved actual capture")
    receipt = json.loads((directory / "diffusion.json").read_text("utf-8"))
    _require(receipt["capture_input_sha256"] == expected_input_sha256 and
             receipt["artifact"]["sha256"] == expected_trace_sha256 and
             receipt["seed"] == SEED and receipt["calls"] == receipt["noise_calls"] == 1 and
             receipt["scheduler_steps"] == QUALITY["num_inference_steps"] and
             receipt["vae_posterior_order"] == list(POSTERIORS),
             "incorrect diffusion provenance")
    path = directory / "diffusion.safetensors"
    verify_file(path, receipt["artifact"])
    tensors = load_file(str(path), device="cpu")
    _require(set(tensors) == set(receipt["tensors"]), "unexpected trace tensor set")
    for key, value in tensors.items():
        _require(_sha(value) == receipt["tensors"][key], f"trace tensor SHA/shape/dtype mismatch: {key}")
        _require(not value.is_floating_point() or bool(torch.isfinite(value).all()), "nonfinite trace tensor")
    positions = [arrays[f"{i}_position"] for i in range(6)]
    _require([array_sha(x) for x in positions] == receipt["position_sha256"], "position hash mismatch")
    normals = [tensors[f"normal_{i}"].numpy() for i in range(6)]
    rendered = [{key: arrays[f"{i}_{key}"] for key in ("position", "depth", "cosine", "world_to_camera")}
                for i in range(6)]
    views = [arrays[f"{i}_view"] for i in range(6)]
    _require(all(x.shape == (512,512,5) and x.dtype == np.float32 and
                 np.isfinite(x).all() and 0 <= x.min() <= x.max() <= 1 for x in views), "bad raw view output")
    trace = FixedTrace(tensors["aligned_rgba"],positions,normals,views,rendered,tensors,receipt,expected_input_sha256)
    verify_trace(trace)
    return trace


@contextmanager
def replay_inputs(pipe, module, trace):
    """Replay immutable captured inputs; validate each live _encode call and first step.

    The actual scheduler must be deterministic. The explicit generator is not used
    to sample new noise; an independent copy is returned every invocation.
    """
    import torch
    seen = {"encode": 0, "noise": 0, "steps": 0}
    original_step = pipe.scheduler.step
    t, d = trace.tensors, trace.receipt
    def encode(x):
        index = seen["encode"]
        _require(index < 6 and _sha(x) == d["encode_input_fingerprints"][index],
                 f"live VAE input fingerprint changed at {index}")
        seen["encode"] += 1
        return t[f"vae_posterior_{index}"].to(device=x.device, copy=True)
    def noise(shape, *, device, dtype, generator):
        value = t["initial_noise"]
        _require(seen["noise"] == 0 and tuple(shape) == tuple(value.shape) and
                 dtype == value.dtype and generator.initial_seed() == SEED, "unexpected noise request")
        seen["noise"] += 1
        return value.to(device=device, copy=True)
    def step(prediction, timestep, sample, *args, **kwargs):
        if seen["steps"] == 0:
            _require(_sha(sample) == _sha(t["initial_dit_latents"]), "live post-PBR initial latent changed")
            for key, value in (("scheduler_timesteps",pipe.scheduler.timesteps),
                               ("scheduler_sigmas",pipe.scheduler.sigmas)):
                _require(_sha(value) == _sha(t[key]), f"live {key} changed")
        steps = seen["steps"]
        _require(steps < 20 and float(timestep) == float(t["scheduler_timesteps"][steps]),
                 "scheduler step/order changed")
        seen["steps"] += 1
        return original_step(prediction,timestep,sample,*args,**kwargs)
    with patch.object(pipe, "_encode", encode), patch.object(module, "randn_tensor", noise), \
            patch.object(pipe.scheduler, "step", step):
        yield seen
    _require(seen == {"encode":6,"noise":1,"steps":20}, "incomplete replay hooks")


def validate_model(pipe):
    import torch
    for key, expected in QUALITY.items():
        _require(getattr(pipe.config,key) == expected, f"pipeline config drift: {key}")
    vae, dit, sched = pipe.vae.config, pipe.transformer.config, pipe.scheduler.config
    for key, expected in {"latent_channels":16,"scaling_factor":1.0,"shift_factor":0.0}.items():
        _require(getattr(vae,key) == expected,f"VAE config drift: {key}")
    for key, expected in {"in_channels":64,"out_channels":32,"patch_size":2}.items():
        _require(getattr(dit,key) == expected,f"DiT config drift: {key}")
    _require(pipe.vae.dtype == pipe.transformer.dtype == torch.bfloat16,"expected BF16 texture components")
    _require(sched.stochastic_sampling is False and sched.time_shift_type == "linear" and
             sched.num_train_timesteps == 1000,"expected deterministic pinned scheduler")


def raw_views(pipe, result):
    import numpy as np
    a, m = pipe._split_contact_sheet(result.albedo[0]), pipe._split_contact_sheet(result.material[0])
    return [np.concatenate((x,y[...,1:2],y[...,:1]),-1) for x,y in zip(a,m)]


def replay_guidance_variant(pipe,module,trace,scale):
    """One approved, explicit variant. No allocation or downloads here."""
    import torch
    import numpy as np
    from PIL import Image
    _require(scale in (BASE_CFG,CANDIDATE_CFG),"unsupported CFG")
    verify_trace(trace)
    validate_model(pipe)
    device = pipe._execution_device
    image = Image.fromarray(trace.rgba.numpy(), mode="RGBA")
    generator = torch.Generator(device=device).manual_seed(SEED)
    with replay_inputs(pipe,module,trace):
        out=pipe.generate_texture_maps(image,position_maps=trace.positions,normal_maps=trace.normals,
                      generator=generator,num_inference_steps=20,guidance_scale=scale,
                      material_guidance_scale=1.5,output_type="pt",return_dict=True)
    views=raw_views(pipe,out)
    _require(len(views)==6 and all(x.shape==(512,512,5) and np.isfinite(x).all() and
                                  0<=x.min()<=x.max()<=1 for x in views),"invalid replay output")
    _require(not out.latents.is_floating_point() or bool(torch.isfinite(out.latents).all()),"nonfinite final latent")
    return {"views":views,"latents":out.latents.detach().cpu().clone()}


def replay_guidance_pair(pipe, module, trace):
    """Two opt-in DiT calls; standalone helper used by CPU fixtures.

    The bounded cloud worker gates the second call using baseline_parity and
    writes the baseline checkpoint before proceeding.
    """
    return {scale:replay_guidance_variant(pipe,module,trace,scale) for scale in (BASE_CFG,CANDIDATE_CFG)}


def baseline_parity(trace, result):
    """Same-L40S capture parity, fail closed on foreground channel drift."""
    import numpy as np
    records=[]
    for i,(old,new,r) in enumerate(zip(trace.views,result["views"],trace.rendered)):
        mask=r["depth"]>0
        _require(mask.any() and old.shape==new.shape,"baseline parity shape/visibility drift")
        delta=np.abs(new-old)
        visible=delta[mask]
        mae=visible.mean(0);p99=np.quantile(visible,.99,axis=0)
        records.append({"view":i,"visible":int(mask.sum()),"different_values":int(np.count_nonzero(delta)),
                        "raw_max_abs_by_channel":delta.max((0,1)).tolist(),
                        "visible_mae_by_channel":mae.tolist(),"visible_p99_by_channel":p99.tolist(),
                        "pass":bool(np.all(mae<=.01) and np.all(p99<=.05))})
    _require(len(records)==6,"baseline parity requires six views")
    return {"thresholds":{"visible_mae_each_channel_max":.01,"visible_p99_each_channel_max":.05},
            "views":records,"bitwise_equal":all(x["different_values"]==0 for x in records),
            "pass":all(x["pass"] for x in records)}


def guidance_metrics(trace, runs):
    """Report visible reference fidelity, original prediction parity and MR drift.

    The comparison is to appearance in the supplied test image, not calibrated
    light-independent physical albedo. Back/side views have no reference truth.
    """
    import numpy as np
    from scipy.ndimage import binary_erosion
    front = []
    for r in trace.rendered:
        cam = -r["world_to_camera"][:,:3].T @ r["world_to_camera"][:,3]
        front.append(float((cam/np.linalg.norm(cam)) @ np.array([0,-1,0])))
    i = int(np.argmax(front))
    _require(front[i] > .996,"no independently known front camera")
    ref=trace.rgba.numpy()
    rgb=ref[...,:3].astype(np.float32)/255
    m=binary_erosion((ref[...,3]>128)&(trace.rendered[i]["depth"]>0),iterations=2)&(trace.rendered[i]["cosine"]>.75)
    _require(int(m.sum()) >= 1000,"insufficient visible reference pixels")
    color_mask=((rgb[...,0]>.4)&(rgb[...,1]>.3)&(rgb[...,0]>1.4*rgb[...,2])&
                (rgb[...,1]>1.2*rgb[...,2]))&m
    luma=np.array([.2126,.7152,.0722])
    def stats(views):
        actual=views[i][...,:3]
        return {"front_reference_rgb_mae":float(np.abs(actual[m]-rgb[m]).mean()),
           "front_median_srgb_luma":float(np.median(actual[m]@luma)),
           "front_gold_reference_pixels":int(color_mask.sum()),
           "front_gold_rgb_mae":float(np.abs(actual[color_mask]-rgb[color_mask]).mean()) if color_mask.any() else None,
           "six_view_median_srgb_luma":[float(np.median(x[...,:3][r["depth"]>0]@luma)) for x,r in zip(views,trace.rendered)]}
    base,candidate=runs[BASE_CFG]["views"],runs[CANDIDATE_CFG]["views"]
    return {"front_index":i,"pixels":int(m.sum()),"reference_median_srgb_luma":float(np.median(rgb[m]@luma)),
        "original":stats(trace.views),"baseline":stats(base),"candidate":stats(candidate),
        "baseline_original_raw_mae_by_channel":np.mean([np.abs(x-y).mean(axis=(0,1)) for x,y in zip(base,trace.views)],axis=0).tolist(),
        "candidate_baseline_raw_mae_by_channel":np.mean([np.abs(x-y).mean(axis=(0,1)) for x,y in zip(candidate,base)],axis=0).tolist(),
        "candidate_material_may_change":True,"physical_albedo_ground_truth":False}


def main():
    import argparse
    parser=argparse.ArgumentParser(description="CPU-only verification of immutable captured texture A/B inputs")
    parser.add_argument("capture",type=Path)
    parser.add_argument("--input-sha256",required=True)
    parser.add_argument("--trace-sha256",required=True)
    a=parser.parse_args()
    print(json.dumps(verify_trace(load_trace(a.capture,expected_input_sha256=a.input_sha256,
                                             expected_trace_sha256=a.trace_sha256)),indent=2))


if __name__ == "__main__":
    main()
