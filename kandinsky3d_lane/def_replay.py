"""Opt-in offline capture/replay of exact DEF inputs, never model generation.

Only pre-bake arrays from a real capture (or explicitly synthetic fixture) are
accepted. Final GLB textures cannot reconstruct the prediction buffers.
This module is not imported by the normal Modal runner.
"""
from hashlib import sha256
import json
import zipfile
from pathlib import Path
from shutil import copyfile
from time import perf_counter
from unittest.mock import patch

from .cpu_stage import bind_cached_projection, file_sha, mesh_sha, pack_graph, read_stage, unpack_graph, write_stage, MAX_STAGE_BYTES

UPSTREAM="9e93523d15308afc4dfe6a247b8640a82958b531"


def _read_capture(directory,name):
    # Captures are produced by np.savez, uncompressed and bounded. Reject
    # oversized/foreign archive layouts before allocating arrays in replay.
    path=Path(directory)/(name+".npz")
    with zipfile.ZipFile(path) as archive:
        entries=archive.infolist()
        if not 0<len(entries)<=128 or len({e.filename for e in entries})!=len(entries) or sum(e.file_size for e in entries)>MAX_STAGE_BYTES:
            raise ValueError("capture archive outside uncompressed size/entry budget")
        if any(e.compress_type!=zipfile.ZIP_STORED or "/" in e.filename or not e.filename.endswith(".npy") for e in entries):
            raise ValueError("capture archive must be uncompressed raw arrays")
    return read_stage(directory,name)


def _check_mesh(mesh,resolution):
    import numpy as np
    v,f,uv=map(np.asarray,(mesh.vertices,mesh.faces,mesh.visual.uv))
    if not 0<resolution<=2048 or v.ndim!=2 or v.shape[1]!=3 or not 0<len(v)<=450000 or f.ndim!=2 or f.shape[1]!=3 or not 0<len(f)<=150000:
        raise ValueError("capture mesh/resolution outside validated budget")
    if f.dtype.kind not in "iu" or f.min()<0 or f.max()>=len(v) or uv.shape!=(len(v),2) or not np.isfinite(v).all() or not np.isfinite(uv).all():
        raise ValueError("invalid capture geometry/UV")
    return v,f,uv


def _check_views(views,rendered):
    import numpy as np
    if len(views)!=6 or len(rendered)!=6:
        raise ValueError("six exact upstream conditioning views required")
    arrays={}
    for i,(view,info) in enumerate(zip(views,rendered)):
        view=np.asarray(view)
        if view.ndim!=3 or view.shape[-1]!=5 or not 0<view.shape[0]<=2048 or not 0<view.shape[1]<=2048:
            raise ValueError("expected bounded RGB/roughness/metallic view map")
        h,w=view.shape[:2]
        pairs={"view":(view,(h,w,5)),"position":(info["position"],(h,w,3)),
               "depth":(info["depth"],(h,w)),"cosine":(info["cosine"],(h,w)),
               "world_to_camera":(info["world_to_camera"],(3,4))}
        for key,(value,shape) in pairs.items():
            value=np.asarray(value)
            if value.shape!=shape or value.dtype.kind!="f" or not np.isfinite(value).all():
                raise ValueError(f"invalid {i}:{key} capture buffer")
            arrays[f"{i}_{key}"]=value
    return arrays


def capture_inputs(directory,projection,mesh,views,rendered,resolution,*,view_weights,conflict_threshold=.25,
                   owner_factors=None,kind,source_device):
    """Call at actual upstream run_def entry, not using final GLB or PNG."""
    import numpy as np
    directory=Path(directory)
    if kind not in ("synthetic_fixture","actual_model_prediction") or not source_device:
        raise ValueError("explicit capture provenance required")
    v,f,uv=_check_mesh(mesh,resolution)
    arrays=_check_views(views,rendered)
    parameters={"view_weights":list(map(float,view_weights)),
                "conflict_threshold":float(conflict_threshold),
                "owner_factors":None if owner_factors is None else list(map(float,owner_factors))}
    if len(parameters["view_weights"])!=6 or not np.isfinite(parameters["view_weights"]).all() or min(parameters["view_weights"])<0 or not np.isfinite(parameters["conflict_threshold"]):
        raise ValueError("invalid DEF weights/threshold")
    if parameters["owner_factors"] is not None and (len(parameters["owner_factors"])!=6 or not np.isfinite(parameters["owner_factors"]).all()):
        raise ValueError("invalid ownership factors")
    verts,normals,normalization=projection.blender_normalized_geometry(mesh)
    arrays.update(vertices=v,faces=f,uv=uv,vertex_normals=np.asarray(mesh.vertex_normals),
                  normalized_vertices=verts,normalized_normals=normals)
    directory.mkdir(parents=True,exist_ok=False)
    return write_stage(directory,"input",arrays,{"contract":"kandinsky-def-capture-v1","upstream":UPSTREAM,
        "kind":kind,"source_device":source_device,"resolution":resolution,"parameters":parameters,
        "prepared_sha256":mesh_sha(mesh,with_uv=True),"normalization":normalization})


def capture_outputs(directory,baked,observed):
    """Persist upstream raw uint8 5-channel result + observed mask before GLB."""
    import numpy as np
    directory=Path(directory)
    manifest=json.loads((directory/"input.json").read_text("utf-8"))
    n=manifest["resolution"]
    if (directory/"output.json").exists() or (directory/"output.npz").exists():
        raise FileExistsError("immutable capture output already exists")
    baked,observed=np.asarray(baked),np.asarray(observed)
    if baked.dtype!=np.uint8 or baked.shape!=(n,n,5) or observed.dtype!=np.bool_ or observed.shape!=(n,n):
        raise ValueError("capture needs original raw PBR and observed mask")
    return write_stage(directory,"output",{"baked":baked,"observed":observed},
                       {"input_sha256":manifest["sha256"],"observed_texels":int(observed.sum())})


def capture_stage_artifacts(directory,source):
    """Optional exact NPZs before CpuStage.close(); readback verifies hashes."""
    directory,source=Path(directory),Path(source)
    manifest=json.loads((directory/"input.json").read_text("utf-8"))
    receipts={name:json.loads((source/(name+".json")).read_text("utf-8")) for name in ("uv","def")}
    uv,df=receipts["uv"],receipts["def"]
    if uv["prepared_sha256"]!=manifest["prepared_sha256"] or df["prepared_sha256"]!=uv["prepared_sha256"] or df["uv_artifact_sha256"]!=uv["sha256"]:
        raise RuntimeError("capture stages are not from given prepared mesh")
    for name,r in receipts.items():
        path=source/(name+".npz")
        dest=directory/(name+".npz")
        if dest.exists() or (directory/(name+".json")).exists():
            raise FileExistsError("immutable stage capture already exists")
        if not 0<path.stat().st_size<=MAX_STAGE_BYTES or path.stat().st_size!=r["bytes"] or file_sha(path)!=r["sha256"]:
            raise ValueError("capture stage artifact corrupt")
        copyfile(path,dest)
        if file_sha(dest)!=r["sha256"]:
            raise RuntimeError("stage capture copy hash mismatch")
        copyfile(source/(name+".json"),directory/(name+".json"))


def _load_inputs(directory,projection):
    import numpy as np
    import trimesh
    arrays,receipt=_read_capture(directory,"input")
    if receipt["contract"]!="kandinsky-def-capture-v1" or receipt["upstream"]!=UPSTREAM:
        raise ValueError("wrong capture protocol/upstream")
    mesh=trimesh.Trimesh(vertices=arrays["vertices"],faces=arrays["faces"],vertex_normals=arrays["vertex_normals"],process=False)
    mesh.visual=trimesh.visual.texture.TextureVisuals(uv=arrays["uv"])
    _check_mesh(mesh,receipt["resolution"])
    if mesh_sha(mesh,with_uv=True)!=receipt["prepared_sha256"]:
        raise RuntimeError("capture mesh changed")
    v,n,_=projection.blender_normalized_geometry(mesh)
    if not np.array_equal(v,arrays["normalized_vertices"]) or not np.array_equal(n,arrays["normalized_normals"]):
        raise RuntimeError("capture normals/positions cannot be exactly reconstructed")
    views=[arrays[f"{i}_view"] for i in range(6)]
    rendered=[{key:arrays[f"{i}_{key}"] for key in ("position","depth","cosine","world_to_camera")} for i in range(6)]
    _check_views(views,rendered)
    return mesh,views,rendered,receipt


def _recompute_stage(projection,mesh,resolution):
    """Recompute candidate prep offline only when no exact stage was captured."""
    vertices,normals,_=projection.blender_normalized_geometry(mesh)
    surface,raster=projection.rasterize_uv_surface(mesh,vertices,normals,resolution)
    if not raster["covered_texels"]:raise RuntimeError("empty replay raster")
    context=projection.build_f2_context(mesh,surface)
    arrays=dict(surface,normalized_vertices=vertices,normalized_normals=normals)
    for key in ("faces","vertices","uv","domain","labels","stats"):
        arrays["context_"+key]=context[key]
    arrays.update(pack_graph(context["graph"]))
    return arrays,{"resolution":resolution,"prepared_sha256":mesh_sha(mesh,with_uv=True),
        "patch":context["patch"],"graph_stats":context["graph_stats"],"raster_stats":raster,
        "provenance":"recomputed_offline_from_exact_prepared_mesh"}


def _comparison(a,obs,b,other):
    import numpy as np
    if a.shape!=b.shape or obs.shape!=other.shape:
        raise ValueError("raw replay shape mismatch")
    delta=np.abs(a.astype(np.int16)-b.astype(np.int16))
    return {"max_abs_per_channel":delta.max(axis=(0,1)).tolist(),
        "different_values":int(np.count_nonzero(delta)),"observed_texels":int(obs.sum()),
        "observed_mask_differences":int(np.count_nonzero(obs!=other))}


def replay(directory,projection):
    """CPU baseline and the exact candidate binder, same captured input arrays.

    Comparisons to captured GPU outputs are descriptive (CPU math may differ).
    Timings separate capture loads, precomputation, baseline and candidate
    replay; no claim of GPU overlap speed from offline preloaded arrays.
    """
    import numpy as np
    import torch
    from .memory_probe import host_snapshot
    directory=Path(directory)
    timings={}
    snapshots={}
    t=perf_counter()
    mesh,views,rendered,receipt=_load_inputs(directory,projection)
    timings["input_read_s"]=perf_counter()-t
    n=receipt["resolution"]
    parameters=receipt["parameters"]
    device=torch.device("cpu")
    has_any_stage=any((directory/p).exists() for p in ("uv.npz","uv.json","def.npz","def.json"))
    t=perf_counter()
    if has_any_stage:
        # Fail rather than silently substituting missing/corrupt captured data.
        _,uv=_read_capture(directory,"uv")
        arrays,def_receipt=_read_capture(directory,"def")
        if uv["prepared_sha256"]!=receipt["prepared_sha256"] or def_receipt["prepared_sha256"]!=uv["prepared_sha256"] or def_receipt["uv_artifact_sha256"]!=uv["sha256"]:
            raise RuntimeError("DEF capture stage provenance mismatch")
        if uv["resolution"]!=n or def_receipt["resolution"]!=n:raise ValueError("capture stage resolution mismatch")
        provenance="exact_captured_def_artifact"
        timings["stage_read_s"]=perf_counter()-t
    else:
        arrays,def_receipt=_recompute_stage(projection,mesh,n)
        provenance="recomputed_offline_from_exact_prepared_mesh"
        timings["precompute_s"]=perf_counter()-t
    snapshots["before_baseline"]=host_snapshot()
    baseline_context={}
    original_context=projection.build_f2_context
    def observe_context(*args,**kw):
        value=original_context(*args,**kw)
        baseline_context["value"]=value
        return value
    t=perf_counter()
    with patch.object(projection,"build_f2_context",observe_context):
        base,obs,diag=projection.run_def(mesh,views,rendered,n,device,**parameters)
    timings["baseline_def_s"]=perf_counter()-t
    snapshots["after_baseline"]=host_snapshot()
    # The actual upstream baseline also produced raster/context data.
    # Compare every bound array and graph value against the captured stage.
    t=perf_counter()
    surface_exact={key:bool(np.array_equal(diag["surface"][key],arrays[key]))
                   for key in ("valid","face_id","barycentric","position","normal")}
    ctx=baseline_context["value"]
    context_exact={key:bool(np.array_equal(ctx[key],arrays["context_"+key]))
                   for key in ("faces","vertices","uv","domain","labels","stats")}
    context_exact.update(graph=unpack_graph(arrays)==ctx["graph"],patch=ctx["patch"]==def_receipt["patch"],
                         graph_stats=ctx["graph_stats"]==def_receipt["graph_stats"],
                         raster_stats=diag["uv_raster"]==def_receipt["raster_stats"])
    timings["stage_equivalence_s"]=perf_counter()-t
    del diag,ctx,baseline_context
    rep={}
    def load(prepared,v,normals,resolution):
        if resolution!=n or mesh_sha(prepared,with_uv=True)!=receipt["prepared_sha256"]:
            raise RuntimeError("replay prepared mesh differs")
        return arrays,def_receipt
    t=perf_counter()
    with bind_cached_projection(projection,load,rep):
        candidate,other,_=projection.run_def(mesh,views,rendered,n,device,**parameters)
    timings["candidate_precomputed_def_s"]=perf_counter()-t
    snapshots["after_candidate"]=host_snapshot()
    comparison=_comparison(base,obs,candidate,other)
    passed=(comparison["observed_texels"]>0 and not comparison["different_values"] and not comparison["observed_mask_differences"]
            and all(surface_exact.values()) and all(context_exact.values()))
    bytes_sha=lambda x:sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    result={"kind":receipt["kind"],"source_device":receipt["source_device"],"replay_device":"cpu",
        "prepared_sha256":receipt["prepared_sha256"],"input_sha256":receipt["sha256"],
        "stage_provenance":provenance,"surface_exact":surface_exact,"context_exact":context_exact,
        "raw_pbr_comparison":comparison,
        "baseline_raw_pbr_sha256":bytes_sha(base),"candidate_raw_pbr_sha256":bytes_sha(candidate),
        "observed_mask_sha256":bytes_sha(obs),"dijkstra_reuses":rep["dijkstra_reuses"],
        "timings_s":timings,"host_snapshots":snapshots,"pass":passed}
    if (directory/"output.json").exists() or (directory/"output.npz").exists():
        captured,out_receipt=_read_capture(directory,"output")
        if out_receipt["input_sha256"]!=receipt["sha256"] or captured["baked"].dtype!=np.uint8 or captured["observed"].dtype!=np.bool_:
            raise RuntimeError("captured output not bound to inputs")
        result["captured_output_vs_cpu_baseline"]=_comparison(captured["baked"],captured["observed"],base,obs)
        # CPU fixture replay is expected to reproduce capture exactly. GPU
        # capture vs CPU replay is diagnostic only, not a quality gate.
        if receipt["source_device"]=="cpu":
            delta=result["captured_output_vs_cpu_baseline"]
            result["pass"] &= not delta["different_values"] and not delta["observed_mask_differences"]
    return result
