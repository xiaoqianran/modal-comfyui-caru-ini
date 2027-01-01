"""Bounded, CPU-only UV/DEF preparation for the exact upstream algorithm.

This worker runs inside the same allocated GPU container, in an independently
killable CPU process. Only geometry bookkeeping is overlapped; diffusion,
rendering and inverse projection are unchanged. Private NPZ files contain
non-executable arrays, not pickle, and are removed after the request.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic, perf_counter, sleep
from unittest.mock import patch

UV_DEADLINE=150
SURFACE_DEADLINE=180
MAX_STAGE_BYTES=1<<30

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""): h.update(block)
    return h.hexdigest()

def mesh_sha(mesh, *, with_uv=False):
    import numpy as np
    h=hashlib.sha256()
    arrays=[np.asarray(mesh.vertices,np.float64),np.asarray(mesh.faces,np.int64)]
    if with_uv:
        arrays.append(np.asarray(mesh.visual.uv,np.float64))
    for a in arrays:
        h.update(str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()

def write_stage(directory,name,arrays,report):
    """Atomic publication: a receipt exists only after its hashed NPZ is complete."""
    import numpy as np
    directory=Path(directory)
    tmp=directory/(name+".partial.npz")
    path=directory/(name+".npz")
    np.savez(tmp,**arrays)
    if not 0<tmp.stat().st_size<=MAX_STAGE_BYTES:
        raise ValueError("CPU artifact outside size budget")
    tmp.replace(path)
    receipt=dict(report,bytes=path.stat().st_size,sha256=file_sha(path),completed_monotonic=monotonic())
    draft=directory/(name+".partial.json")
    draft.write_text(json.dumps(receipt,default=lambda x:x.item()),encoding="utf-8")
    draft.replace(directory/(name+".json"))
    return receipt

def read_stage(directory,name):
    import numpy as np
    directory=Path(directory)
    receipt=json.loads((directory/(name+".json")).read_text("utf-8"))
    path=directory/(name+".npz")
    if not 0<path.stat().st_size<=MAX_STAGE_BYTES or path.stat().st_size!=receipt["bytes"] or file_sha(path)!=receipt["sha256"]:
        raise RuntimeError("CPU stage artifact integrity mismatch")
    # Only bounded files created by our private subprocess, never user pickle.
    with np.load(path,allow_pickle=False) as data:
        arrays={k:data[k] for k in data.files}
    return arrays,receipt

def pack_graph(graph):
    import numpy as np
    counts=np.fromiter((len(edges) for edges in graph),dtype=np.int64,count=len(graph))
    offsets=np.concatenate(([0],np.cumsum(counts)))
    neighbors=np.fromiter((v for edges in graph for v,_ in edges),dtype=np.int64,count=int(offsets[-1]))
    costs=np.fromiter((w for edges in graph for _,w in edges),dtype=np.float64,count=int(offsets[-1]))
    return {"graph_offsets":offsets,"graph_neighbors":neighbors,"graph_costs":costs}

def unpack_graph(arrays):
    import numpy as np
    offsets,neighbors,costs=(arrays[k] for k in ("graph_offsets","graph_neighbors","graph_costs"))
    if offsets.ndim!=1 or len(offsets)<2 or offsets[0]!=0 or offsets[-1]!=len(neighbors) or len(neighbors)!=len(costs) or np.any(np.diff(offsets)<0) or np.any(neighbors<0) or np.any(neighbors>=len(offsets)-1) or not np.isfinite(costs).all() or np.any(costs<0):
        raise ValueError("CPU graph artifact is invalid")
    return [list(zip(neighbors[a:b].tolist(),costs[a:b].tolist())) for a,b in zip(offsets[:-1],offsets[1:])]

def prepare(directory,resolution):
    """Worker entrypoint: upstream exact UV, UV raster and F2 context."""
    import numpy as np
    import trimesh
    import resource
    from kandinsky3d import uv_utils as uv
    from kandinsky3d import texture_projection as projection
    directory=Path(directory)
    if not 0<(directory/"input.npz").stat().st_size<=MAX_STAGE_BYTES: raise ValueError("CPU input outside size budget")
    with np.load(directory/"input.npz",allow_pickle=False) as data:
        source=trimesh.Trimesh(vertices=data["vertices"],faces=data["faces"],process=False)
    if not 0<len(source.faces)<=150000 or not 0<len(source.vertices)<=450000:
        raise ValueError("CPU input outside explicit mesh bounds")
    timings={}
    @contextmanager
    def timed(name):
        t=perf_counter()
        try: yield
        finally: timings[name]=round(perf_counter()-t,5)
    def measured(name,fn):
        def call(*a,**kw):
            with timed(name): return fn(*a,**kw)
        return call
    with timed("uv"), patch.object(uv,"_run_xatlas_isolated",measured("xatlas",uv._run_xatlas_isolated)), patch.object(uv,"validate_uv_atlas",measured("validation",uv.validate_uv_atlas)), patch.object(uv,"validate_preserved_surface",measured("surface_equivalence",uv.validate_preserved_surface)):
        prepared,uv_report=uv.prepare_mesh_uv(source,resolution,work_dir=directory,xatlas_timeout_seconds=120)
    prepared_sha=mesh_sha(prepared,with_uv=True)
    source_sha=mesh_sha(source)
    # Include exact normals/coordinates in the first artifact, so mismatched
    # parent geometry fails before paid texture diffusion, not after it.
    with timed("normalization"):
        verts,normals,normalization=projection.blender_normalized_geometry(prepared)
    uv_receipt=write_stage(directory,"uv",{"vertices":np.asarray(prepared.vertices),"faces":np.asarray(prepared.faces),
        "uv":np.asarray(prepared.visual.uv),"normalized_vertices":verts,"normalized_normals":normals},
        {"resolution":resolution,"source_sha256":source_sha,
        "prepared_sha256":prepared_sha,"upstream_validation":uv_report,"timings_s":timings.copy()})
    # The parent can now render/perform texture diffusion while CPU topology
    # context is computed, independently of the GPU torch model.
    with timed("raster"):
        surface,raster_stats=projection.rasterize_uv_surface(prepared,verts,normals,resolution)
    if not raster_stats["covered_texels"]:
        raise RuntimeError("zero raster coverage")
    with timed("f2_context"):
        context=projection.build_f2_context(prepared,surface)
    with timed("graph_pack"):
        arrays=dict(surface,normalized_vertices=verts,normalized_normals=normals)
        for key in ("faces","vertices","uv","domain","labels","stats"):
            arrays["context_"+key]=context[key]
        arrays.update(pack_graph(context["graph"]))
    write_stage(directory,"def",arrays,{"resolution":resolution,"prepared_sha256":prepared_sha,
        "uv_artifact_sha256":uv_receipt["sha256"],"normalization":normalization,"raster_stats":raster_stats,
        "patch":context["patch"],"graph_stats":context["graph_stats"],"timings_s":timings.copy(),
        "cpu_peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024})

class ExactDijkstra:
    """Cache one upstream shortest-path result: all 3 channel fills share seeds."""
    def __init__(self,fn):
        self.fn=fn
        self.graph=None
        self.seeds=None
        self.value=None
        self.hits=0
        self.compute_s=0.0
    def __call__(self,graph,seeds):
        import numpy as np
        if self.graph is graph and np.array_equal(self.seeds,seeds):
            self.hits+=1
        else:
            if self.graph is not None:
                raise RuntimeError("PBR fill changed graph or observations; do not reuse Dijkstra")
            started=perf_counter()
            self.value=self.fn(graph,seeds)
            self.compute_s=perf_counter()-started
            self.graph=graph
            self.seeds=seeds.copy()
        # Copy so neither downstream caller can affect a subsequent fill.
        return tuple(x.copy() for x in self.value)

@contextmanager
def bind_cached_projection(projection,load,report):
    """Exact shared DEF binder; caller must validate mesh/receipt provenance."""
    import numpy as np
    used={}
    def raster(mesh,vertices,normals,resolution):
        if used:
            raise RuntimeError("DEF raster must be consumed exactly once")
        arrays,receipt=load(mesh,vertices,normals,resolution)
        if not np.array_equal(arrays["normalized_vertices"],vertices) or not np.array_equal(arrays["normalized_normals"],normals):
            raise RuntimeError("CPU and parent normalized geometry differ")
        surface={k:arrays[k] for k in ("valid","face_id","barycentric","position","normal")}
        context={k:arrays["context_"+k] for k in ("faces","vertices","uv","domain","labels","stats")}
        context.update(graph=unpack_graph(arrays),good=surface["valid"],patch=receipt["patch"],graph_stats=receipt["graph_stats"])
        used.update(surface=surface,context=context,mesh=mesh)
        report["def_artifact"]=receipt
        return surface,receipt["raster_stats"]
    def context(mesh,surface):
        if mesh is not used.get("mesh") or surface is not used.get("surface"):
            raise RuntimeError("F2 context differs from precomputed surface")
        return used["context"]
    cache=ExactDijkstra(projection._dijkstra)
    with patch.object(projection,"rasterize_uv_surface",raster),patch.object(projection,"build_f2_context",context),patch.object(projection,"_dijkstra",cache):
        yield
    if not used or cache.hits!=2:
        raise RuntimeError("Expected one exact shared Dijkstra across RGB/roughness/metallic")
    report.update(dijkstra_reuses=cache.hits,dijkstra_compute_s=round(cache.compute_s,5))


class CpuStage:
    def __init__(self,mesh,resolution,report):
        import numpy as np
        if os.name!="posix" or not 0<resolution<=2048:
            raise ValueError("CPU overlap requires Linux and validated <=2K atlas")
        if not 0<len(mesh.faces)<=150000 or not 0<len(mesh.vertices)<=450000:
            raise ValueError("CPU overlap input exceeds geometry size budget")
        self.temp=tempfile.TemporaryDirectory(prefix="kandi-cpu-stage-")
        self.directory=Path(self.temp.name)
        self.report=report
        self.resolution=resolution
        self.input_sha=mesh_sha(mesh)
        self.prepared_sha=None
        self.uv_receipt=None
        self.process=None
        try:
            np.savez(self.directory/"input.npz",vertices=np.asarray(mesh.vertices,np.float64),faces=np.asarray(mesh.faces,np.int64))
            self.log=(self.directory/"worker.log").open("wb")
            self.started=monotonic()
            # Never expose the selected GPU to the CPU subprocess, even if a
            # parent environment forced an attention backend.
            self.process=subprocess.Popen(
                [sys.executable,"-m","kandinsky3d_lane.cpu_stage",str(self.directory),str(resolution)],
                env={**os.environ,"PYTHONPATH":str(Path(__file__).resolve().parent.parent)+os.pathsep+os.environ.get("PYTHONPATH",""),
                     "CUDA_VISIBLE_DEVICES":"","KANDINSKY3D_DIT_FLASH_BACKEND":"sdpa",
                     "KANDINSKY3D_VAE_FLASH_BACKEND":"sdpa"},
                stdout=self.log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        except BaseException:
            self.close()
            raise
    def _tail(self):
        path=self.directory/"worker.log"
        if not path.is_file(): return ""
        with path.open("rb") as f:
            f.seek(max(0,path.stat().st_size-8000))
            return f.read().decode(errors="replace")
    def check(self):
        status=self.process.poll()
        if status is not None and (status or not (self.directory/"def.json").is_file()):
            raise RuntimeError(f"CPU UV/DEF worker failed (exit {status}): {self._tail()}")
        if (self.directory/"worker.log").stat().st_size>8<<20:
            raise RuntimeError("CPU worker diagnostic log exceeded bound")
        elapsed=monotonic()-self.started
        # Actual UV worker itself enforces 120s xatlas. This bounds imports,
        # validation, graph/raster and serialization in addition to xatlas.
        if elapsed>UV_DEADLINE and not (self.directory/"uv.json").is_file():
            raise TimeoutError("CPU UV stage deadline exceeded")
        if elapsed>UV_DEADLINE+SURFACE_DEADLINE and not (self.directory/"def.json").is_file():
            raise TimeoutError("CPU DEF prepare deadline exceeded")
    def _wait(self,name):
        started=perf_counter()
        while not (self.directory/(name+".json")).is_file():
            self.check()
            sleep(.05)
        self.check()
        arrays,receipt=read_stage(self.directory,name)
        completed=receipt["completed_monotonic"]
        deadline=(self.started+UV_DEADLINE if name=="uv" else self.uv_receipt["completed_monotonic"]+SURFACE_DEADLINE)
        if not self.started<=completed<=deadline:
            raise TimeoutError(f"CPU {name} artifact published after its bounded deadline")
        self.report[name+"_wait_s"]=round(perf_counter()-started,5)
        return arrays,receipt
    def uv(self,mesh,resolution,*,work_dir=None,xatlas_timeout_seconds=120):
        import numpy as np
        import trimesh
        from kandinsky3d import texture_projection as projection
        if self.prepared_sha is not None or mesh_sha(mesh)!=self.input_sha or resolution!=self.resolution or xatlas_timeout_seconds!=120:
            raise RuntimeError("CPU UV stage request does not match its source/quality contract")
        arrays,receipt=self._wait("uv")
        if receipt["resolution"]!=resolution or receipt["source_sha256"]!=self.input_sha:
            raise RuntimeError("CPU UV receipt input mismatch")
        prepared=mesh.copy()
        prepared.vertices=arrays["vertices"]
        prepared.faces=arrays["faces"]
        prepared.visual=trimesh.visual.texture.TextureVisuals(uv=arrays["uv"])
        if mesh_sha(prepared,with_uv=True)!=receipt["prepared_sha256"] or not receipt["upstream_validation"]["surface_preservation"]["triangle_geometry_equivalent"] or not receipt["upstream_validation"]["validation"]["valid"]:
            raise RuntimeError("CPU UV receipt did not prove geometry preservation")
        verts,normals,_=projection.blender_normalized_geometry(prepared)
        if not np.array_equal(verts,arrays["normalized_vertices"]) or not np.array_equal(normals,arrays["normalized_normals"]):
            raise RuntimeError("CPU and parent normalized geometry differ before diffusion")
        self.report["uv_normalization_exact"]=True
        self.prepared_sha=receipt["prepared_sha256"]
        self.uv_receipt=receipt
        self.report["uv_artifact"]=receipt
        return prepared,receipt["upstream_validation"]
    @contextmanager
    def bind_projection(self,projection):
        """Run upstream D/E/F unchanged using exact precomputed CPU arguments."""
        def load(mesh,vertices,normals,resolution):
            if self.prepared_sha is None or resolution!=self.resolution or mesh_sha(mesh,with_uv=True)!=self.prepared_sha:
                raise RuntimeError("DEF mesh/resolution differs from prepared UV")
            arrays,receipt=self._wait("def")
            if receipt["resolution"]!=resolution or receipt["prepared_sha256"]!=self.prepared_sha or receipt["uv_artifact_sha256"]!=self.uv_receipt["sha256"]:
                raise RuntimeError("DEF artifact not bound to UV receipt")
            return arrays,receipt
        with bind_cached_projection(projection,load,self.report):
            yield
        # A published result is not accepted until child exit is successful.
        self.process.wait(timeout=5)
        self.check()
    def close(self):
        try:
            if self.process is not None:
                from .render_control import _terminate_group
                _terminate_group(self.process)
        finally:
            if hasattr(self,"log"): self.log.close()
            self.temp.cleanup()
    def __enter__(self): return self
    def __exit__(self,*_): self.close()

def verify_candidate_cpu(bridge,blender_path):
    """Actual final-image CPU preflight: upstream xatlas, 6 AOVs, PBR equality."""
    import numpy as np
    import trimesh
    import torch
    from kandinsky3d import texture_projection as projection
    from .render_control import validate_conditioning
    source=trimesh.creation.icosphere(subdivisions=2,radius=.4)
    source.vertices*=np.array([1.2,.9,1.])
    report={}
    with CpuStage(source,64,report) as stage, tempfile.TemporaryDirectory(prefix="kandi-gate-render-") as tmp:
        prepared,_=stage.uv(source,64)
        rendered,normals,positions=bridge.render_six_view(prepared,tmp,blender_path=blender_path,
                                                        resolution=64,timeout_seconds=30)
        validate_conditioning((rendered,normals,positions),64,fixture=True)
        views=[np.concatenate((np.clip(p+.5,0,1),np.full((*p.shape[:2],2),.4,np.float32)),axis=-1) for p in positions]
        base,observed,_=projection.run_def(prepared,views,rendered,64,torch.device("cpu"),[1.]*6)
        with stage.bind_projection(projection):
            candidate,obs,_=projection.run_def(prepared,views,rendered,64,torch.device("cpu"),[1.]*6)
        delta=np.abs(base.astype(np.int16)-candidate.astype(np.int16))
        if not observed.any() or not np.array_equal(observed,obs) or delta.max()!=0:
            raise RuntimeError("CPU overlap PBR fixture differs from upstream baseline")
        return {"pbr_max_abs_per_channel":delta.max(axis=(0,1)).tolist(),
                "observed_texels":int(observed.sum()),"dijkstra_reuses":report["dijkstra_reuses"],
                "cpu_peak_rss_mib":report["def_artifact"]["cpu_peak_rss_mib"]}

if __name__=="__main__":
    if len(sys.argv)!=3 or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise SystemExit("CPU-only stage requires directory, resolution and disabled CUDA")
    resolution=int(sys.argv[2])
    if not 0<resolution<=2048: raise SystemExit("resolution outside 2K contract")
    import signal
    def timeout(*_): raise TimeoutError("CPU UV/DEF worker reached hard deadline")
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(UV_DEADLINE+SURFACE_DEADLINE)
    try: prepare(Path(sys.argv[1]),resolution)
    finally: signal.alarm(0)
