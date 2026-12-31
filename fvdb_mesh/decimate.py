"""QEM two-level mesh candidate plus geometry and physics fixture quality gates."""
from pathlib import Path
import hashlib
import json
import time

import numpy as np


def load_source_ply(path):
    """Read the exact fVDB binary PLY contract without trimesh's implicit vertex merge."""
    with path.open("rb") as f:
        header = []
        for _ in range(64):
            line = f.readline().decode("ascii").strip()
            if line == "end_header": break
            if not line: raise ValueError("truncated PLY")
            header.append(line)
        else: raise ValueError("unsupported header")
        specs = [x for x in header if not x.startswith("comment")]
        expect = ["ply","format binary_little_endian 1.0"]
        props = ["property float x", "property float y", "property float z",
                 "property uchar red", "property uchar green", "property uchar blue", "property uchar alpha"]
        if specs[:2] != expect or not specs[2].startswith("element vertex ") or specs[3:10] != props or not specs[10].startswith("element face ") or specs[11:] != ["property list uchar int vertex_indices"]:
            raise ValueError("unexpected source PLY schema")
        nv, nf = int(specs[2].split()[-1]), int(specs[10].split()[-1])
        if not (0 < nv < 2**31 and 0 < nf < 2**31): raise ValueError("invalid mesh counts")
        v = np.fromfile(f, dtype=[("v","<f4",(3,)),("rgba","u1",(4,))], count=nv)
        t = np.fromfile(f, dtype=[("count","u1"),("triangle","<i4",(3,))], count=nf)
        if len(v)!=nv or len(t)!=nf or np.any(t["count"]!=3) or f.read(1): raise ValueError("invalid triangle data")
        return np.ascontiguousarray(v["v"]), np.ascontiguousarray(t["triangle"]), np.ascontiguousarray(v["rgba"])


def box_grid(lo, hi, steps=24):
    """Shared indexed cube surface, subdivided for a simplification test."""
    verts, faces, index = [], [], {}
    def vertex(p):
        key=tuple(p)
        if key not in index:
            index[key]=len(verts)
            verts.append([lo[d]+(hi[d]-lo[d])*p[d]/steps for d in range(3)])
        return index[key]
    for axis in range(3):
        u,v=(axis+1)%3,(axis+2)%3
        for side in (0,steps):
            for i in range(steps):
                for j in range(steps):
                    ids=[]
                    for a,b in ((i,j),(i+1,j),(i+1,j+1),(i,j+1)):
                        p=[0,0,0]; p[axis]=side;p[u]=a;p[v]=b
                        ids.append(vertex(p))
                    s,t,r,w=ids
                    faces.extend(((s,t,r),(s,r,w)) if side else ((s,r,t),(s,w,r)))
    return np.asarray(verts,np.float32), np.asarray(faces,np.int32)


def fixture_mesh():
    boxes=[((-3,-.12,-3),(3,0,3))]
    for z,half in ((0,.45),(1.5,.25)):
        boxes += [((-3,0,z-.06),(-half,2.4,z+.06)),((half,0,z-.06),(3,2.4,z+.06)),
                  ((-half,2.05,z-.06),(half,2.4,z+.06))]
    vs,fs=[],[]
    offset=0
    for lo,hi in boxes:
        v,f=box_grid(lo,hi,16)
        vs.append(v);fs.append(f+offset);offset+=len(v)
    return np.concatenate(vs),np.concatenate(fs)


def fixture_paths():
    """Swept vertical capsule sampled at 2.5cm; exact physics engine validation is separate."""
    tests=(("wide_open",0,-1.5,.75,False),("solid_wall",.9,-1.5,.75,True),("narrow_blocked",0,.75,2.5,True))
    for name,x,a,b,blocked in tests:
        z=np.linspace(a,b,int(np.ceil(abs(b-a)/.025))+1)
        y=np.linspace(.36,1.4,43)
        yy,zz=np.meshgrid(y,z,indexing="ij")
        yield name, np.stack((np.full_like(yy,x),yy,zz),-1).reshape(-1,3).astype(np.float32), blocked


def surface_sample(v, f, count=50_000):
    """Seeded area-weighted triangle surface sample."""
    import torch
    gen=torch.Generator(device=v.device).manual_seed(42)
    weights=[]
    for batch in f.split(600_000):
        tri=v[batch.long()]
        weights.append(torch.linalg.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1))
    area=torch.cat(weights); del weights
    if not area.isfinite().all() or area.sum()<=0: raise ValueError("mesh area invalid")
    # multinomial has a 2^24 categories limit; inverse CDF avoids that limit.
    cdf=area.cumsum(0,dtype=torch.float64)
    r=torch.rand(count,device=v.device,generator=gen,dtype=torch.float64)*cdf[-1]
    idx=torch.searchsorted(cdf,r).clamp(max=len(f)-1)
    tri=v[f[idx].long()]
    uv=torch.rand((count,2),device=v.device,generator=gen)
    uv=torch.where(uv.sum(1,keepdim=True)>1,1-uv,uv)
    return tri[:,0]+uv[:,:1]*(tri[:,1]-tri[:,0])+uv[:,1:]*(tri[:,2]-tri[:,0])


def mesh_stats(v,f):
    import torch
    if not (len(v)>0 and len(f)>0 and v.isfinite().all() and f.min()>=0 and f.max()<len(v)):
        raise ValueError("invalid geometry")
    deg=0
    edges=[]
    for chunk in f.split(600_000):
        a,b,c=v[chunk.long()].unbind(1)
        deg += int((torch.linalg.cross(b-a,c-a,dim=1).norm(dim=1)<=1e-12).sum())
        for i,j in ((0,1),(1,2),(2,0)):
            lo=torch.minimum(chunk[:,i],chunk[:,j]).long()
            hi=torch.maximum(chunk[:,i],chunk[:,j]).long()
            edges.append((lo<<32)|hi)
    _,count=torch.unique(torch.cat(edges),return_counts=True)
    return {"vertices":len(v),"faces":len(f),"bounds":[v.amin(0).tolist(),v.amax(0).tolist()],
            "degenerate_faces":deg,"degenerate_double_area_threshold":1e-12,"boundary_edges":int((count==1).sum()),
            "nonmanifold_edges":int((count>2).sum()),"finite":True}


def distance_stats(d):
    import torch
    if not d.isfinite().all(): raise ValueError("nonfinite distance")
    q=torch.quantile(d.float(),torch.tensor([.5,.95,.99],device=d.device)).tolist()
    return {"p50":q[0],"p95":q[1],"p99":q[2],"max":float(d.max()),"mean":float(d.mean())}


def transfer_colors(v, source_v, source_f, source_rgba, bvh):
    """Nearest source triangle with planar, clamped barycentric interpolation (not PBR)."""
    import torch
    colors=[]
    for chunk in v.split(100_000):
        _, face, _=bvh.unsigned_distance(chunk)
        if not ((face>=0)&(face<len(source_f))).all(): raise ValueError("BVH face out of bounds")
        ix=source_f[face].long()
        a,b,c=source_v[ix].unbind(1)
        ab,ac,p=b-a,c-a,chunk-a
        dot=lambda x,y:(x*y).sum(-1)
        d00,d01,d11,d20,d21=dot(ab,ab),dot(ab,ac),dot(ac,ac),dot(p,ab),dot(p,ac)
        denom=d00*d11-d01*d01
        valid=denom.abs()>1e-30
        denom=torch.where(valid,denom,torch.ones_like(denom))
        u,vv=(d11*d20-d01*d21)/denom,(d00*d21-d01*d20)/denom
        w=torch.stack((1-u-vv,u,vv),dim=-1).clamp(0,1)
        w=torch.where(valid[:,None],w,torch.full_like(w,1/3))
        w=w/w.sum(-1,keepdim=True)
        rgb=(source_rgba[ix].float()*w[...,None]).sum(1)
        colors.append(rgb.round().clamp(0,255).to(torch.uint8))
    return torch.cat(colors)


def proxy_gate(mesh, quality, fixture_passed, voxel_size=0.0016426800284534693):
    """Conservative screen against source surface. Passing is NOT navigation certification."""
    reasons = []
    if not fixture_passed:
        reasons.append("metric_fixture_failed")
    if mesh["degenerate_faces"] or mesh["nonmanifold_edges"]:
        reasons.append("invalid_or_nonmanifold_triangles")
    if quality["source_samples_within_2_voxels"] < .98:
        reasons.append("insufficient_surface_coverage")
    if max(quality["source_to_candidate"]["p95"],quality["candidate_to_source"]["p95"]) > 2*voxel_size:
        reasons.append("excess_relative_surface_error")
    return {"screen_passed":not reasons,"rejection_reasons":reasons,
            "production_collision_ready":False,
            "remaining_requirements":["world_axes_and_meters_calibration","unknown_space_mask_and_floor_structure_review",
                                      "real_scene_native_physics_and_navigation_validation"]}


def benchmark(source: Path, out: Path):
    import threading
    import subprocess
    import torch
    import cumesh
    import trimesh
    from importlib import metadata
    if torch.cuda.get_device_capability()!=(12,0): raise RuntimeError("expected SM120")
    out.mkdir(exist_ok=False,parents=True)
    def timed(fn):
        torch.cuda.synchronize(); start=time.perf_counter(); r=fn();torch.cuda.synchronize();return r,round(time.perf_counter()-start,6)
    def event(data): print(json.dumps(data),flush=True)
    def gpu(q):
        return torch.as_tensor(np.ascontiguousarray(q),device="cuda")
    def bvh(v,f): return cumesh.cuBVH(v,f)
    def qem(v,f,target):
        cm=cumesh.CuMesh()
        cm.init(v.clone().contiguous(),f.clone().contiguous())
        cm.remove_degenerate_faces()
        cm.simplify(target,verbose=False)
        cm.remove_degenerate_faces()
        cm.remove_unreferenced_vertices()
        return tuple(t.clone().contiguous() for t in cm.read())
    def components(v,f):
        cm=cumesh.CuMesh();cm.init(v,f);cm.get_connected_components()
        return int(cm.read_connected_components()[0])
    report={"gpu":torch.cuda.get_device_name(),"sm":list(torch.cuda.get_device_capability()),
            "versions":{"cumesh":metadata.version("cumesh"),"torch":str(torch.__version__)},
            "source_frame":"WorldMirror OpenCV; no world-up or meters calibrated",
            "quality_scope":"sampled fidelity to source surface, not ground truth; never collision-ready on uncalibrated Building",
            "artifacts":{},"runs":[]}
    stop=threading.Event(); samples=[]
    def sample_vram():
        while not stop.is_set():
            try:
                r=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],timeout=3,text=True)
                samples.append(int(r.splitlines()[0].strip()))
            except Exception: pass
            stop.wait(.75)
    th=threading.Thread(target=sample_vram,daemon=True);th.start();whole=time.perf_counter()
    def artifact(name,v,f,c=None):
        (cpu_v,cpu_f,cpu_c),d2h=timed(lambda:(v.cpu().numpy(),f.cpu().numpy(),None if c is None else c.cpu().numpy()))
        t=time.perf_counter()
        p=out/name
        trimesh.Trimesh(vertices=cpu_v,faces=cpu_f,vertex_colors=cpu_c,process=False).export(p)
        write=time.perf_counter()-t
        with p.open("rb") as file: report["artifacts"][name]=hashlib.file_digest(file,"sha256").hexdigest()
        return {"d2h_s":d2h,"write_s":round(write,6),"bytes":p.stat().st_size}
    try:
        # Small ground-truth metric scene and GPU initialization. No floor guessing for Building.
        fv,ff=map(gpu,fixture_mesh())
        (v0,f0),t0=timed(lambda:qem(fv,ff,500))
        fb,_=timed(lambda:bvh(v0,f0))
        ob,_=timed(lambda:bvh(fv,ff))
        physics={}
        for name,pts,expected in fixture_paths():
            q=gpu(pts)
            d1=float(ob.unsigned_distance(q)[0].min());d2=float(fb.unsigned_distance(q)[0].min())
            physics[name]={"reference_min_distance_m":d1,"proxy_min_distance_m":d2,
                           "expected_blocked":expected,"passed":(d1<.32)==expected and (d2<.32)==expected}
        # Ground-level support: sampled points 1cm above walkable slab away from walls.
        fpts=gpu(np.array([[x,.01,z] for x in (-1.,0.,1.) for z in (-2.,-.5,.5,2.5)],np.float32))
        fd=fb.unsigned_distance(fpts)[0]
        fixture={"ground_contact_max_error_m":float((fd-.01).abs().max()),"qem_and_warmup_s":t0,
                 "faces":len(f0),"capsule_samples":physics,
                 "passed":all(x["passed"] for x in physics.values()) and bool((fd-.01).abs().max()<=.02)}
        fixture.update(artifact("fixture.glb",v0,f0))
        report["fixture"]=fixture;event({"fixture":fixture})
        del fv,ff,v0,f0,fb,ob,fd
        (v_cpu,f_cpu,c_cpu),report["load_ply_cpu_s"]=timed(lambda:load_source_ply(source))
        (v,f,c),report["h2d_s"]=timed(lambda:(gpu(v_cpu),gpu(f_cpu),gpu(c_cpu)))
        del v_cpu,f_cpu,c_cpu
        (report["source_stats"],report["source_stats_s"])=timed(lambda:mesh_stats(v,f))
        report["source_stats"]["components"],report["source_components_s"]=timed(lambda:components(v,f))
        ref,report["reference_bvh_s"]=timed(lambda:bvh(v,f))
        event({"loaded":report["source_stats"],"reference_bvh_s":report["reference_bvh_s"]})
        samples_src,t=timed(lambda:surface_sample(v,f));report["sample_source_s"]=t
        def trial(name,target):
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            (out_v,out_f),sec=timed(lambda:qem(v,f,target))
            run={"name":name,"target_faces":target,"qem_s":sec,"faces":len(out_f),"vertices":len(out_v),
                 "peak_torch_allocated_gib":round(torch.cuda.max_memory_allocated()/2**30,3),
                 "peak_torch_reserved_gib":round(torch.cuda.max_memory_reserved()/2**30,3)}
            event({"qem":run})
            run["stats"],run["stats_s"]=timed(lambda:mesh_stats(out_v,out_f))
            run["stats"]["components"],run["components_s"]=timed(lambda:components(out_v,out_f))
            tree,run["bvh_s"]=timed(lambda:bvh(out_v,out_f))
            def compare():
                target_samples=surface_sample(out_v,out_f)
                d1=tree.unsigned_distance(samples_src)[0]; d2=ref.unsigned_distance(target_samples)[0]
                return {"source_to_candidate":distance_stats(d1),"candidate_to_source":distance_stats(d2),
                        "source_samples_within_2_voxels":float((d1<=.00328536).float().mean())}
            run["quality"],run["quality_s"]=timed(compare)
            if name=="collision-candidate":
                run["collision_gate"]=proxy_gate(run["stats"],run["quality"],fixture["passed"])
            if name=="visual-lod":
                rgba,run["vertex_color_transfer_s"]=timed(lambda:transfer_colors(out_v,v,f,c,ref))
            else: rgba=None
            # Preserve source axes in PLY (GLB implicitly uses metres/Y-up); no assumed scale.
            run.update(artifact(name+".ply",out_v,out_f,rgba))
            report["runs"].append(run);event({"validated":run})
        trial("visual-lod",1_500_000)
        trial("collision-candidate",200_000)
        report["worker_wall_s"]=round(time.perf_counter()-whole,6)
    finally:
        stop.set();th.join(timeout=4)
    report["sampled_peak_device_mib"]=max(samples) if samples else None
    report["sample_count"]=len(samples)
    return report
