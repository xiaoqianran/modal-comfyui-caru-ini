"""Opt-in, pinned SUPRA-Tex Sprint3D UV-only adapter for native WanGP."""
import hashlib
import json
from pathlib import Path
import shlex
import time

ATLAS_SOURCE="9aa9b3589fd33dfb6ef34230321d4f33ddaa2ab7"
ATLAS_FILES={
    "sprint_uv.py":"06dc923afd866650eaca050b1ae80f0c6de8f99c03b0139c546da44ee87341e7",
    "SPRINT3D_LICENSE":"5ef1cf8b7fee159e77438342132177fd940534ec1baa539434bfda2586038151",
    "SPRINT3D_NOTICE":"bfe68b312d01715f44091c970cf9186045bdbab0686c35f2fafdbb7ee535d254",
}
ATLAS_ROOT_POSIX="/opt/sprint3d-atlas"
ATLAS_ROOT=Path(ATLAS_ROOT_POSIX)

def install_command():
    # Reuse the already built WanGP image; fetch only exact upstream UV source
    # plus its notices. No student, mesh simplification, or new CUDA extensions.
    code=(
        "from pathlib import Path\nimport urllib.request,hashlib\n"
        f"root=Path({ATLAS_ROOT_POSIX!r});root.mkdir(exist_ok=True)\n"
        f"for name,sha in {ATLAS_FILES!r}.items():\n"
        f" data=urllib.request.urlopen('https://raw.githubusercontent.com/Supra-3D/SUPRA-Tex/{ATLAS_SOURCE}/supratex/optimizations/'+name,timeout=60).read()\n"
        " assert hashlib.sha256(data).hexdigest()==sha,name\n"
        " (root/name).write_bytes(data)\n"
    )
    return "python -c "+shlex.quote("exec("+repr(code)+")")

def load_atlas():
    import importlib.util
    import sys
    for name,sha in ATLAS_FILES.items():
        if hashlib.sha256((ATLAS_ROOT/name).read_bytes()).hexdigest()!=sha:
            raise RuntimeError("Pinned Sprint3D file hash mismatch: "+name)
    name="wangp_pinned_sprint_uv"
    if name in sys.modules:
        return sys.modules[name]
    spec=importlib.util.spec_from_file_location(name,ATLAS_ROOT/"sprint_uv.py")
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module

def atlas_mesh(vertices,faces,size,*,device):
    import torch
    atlas=load_atlas()
    t0=time.perf_counter()
    if vertices.dtype != torch.float32:
        raise ValueError("Expected native float32 geometry")
    out=atlas.uv_phase(vertices,faces,torch.arange(len(vertices),dtype=torch.int64,device=faces.device),
                       texture_size=size,device=device,use_stream=True)
    stats=out["stats"]
    mapped=out["out_vmaps"]
    output_faces=out["out_faces"].long()
    uv=out["out_uvs"]
    if (out["out_vertices"].device.type!=device or output_faces.device.type!=device or uv.device.type!=device):
        raise RuntimeError("Atlas returned on unexpected device")
    if torch.cuda.is_available() and device=="cuda":
        torch.cuda.synchronize()
    print("SPRINT_UV_STATS "+json.dumps(stats),flush=True)
    if stats.get("overlap_texels")!=0:
        raise RuntimeError("Sprint3D atlas has residual overlap; refusing fallback")
    if (output_faces.shape!=faces.shape or uv.shape!=(len(mapped),2)
            or not torch.isfinite(uv).all().item() or float(uv.min())<0 or float(uv.max())>1):
        raise RuntimeError("Invalid Sprint3D UV mapping")
    if not torch.equal(mapped[output_faces],faces.to(device=device,dtype=torch.long)):
        raise RuntimeError("Atlas changed input topology/order")
    if not torch.equal(out["out_vertices"],vertices.to(device)[mapped]):
        raise RuntimeError("Atlas changed input positions")
    stats.update({"backend":"sprint3d_gpu_atlas" if device=="cuda" else "sprint3d_cpu_test",
                  "device":device,"texture_size":int(size),"faces":int(faces.shape[0]),
                  "topology_exact":True,"positions_exact":True,
                  "adapter_seconds":time.perf_counter()-t0})
    return mapped,output_faces,uv,stats

def cpu_gate():
    import torch
    vertices=torch.tensor([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.],
                           [0.,0.,1.],[1.,0.,1.],[1.,1.,1.],[0.,1.,1.]],dtype=torch.float32)
    faces=torch.tensor([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                        [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]],dtype=torch.int64)
    _,_,_,stats=atlas_mesh(vertices,faces,256,device="cpu")
    return {"source":ATLAS_SOURCE,"sha256":ATLAS_FILES["sprint_uv.py"],"fixture":stats,
            "gpu_tested":False}

def install_supratex_adapter(supra,receipt,texture_size=4096):
    # WanGP native postprocessor imports BackgroundUnwrap into its own module;
    # replace only that symbol. Keep native merge, geometry, material and bake.
    from shared.mesh3d.mesh import select_vertices
    import torch
    original=supra.BackgroundUnwrap
    class SprintAtlas:
        def __init__(self,mesh,**kwargs):
            self.mesh=mesh
        def result(self,*,check_abort=None,progress=False):
            if check_abort: check_abort()
            vm,faces,uv,stats=atlas_mesh(self.mesh.vertices,self.mesh.faces,texture_size,device="cuda")
            receipt.setdefault("uv_atlas",[]).append(stats)
            print("UV_ATLAS "+json.dumps(stats),flush=True)
            if check_abort: check_abort()
            device=self.mesh.device
            return select_vertices(self.mesh,vm.to(device),faces.to(device)).replace(
                uvs=uv.to(device),base_color=None,metallic_roughness=None,normal_map=None)
        def close(self):
            pass
    supra.BackgroundUnwrap=SprintAtlas
    return original
