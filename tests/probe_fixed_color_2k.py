"""2K offline same-buffer diagnosis, using already-captured synthetic fixture.

No neural model/Modal/CUDA. Only the diagnostic hooks/binder/PBR packing run;
real texture-only diffusion still requires explicit later GPU approval.
"""
import argparse,json,os,tempfile
from pathlib import Path
from time import perf_counter

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--capture",type=Path,required=True)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    import numpy as np
    import torch,trimesh
    from PIL import Image
    from probe_kandinsky_cpu_overlap import setup_source
    from kandinsky3d_lane import fixed_color as c,def_replay as replay
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix="fixed-color-fixture-") as tmp:
        _,projection=setup_source(a.upstream,Path(tmp))
        mesh,views,rendered,receipt=replay._load_inputs(a.capture,projection)
        assert receipt["kind"]=="synthetic_fixture" and receipt["resolution"]==2048
        arrays,dr=replay._read_capture(a.capture,"def")
        cache={}
        candidate_probe=c.BakeProbe()
        def loader(m,v,n,res):
            assert c.mesh_sha(m,with_uv=True)==receipt["prepared_sha256"] and res==2048
            return arrays,dr
        t=perf_counter()
        with c.bind_cached_projection(projection,loader,cache),candidate_probe.bind(projection):
            candidate,obs,_=projection.run_def(mesh,views,rendered,2048,torch.device("cpu"),**receipt["parameters"])
        ct=perf_counter()-t
        cp,co=candidate_probe.result(candidate,obs)
        bprobe=c.BakeProbe()
        t=perf_counter()
        with bprobe.bind(projection):
            baseline,base_obs,_=projection.run_def(mesh,views,rendered,2048,torch.device("cpu"),**receipt["parameters"])
        bt=perf_counter()-t
        bp,bo=bprobe.result(baseline,base_obs)
        original,_=replay._read_capture(a.capture,"output")
        rgb=Image.fromarray(candidate[...,:3],mode="RGB")
        mr=np.zeros((*candidate.shape[:2],3),np.uint8);mr[...,1]=candidate[...,3];mr[...,2]=candidate[...,4]
        material=trimesh.visual.texture.PBRMaterial(baseColorTexture=rgb,metallicRoughnessTexture=Image.fromarray(mr),metallicFactor=1,roughnessFactor=1)
        mesh.visual=trimesh.visual.texture.TextureVisuals(uv=np.asarray(mesh.visual.uv),material=material,image=rgb)
        packed=c.verify_glb_packing(mesh.export(file_type="glb"),candidate)
        report={"synthetic_fixture":True,"resolution":2048,"faces":len(mesh.faces),
            "capture_input_sha256":receipt["sha256"],"candidate_def_s":ct,"baseline_def_s":bt,
            "raw":replay._comparison(candidate,obs,baseline,base_obs),"prefill":replay._comparison(cp,co,bp,bo),
            "original":replay._comparison(original["baked"],original["observed"],candidate,obs),
            "projection_stats_exact":candidate_probe.projection==bprobe.projection,
            "GLB_packing":packed,"dijkstra_reuses":cache["dijkstra_reuses"]}
        report["pass"]=all(report[k]["different_values"]==0 and report[k]["observed_mask_differences"]==0 for k in ("raw","prefill","original")) and report["projection_stats_exact"]
    a.out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    if not report["pass"]:raise SystemExit(1)
if __name__=="__main__":main()
