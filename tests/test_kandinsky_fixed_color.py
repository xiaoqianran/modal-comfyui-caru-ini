"""Offline dynamic hook, raw PBR, bounded capture and runner guards."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from kandinsky3d_lane import fixed_color as c
from kandinsky3d_lane import fixed_color_cli as cli


def test_offline_plan_and_fixed_mode(capsys,monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules,"modal",None)
    assert cli.main(["plan"])==0
    p=json.loads(capsys.readouterr().out)
    assert p["gpu"]=="L40S" and p["diffusion_calls"]==1 and p["geometry_inference"]==0
    assert p["same_gpu_def_bakes"]==2 and p["quality"]==c.QUALITY and p["GPU"]["timeout_s"]==300
    with pytest.raises(ValueError):c.fixed_inputs(b"wrong",b"wrong")
    with pytest.raises(SystemExit):cli.main(["run"])


def test_hydrated_image_checked_before_spawn(tmp_path):
    fn=Mock()
    fake=SimpleNamespace(object_id="im-valid")
    wrapper=cli.RecordImage(fake,fn,tmp_path/"image.json",expected="im-passed")
    with pytest.raises(RuntimeError,match="differs"):wrapper.spawn(1)
    fn.spawn.assert_not_called()
    assert json.loads((tmp_path/"image.json").read_text())=={"expected":"im-passed","actual":"im-valid"}


def test_stream_readback_integrity(tmp_path):
    data=b"abc"*1024
    record={"bytes":len(data),"sha256":c._sha(data)}
    volume=SimpleNamespace(read_file=lambda p:iter([data[:512],data[512:]]))
    p=tmp_path/"good";cli.download(volume,"fixed/path",p,record)
    assert p.read_bytes()==data
    with pytest.raises(FileExistsError):cli.download(volume,"fixed/path",p,record)
    volume.read_file=lambda p:iter([data+b"bad"])
    with pytest.raises(RuntimeError):cli.download(volume,"fixed/path",tmp_path/"bad",record)
    assert not (tmp_path/"bad").exists()


def test_trace_captures_initial_noise_before_in_place_material_override(tmp_path):
    torch=pytest.importorskip("torch")
    np=pytest.importorskip("numpy")
    from PIL import Image
    st=pytest.importorskip("safetensors.torch")
    def randn_tensor(shape,*,generator,device,dtype):
        return torch.randn(shape,generator=generator,device=device,dtype=dtype)
    mod=SimpleNamespace(randn_tensor=randn_tensor)
    class Scheduler:
        timesteps=torch.arange(20)
        sigmas=torch.arange(21,dtype=torch.float32)
        def step(self,p,t,s,**kw):return SimpleNamespace(prev_sample=s)
    class Pipeline:
        scheduler=Scheduler()
        def _encode(self,image):return torch.rand((1,2,2,2),dtype=torch.bfloat16)
        def generate_texture_maps(self,image,position_maps,normal_maps,*,generator):
            small=torch.zeros((1,3,4,4))
            for _ in range(5):self._encode(small)
            initial=mod.randn_tensor((1,4,2,2),dtype=torch.bfloat16,device="cpu",generator=generator)
            self._encode(small)
            initial[:,2:]=0
            for step in range(20):self.scheduler.step(initial,step,initial,generator=generator)
            return initial
    pipe=Pipeline();trace=c.DiffusionTrace()
    maps=[np.ones((512,512,3),np.float32)*i for i in range(6)]
    torch.manual_seed(42)
    with trace.bind(pipe,mod):
        output=pipe.generate_texture_maps(Image.new("RGBA",(512,512)),maps,maps,generator=torch.Generator().manual_seed(42))
    receipt=trace.save(tmp_path,[{"position":x} for x in maps],{"sha256":"0"*64})
    values=st.load_file(tmp_path/"diffusion.safetensors")
    assert receipt["calls"]==1 and receipt["noise_calls"]==1 and receipt["scheduler_steps"]==20
    assert len(receipt["encode_input_fingerprints"])==6
    assert values["initial_noise"].dtype==torch.bfloat16 and not torch.equal(values["initial_noise"],values["initial_dit_latents"])
    assert torch.equal(values["initial_dit_latents"],output) and torch.equal(values["initial_dit_latents"][:,:2],values["initial_noise"][:,:2])
    assert torch.equal(values["initial_dit_latents"][:,2:],torch.zeros_like(values["initial_dit_latents"][:,2:]))
    assert all(f"vae_posterior_{i}" in values for i in range(6))


def test_bake_probe_observed_color_and_scalar_channels():
    np=pytest.importorskip("numpy")
    observed=np.ones((4,4),bool)
    rgb=np.ones((4,4,3),np.uint8)*17
    scalar=np.ones((4,4,3),np.uint8)*33
    projection=SimpleNamespace(conflict_ownership=lambda d,*a,**k:d,f2_fill=lambda x,*a,**k:(x,{}))
    b=c.BakeProbe()
    with b.bind(projection):
        projection.conflict_ownership({"rejection":[],"skipped_views":[],"calibrations":[]})
        projection.f2_fill(rgb,observed)
        projection.f2_fill(scalar,observed)
        projection.f2_fill(scalar,observed)
    raw=np.concatenate((rgb,scalar[...,:1],scalar[...,:1]),-1)
    pre,mask=b.result(raw,observed)
    assert np.array_equal(pre,raw) and np.array_equal(mask,observed)
    raw[0,0,0]=0
    with pytest.raises(RuntimeError,match="observed"):b.result(raw,observed)


def test_glb_packing_exact_raw_arrays():
    np=pytest.importorskip("numpy")
    mesh=pytest.importorskip("trimesh").creation.box()
    from PIL import Image
    import trimesh
    baked=np.arange(8*8*5,dtype=np.uint8).reshape(8,8,5)
    albedo=Image.fromarray(baked[...,:3],mode="RGB")
    mr=np.zeros((8,8,3),np.uint8);mr[...,1]=baked[...,3];mr[...,2]=baked[...,4]
    mat=trimesh.visual.texture.PBRMaterial(baseColorTexture=albedo,metallicRoughnessTexture=Image.fromarray(mr),
                                            metallicFactor=1,roughnessFactor=1)
    mesh.visual=trimesh.visual.texture.TextureVisuals(uv=np.zeros((len(mesh.vertices),2)),material=mat,image=albedo)
    glb=mesh.export(file_type="glb")
    report=c.verify_glb_packing(glb,baked)
    assert report["basecolor_png_exact"] and report["roughness_g_exact"] and report["metallic_b_exact"]
    changed=baked.copy();changed[0,0,4]^=1
    with pytest.raises(RuntimeError,match="altered"):c.verify_glb_packing(glb,changed)
