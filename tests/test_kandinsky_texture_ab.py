"""CPU-only contract for immutable VAE/DiT replay; no model weights or Modal."""
from types import SimpleNamespace
import pytest
np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from kandinsky3d_lane import texture_ab as ab


def make_fixture():
    # Deliberately tiny semantic fixture for dynamic replay hook behavior.
    inputs=[torch.full((1,3,2,2),float(i),dtype=torch.float32) for i in range(6)]
    t={f"vae_posterior_{i}":torch.full((1,2,2,2),float(i)) for i in range(6)}
    t["initial_noise"]=torch.arange(16,dtype=torch.bfloat16).reshape(1,4,2,2)
    t["initial_dit_latents"]=t["initial_noise"].clone()
    t["initial_dit_latents"][:,2:]=t["vae_posterior_5"]
    t["scheduler_timesteps"]=torch.arange(20,dtype=torch.float32)
    t["scheduler_sigmas"]=torch.arange(21,dtype=torch.float32)
    d={"encode_input_fingerprints":[ab._sha(x) for x in inputs]}
    trace=SimpleNamespace(tensors=t,receipt=d)
    class Scheduler:
        timesteps=t["scheduler_timesteps"].clone()
        sigmas=t["scheduler_sigmas"].clone()
        def step(self,prediction,timestep,sample,**kw):return SimpleNamespace(prev_sample=sample)
    def bypass(*args,**kw):raise AssertionError("replay must not invoke fresh VAE/noise")
    pipe=SimpleNamespace(_encode=bypass,scheduler=Scheduler())
    module=SimpleNamespace(randn_tensor=bypass)
    return inputs,t,trace,pipe,module,bypass


def invoke(inputs,t,pipe,module):
    for i,x in enumerate(inputs[:5]):
        assert torch.equal(pipe._encode(x),t[f"vae_posterior_{i}"])
    sample = module.randn_tensor((1,4,2,2),device="cpu",dtype=torch.bfloat16,
                                 generator=torch.Generator().manual_seed(42))
    assert torch.equal(sample,t["initial_noise"])
    sample[:,2:]=pipe._encode(inputs[5])
    for x in t["scheduler_timesteps"]:
        pipe.scheduler.step(sample,x,sample)
    assert not torch.equal(sample,t["initial_noise"])


def test_two_independent_replays_and_restore():
    inputs,t,trace,pipe,module,bypass=make_fixture()
    for _ in range(2):
        with ab.replay_inputs(pipe,module,trace) as seen:
            invoke(inputs,t,pipe,module)
        assert seen == {"encode":6,"noise":1,"steps":20}
        assert pipe._encode is module.randn_tensor is bypass


def test_input_and_schedule_drift_fail_closed():
    inputs,t,trace,pipe,module,bypass=make_fixture()
    with pytest.raises(RuntimeError,match="fingerprint"):
        with ab.replay_inputs(pipe,module,trace):pipe._encode(inputs[0]+1)
    assert pipe._encode is module.randn_tensor is bypass
    pipe.scheduler.sigmas[0]+=1
    with pytest.raises(RuntimeError,match="scheduler_sigmas"):
        with ab.replay_inputs(pipe,module,trace):invoke(inputs,t,pipe,module)
    assert pipe._encode is module.randn_tensor is bypass


def test_incomplete_capture_fails_and_does_not_invoke_fresh_noise():
    inputs,t,trace,pipe,module,bypass=make_fixture()
    with pytest.raises(RuntimeError,match="incomplete"):
        with ab.replay_inputs(pipe,module,trace):pipe._encode(inputs[0])
    assert pipe._encode is module.randn_tensor is bypass


def test_source_mask_and_color_contract():
    rgba=torch.zeros((512,512,4),dtype=torch.uint8)
    rgba[10,10]=torch.tensor([230,160,50,255],dtype=torch.uint8)
    rgba[10,11]=torch.tensor([230,160,50,128],dtype=torch.uint8)
    p=[torch.zeros((512,512,3)) for _ in range(6)]
    n=[x.clone() for x in p]
    n[0][10,10]=torch.tensor([.5,.5,.5])
    out=ab.rebuild_encode_inputs(rgba,p,n)
    assert out[1][0,:,10,10].tolist()==(rgba[10,10,:3].float()/255*2-1).tolist()
    assert out[1][0,:,10,11].tolist()==[-1.,-1.,-1.]
    assert out[2][0,:,10,10].tolist()==[1.,1.,1.]
    assert out[2][0,:,10,11].tolist()==[0.,0.,0.]
    assert out[5][0,:,10,10].tolist()==[-1.,1.,-1.]
    assert out[5][0,:,10,11].tolist()==[-1.,-1.,-1.]
    with pytest.raises(RuntimeError,match="encoding"):
        ab.rebuild_encode_inputs(rgba,[x+1 for x in p],n)


def test_top_level_pair_only_changes_cfg():
    # Full pinned input dimensions but fake denoiser: validates the public helper,
    # hooks and output assembly, not neural quality/performance.
    positions=[np.zeros((512,512,3),np.float32) for _ in range(6)]
    normals=[np.full((512,512,3),.5,np.float32) for _ in range(6)]
    rgba=torch.full((512,512,4),255,dtype=torch.uint8)
    inputs=ab.rebuild_encode_inputs(rgba,[torch.from_numpy(x) for x in positions],
                                    [torch.from_numpy(x) for x in normals])
    t={f"vae_posterior_{i}":torch.zeros((1,16,64,64) if i in (1,2) else (1,16,192,128)) for i in range(6)}
    t["initial_noise"]=torch.ones((1,32,192,128),dtype=torch.bfloat16)
    t["initial_dit_latents"]=t["initial_noise"].clone()
    t["initial_dit_latents"][:,16:]=0
    raw_t=np.linspace(1000,1,20).astype(np.int64).astype(np.float32)
    mu=np.sqrt((192*128/4)/256)*.75+.25
    raw_s=raw_t/1000
    t["scheduler_timesteps"]=torch.from_numpy(raw_t)
    t["scheduler_sigmas"]=torch.from_numpy(np.append(mu/(mu+(1/raw_s-1)),0).astype(np.float32))
    d={"encode_input_fingerprints":[ab._sha(x) for x in inputs]}
    raw_views=[np.zeros((512,512,5),np.float32) for _ in range(6)]
    rendered=[{"depth":np.ones((512,512),np.float32),"cosine":np.ones((512,512),np.float32),
               "world_to_camera":np.array([[1,0,0,0],[0,1,0,1.5 if i==3 else -1.5],[0,0,1,0]],np.float32)}
              for i in range(6)]
    trace=ab.FixedTrace(rgba,positions,normals,raw_views,rendered,t,d,"fixture")
    calls=[]
    def bypass(*args,**kw):raise AssertionError("unexpected fresh VAE/noise")
    module=SimpleNamespace(randn_tensor=bypass)
    class Scheduler:
        timesteps=t["scheduler_timesteps"]
        sigmas=t["scheduler_sigmas"]
        config=SimpleNamespace(stochastic_sampling=False,time_shift_type="linear",num_train_timesteps=1000)
        def step(self,prediction,timestep,sample,**kw):return SimpleNamespace(prev_sample=sample)
    class Pipeline:
        config=SimpleNamespace(**ab.QUALITY)
        vae=SimpleNamespace(dtype=torch.bfloat16,config=SimpleNamespace(latent_channels=16,scaling_factor=1.,shift_factor=0.))
        transformer=SimpleNamespace(dtype=torch.bfloat16,config=SimpleNamespace(in_channels=64,out_channels=32,patch_size=2))
        scheduler=Scheduler()
        _execution_device=torch.device("cpu")
        _encode=staticmethod(bypass)
        def generate_texture_maps(self,image,position_maps,normal_maps,*,generator,num_inference_steps,guidance_scale,material_guidance_scale,output_type,return_dict):
            calls.append((num_inference_steps,guidance_scale,material_guidance_scale,output_type,return_dict))
            for x in inputs[:5]: self._encode(x)
            sample=module.randn_tensor((1,32,192,128),generator=generator,device="cpu",dtype=torch.bfloat16)
            sample[:,16:]=self._encode(inputs[5])
            for step in self.scheduler.timesteps:self.scheduler.step(sample,step,sample)
            return SimpleNamespace(albedo=torch.full((1,3,1536,1024),guidance_scale/4),
                                   material=torch.zeros((1,3,1536,1024)),latents=sample)
        def _split_contact_sheet(self,image):
            a=image.permute(1,2,0).numpy()
            return [a[row*512:(row+1)*512,col*512:(col+1)*512] for row in range(3) for col in range(2)]
    pair=ab.replay_guidance_pair(Pipeline(),module,trace)
    assert calls==[(20,2.5,1.5,"pt",True),(20,4.,1.5,"pt",True)]
    assert torch.equal(pair[2.5]["latents"],pair[4.]["latents"])
    metrics=ab.guidance_metrics(trace,pair)
    assert metrics["baseline"]["front_reference_rgb_mae"]==.375
    assert metrics["candidate"]["front_reference_rgb_mae"]==0
    assert metrics["candidate_baseline_raw_mae_by_channel"]==[.375,.375,.375,0.,0.]


def test_baseline_parity_blocks_before_candidate():
    raw=[np.zeros((512,512,5),np.float32) for _ in range(6)]
    trace=SimpleNamespace(views=raw,rendered=[{"depth":np.ones((512,512),np.float32)} for _ in range(6)])
    result={"views":[x.copy() for x in raw]}
    p=ab.baseline_parity(trace,result)
    assert p["pass"] and p["bitwise_equal"]
    # Large systematic drift on one view and one PBR channel must fail.
    result["views"][4][...,3]=.02
    p=ab.baseline_parity(trace,result)
    assert not p["pass"] and not p["bitwise_equal"] and not p["views"][4]["pass"]


def test_cli_plan_and_exact_approval_without_modal(capsys,monkeypatch):
    import sys,json
    from kandinsky3d_lane import texture_ab_cli as cli
    monkeypatch.setitem(sys.modules,"modal",None)
    assert cli.main(["plan"])==0
    p=json.loads(capsys.readouterr().out)
    assert p["timeout_s"]==240 and p["startup_timeout_s"]==150 and p["gpu_count"]==1
    assert p["diffusion_calls_max"]==2 and p["geometry_calls"]==0 and p["bake_calls"]==0
    assert p["retries"]==0 and p["memory_mib"]==[16384,65536]
    with pytest.raises(SystemExit):cli.main(["run"])
    with pytest.raises(SystemExit):cli.main(["run","--approve-once","--profile","wrong"])
