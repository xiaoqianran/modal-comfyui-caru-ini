from types import SimpleNamespace
from hashlib import sha256

import pytest

np=pytest.importorskip("numpy")

from mesh_graph_bridge.bridge import Asset,MeshJob,Handle,GEOMETRY,OVOXEL,BAKED,GLTF,NATIVE
from mesh_graph_bridge.native import canonical_geometry,discard_material,trellis_native,trellis_geometry,blip_native,hi3d_stage,ultrashape_stage,supra_stage


class Mesh:
    def __init__(self,v,f): self.vertices=v;self.faces=f
    def fill_holes(self):self.filled=True


def geo():
    return Mesh(np.array([[1.,2,3],[2,3,3],[4,2,5]],dtype=np.float32),np.array([[0,1,2]],dtype=np.int32))


def vox():
    m=geo();m.attrs=np.ones((3,6));m.coords=np.zeros((3,3),np.int32);m.voxel_size=1/1536;m.origin=[-.5]*3
    m.layout={"base_color":slice(0,3),"metallic":slice(3,4),"roughness":slice(4,5),"alpha":slice(5,6)}
    return m


def baked(m):
    out=Mesh(m.vertices,m.faces)
    out.uvs=np.zeros((3,2));out.base_color=np.zeros((4096,4096,3),np.uint8);out.metallic_roughness=out.base_color
    return out


def checker(asset):
    assert np.isfinite(asset.native.vertices).all()
    assert asset.native.faces.min()>=0 and asset.native.faces.max()<len(asset.native.vertices)


def job():return MeshJob(b"reference",lambda b:{"raw":b},check=checker)


def test_rotation_without_mutating_native_or_faces():
    native=vox();old=native.vertices.copy();faces=native.faces
    converted=canonical_geometry(native.vertices,faces,Mesh,source_frame=NATIVE)
    assert converted.faces is faces
    np.testing.assert_array_equal(converted.vertices,[[1,3,-2],[2,3,-3],[4,5,-2]])
    np.testing.assert_array_equal(native.vertices,old)
    assert canonical_geometry(old,faces,Mesh,source_frame=GLTF).vertices is old
    with pytest.raises(ValueError,match="Unknown"):canonical_geometry(old,faces,Mesh,source_frame="invented")


def test_resident_job_explicit_material_discard_and_refine_texture():
    original=vox();seen=[]
    def refine(model,m,img,seed):
        assert img=={"raw":b"reference"} and model=="resident";seen.append(m)
        img["raw"]=b"bad" # reference must not mutate future stages
        return Mesh(m.vertices+1,m.faces)
    def texture(m,kind,**kwargs):
        assert kind=="supratex" and kwargs["texture_size"]==4096 and kwargs["reference_image"]=={"raw":b"reference"}
        seen.append(m);return baked(m)
    with job() as j:
        assert j.reference_sha256==sha256(b"reference").hexdigest()
        h=j.mesh_input(Asset(original,OVOXEL,NATIVE,"native"))
        with pytest.raises(ValueError,match="Wrong material"):j.refine(h,lambda *_:None)
        geometry=j.geometry_only(h,lambda a,image:discard_material(a,image,Mesh))
        refined=j.refine(geometry,lambda a,img:hi3d_stage(a,img,model="resident",refine=refine,license_reviewed=True))
        assert seen[0].faces is original.faces
        material=j.material(refined,lambda a,img:supra_stage(a,img,texturer=SimpleNamespace(texture=texture),to_wangp=lambda g:g,license_reviewed=True))
        assert material.kind==BAKED
        out=j.mesh_output(material,lambda a:a.native)
        assert out.faces is original.faces and out.base_color.shape[:2]==(4096,4096)
        assert out.vertices is seen[1].vertices
        with pytest.raises(ValueError,match="consumed"):j.mesh_output(material,lambda a:a.native)
    with pytest.raises(RuntimeError,match="closed"):j.generate(lambda x:None)


def test_job_isolation_no_stale_cross_job_or_failed_mutation():
    with job() as a,job() as b:
        h=a.mesh_input(Asset(geo(),GEOMETRY,GLTF,"input"))
        with pytest.raises(ValueError,match="Foreign"):b.mesh_output(h,lambda x:x)
        with pytest.raises(ValueError):a.mesh_output(Handle(h.session,h.serial,OVOXEL,NATIVE),lambda x:x)
        def fail(payload,img):
            payload.native.vertices[:]=float("nan")
            raise ValueError("native error")
        with pytest.raises(ValueError,match="native error"):a.refine(h,fail)
        with pytest.raises(RuntimeError,match="closed"):a.mesh_output(h,lambda x:x)
        assert b.mesh_input(Asset(geo(),GEOMETRY,GLTF,"input")).kind==GEOMETRY


def test_type_gate():
    with pytest.raises(ValueError,match="Unexpected native PBR layout"):
        m=vox();m.layout={};Asset(m,OVOXEL,NATIVE,"bad")
    with pytest.raises(ValueError,match="Missing baked"):Asset(geo(),BAKED,GLTF,"bad")
    with pytest.raises(ValueError,match="cannot silently"):Asset(vox(),GEOMETRY,GLTF,"bad")
    with pytest.raises(ValueError,match="Unsupported"):Asset(geo(),GEOMETRY,NATIVE,"bad")
    with pytest.raises(ValueError,match="Expected indexed"):Asset(Mesh(geo().vertices,np.empty((0,3))),GEOMETRY,GLTF,"bad")


def fake_trellis():
    calls=[];m=vox()
    p=SimpleNamespace(enable_faster=False,low_vram=False,enable_voxel_visualization=False)
    p.configure_profile=lambda profile,pipeline_type:calls.append(("profile",profile,pipeline_type))
    for stage in ("sparse_structure","shape_slat","tex_slat"):setattr(p,stage+"_sampler_params",{"steps":12})
    p.shape_slat_sampler=SimpleNamespace(set_coords_scores=lambda x:calls.append(("reset",x)))
    p.preprocess_image=lambda im:(calls.append(("preprocess",im)) or "preprocessed")
    p.get_cond=lambda ims,res:(calls.append(("cond",res)) or res)
    p.sample_sparse_structure=lambda cond,res,n,params,collect_scores:(calls.append(("ss",cond,res,n,params,collect_scores)) or ("coords",None))
    p.models={"shape_slat_flow_model_512":"shape512","shape_slat_flow_model_1024":"shape1024"}
    p.sample_shape_slat_cascade=lambda *args:(calls.append(("shape",args)) or ("shape-latent",1536))
    p.decode_shape_slat=lambda shape,res:(calls.append(("decode",shape,res)) or ([m],None))
    p.run=lambda image,**kwargs:(calls.append(("run",image,kwargs)) or ([m],(None,None,1536)))
    return p,m,calls


def test_trellis_native_uses_original_and_geometry_skips_texture():
    pipe,m,calls=fake_trellis()
    pbr=trellis_native(pipe,"image",dino_rights_verified=True)
    assert pbr.native is m and pbr.kind==OVOXEL
    assert calls[-1][2]==dict(seed=42,pipeline_type="1536_cascade",max_num_tokens=98304,return_latent=True)
    calls.clear()
    geometry=trellis_geometry(pipe,"image",Mesh,lambda seed:calls.append(("seed",seed)),lambda:calls.append(("empty_cache",)),dino_rights_verified=True)
    assert geometry.kind==GEOMETRY
    assert calls==[
        ("profile","native","1536_cascade"),("preprocess","image"),("seed",42),("cond",512),("cond",1024),
        ("reset",None),("ss",512,32,1,{},False),
        ("shape",(512,1024,"shape512","shape1024",512,1536,"coords",{},98304)),
        ("empty_cache",),("decode","shape-latent",1536)]
    assert m.filled and geometry.native.faces is m.faces
    assert not hasattr(geometry.native,"attrs")
    pipe.sample_shape_slat_cascade=lambda *args:("shape",1024)
    with pytest.raises(RuntimeError,match="fallback"):trellis_geometry(pipe,"image",Mesh,lambda _:None,lambda:None,dino_rights_verified=True)


def test_blip_native_geometry_pbr_and_fail_close():
    pipe=SimpleNamespace(dec=SimpleNamespace(shape="shape",tex="texture"))
    calls=[];m=vox();lat=SimpleNamespace(info={},resolution=1024)
    def generate(*args):calls.append(args);return lat
    def decode(shape,tex,latent):calls.append((shape,tex,latent));return m if tex else geo()
    pbr=blip_native(pipe,generate,decode,Mesh,views=["verified.png"],private_research=True,dino_rights_verified=True)
    assert pbr.native is m and calls[-1]==("shape","texture",lat)
    geometry=blip_native(pipe,generate,decode,Mesh,views=["verified.png"],material="geometry",private_research=True,dino_rights_verified=True)
    assert geometry.kind==GEOMETRY and calls[-1]==("shape",None,lat)
    lat.resolution=512
    with pytest.raises(RuntimeError,match="fallback"):blip_native(pipe,generate,decode,Mesh,views=["verified.png"],private_research=True,dino_rights_verified=True)


def test_ultrashape_explicit_cpu_handoff_and_frame():
    a=Asset(geo(),GEOMETRY,GLTF,"input");calls=[]
    def convert(x):calls.append(x);return x
    def refine(img,mesh,files,seed,gpu):calls.append((img,mesh,files,seed,gpu));return mesh,1,{"axis_permutation":[0,1,2],"units":"input"}
    g=ultrashape_stage(a,"image",files="cached",refine=refine,gpu="L40S",to_trimesh=convert,license_reviewed=True,verified_compute_region="us")
    assert g.native is a.native and calls[1]==("image",a.native,"cached",42,"L40S")



def test_opt_in_graph_node_entrypoint_no_serialized_mesh_and_repeated_request():
    import json,math
    from mesh_graph_bridge.nodes import WorkerPort,build_nodes
    reference_token="a"*32;mesh_token="b"*32;seen=[]
    source=geo()
    def lookup(k):
        assert k==reference_token
        return b"exact"
    def loader(k):
        assert k==mesh_token;return Asset(source,GEOMETRY,GLTF,"loaded")
    def refiner(a,img):
        assert a.native is source
        assert img==b"exact";seen.append("refine")
        out=Mesh(a.native.vertices+1,a.native.faces)
        return Asset(out,GEOMETRY,GLTF,"hi3d")
    def tex(a,img):
        seen.append("material");return Asset(baked(a.native),BAKED,GLTF,"supra")
    def output(a):
        assert a.kind==BAKED;seen.append("export");return "approved-output.glb"
    port=WorkerPort(reference_bytes=lookup,decode_reference=lambda x:x,validate=checker,load_geometry=loader,
        generate={},refine={"hi3d":refiner},strip_material=lambda *x:None,texture=tex,export_verified=output)
    classes=build_nodes(port)
    assert "CaruBridgeGenerate" not in classes
    assert math.isnan(classes["CaruBridgeMeshInput"].IS_CHANGED())
    for i in range(2):
        h,=classes["CaruBridgeMeshInput"]().execute(reference_token,mesh_token)
        # Simulate the graph/native socket JSON boundary, no vertices in serialization.
        wire=json.loads(json.dumps(h))
        assert set(wire)=={"session","serial","kind","frame","units"} and len(json.dumps(wire))<200
        h,=classes["CaruBridgeRefine"]().execute(wire,"hi3d")
        h,=classes["CaruBridgeMaterial"]().execute(h)
        assert classes["CaruBridgeMeshOutput"]().execute(h)==("approved-output.glb",)
    assert seen==["refine","material","export"]*2
    with pytest.raises(ValueError,match="token"):classes["CaruBridgeMeshInput"]().execute("../private",mesh_token)


def test_review_flags_fail_closed_before_model_calls():
    pipe,_,calls=fake_trellis()
    with pytest.raises(PermissionError):trellis_native(pipe,"image")
    with pytest.raises(PermissionError):trellis_geometry(pipe,"image",Mesh,lambda _:None,lambda:None)
    assert calls==[]
    with pytest.raises(PermissionError):blip_native(None,None,None,Mesh,views=["x"],private_research=True)
    a=Asset(geo(),GEOMETRY,GLTF,"input")
    with pytest.raises(PermissionError):hi3d_stage(a,"image",model=None,refine=None)
    with pytest.raises(PermissionError):ultrashape_stage(a,"image",files=None,refine=None,gpu="L40S",to_trimesh=None,license_reviewed=True,verified_compute_region="eu")
    with pytest.raises(PermissionError):supra_stage(a,"image",texturer=None,to_wangp=None)
