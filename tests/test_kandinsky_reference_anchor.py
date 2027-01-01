import numpy as np
import pytest

from kandinsky3d_lane.reference_anchor import anchor, _linear, _srgb


def fixture():
    n=32
    y,x=np.mgrid[:n,:n].astype(np.float32)
    p=np.stack(((x+.5)/n-.5,.5-(y+.5)/n,np.full((n,n),.15,np.float32)),-1)
    rgba=np.zeros((n,n,4),np.uint8)
    rgba[2:-2,2:-2]=[220,165,60,255]
    depth=(rgba[...,3]>0).astype(np.float32)
    cosine=depth.copy()
    normal=np.zeros((n,n,3),np.float32);normal[...,2]=1
    pos=p.copy();pos[depth==0]=0
    matrix=np.eye(3,4,dtype=np.float32);matrix[2,3]=-1.5
    surface={"position":p.copy(),"normal":normal,"valid":np.ones((n,n),np.bool_)}
    baked=np.empty((n,n,5),np.uint8);baked[:]=[8,30,100,50,180]
    observed=np.ones((n,n),np.bool_)
    info={"position":pos,"depth":depth,"cosine":cosine,"world_to_camera":matrix}
    return baked,observed,surface,rgba,info


def test_linear_roundtrip():
    x=np.linspace(0,1,256)
    assert np.max(np.abs(_srgb(_linear(x))-x))<1e-10


def test_masked_strength_preserves_mr_and_unseen():
    b,o,s,r,i=fixture()
    o[14,14]=False
    s["position"][15,15,2]=-.15  # occluded by actual visible plane
    s["normal"][16,16,2]=-1  # back-facing even if projected position matches
    s["valid"][17,17]=False
    out,w,m=anchor(b,o,s,r,i)
    assert np.array_equal(out[...,3:],b[...,3:])
    assert np.array_equal(out[w==0],b[w==0])
    for y,x in [(14,14),(15,15),(16,16),(17,17),(2,2)]:
        assert w[y,x]==0
    assert w[12,12]>.8 and out[12,12,0]>190
    assert m["before"]["mae_srgb"] > m["after"]["mae_srgb"]
    assert m["unobserved_texels_changed"]==0 and m["roughness_metallic_values_changed"]==0


def test_texture_separate_uv_locations_same_surface_position():
    b,o,s,r,i=fixture()
    s["position"][18,18]=s["position"][12,12]
    s["normal"][18,18]=s["normal"][12,12]
    out,w,_=anchor(b,o,s,r,i)
    assert w[18,18]==w[12,12]
    assert np.array_equal(out[18,18],out[12,12])


def test_silhouette_and_bad_layout_fail_closed():
    b,o,s,r,i=fixture()
    r[...,3]=0
    with pytest.raises(ValueError,match="silhouette"):
        anchor(b,o,s,r,i)
    with pytest.raises(ValueError,match="layout"):
        anchor(b,o.astype(np.uint8),s,r,i)
    with pytest.raises(ValueError,match="strength"):
        anchor(b,o,s,r,i,strength=1.01)


def test_strength_zero_identity():
    b,o,s,r,i=fixture()
    out,w,m=anchor(b,o,s,r,i,strength=0)
    assert np.array_equal(out,b) and not w.any()
    assert m["changed_rgb_texels"]==0


def test_mismatched_view_shape_and_pose_rejected():
    b,o,s,r,i=fixture()
    i["depth"]=i["depth"][:-1]
    with pytest.raises(ValueError,match="projection view"):
        anchor(b,o,s,r,i)
    b,o,s,r,i=fixture()
    i["world_to_camera"][0,0]=2
    with pytest.raises(ValueError,match="camera pose"):
        anchor(b,o,s,r,i)
    b,o,s,r,i=fixture()
    i["world_to_camera"][:,3]=0
    with pytest.raises(ValueError,match="camera pose"):
        anchor(b,o,s,r,i)


def test_residual_requires_raw_view_and_preserves_unknown():
    b,o,s,r,i=fixture()
    with pytest.raises(ValueError,match="raw view"):
        anchor(b,o,s,r,i,strategy="residual")
    i["raw_rgb"]=np.broadcast_to(b[0,0,:3].astype(np.float32)/255,(32,32,3)).copy()
    o[10,10]=False
    out,w,m=anchor(b,o,s,r,i,strategy="residual")
    assert np.array_equal(out[10,10],b[10,10]) and w[10,10]==0
    assert np.array_equal(out[...,3:],b[...,3:])
    assert m["after"]["mae_srgb"]<m["before"]["mae_srgb"]


def test_glb_patch_preserves_non_color_buffers_and_rejects_unbound():
    import io,json,struct
    from PIL import Image
    from kandinsky3d_lane.reference_anchor import replace_basecolor,_parse_glb,_view_bytes,_png_view
    old=np.empty((8,8,5),np.uint8);old[:]=[8,30,100,50,180]
    mr=np.zeros((8,8,3),np.uint8);mr[...,1:]=old[...,3:]
    def png(a):
        p=io.BytesIO(); Image.fromarray(a).save(p,format="PNG");return p.getvalue()
    parts=[b"GEOM",png(old[...,:3]),png(mr),b"NORM"]
    views=[];blob=b""
    for data in parts:
        views.append({"buffer":0,"byteOffset":len(blob),"byteLength":len(data)})
        blob+=data+b"\0"*((-len(data))%4)
    doc={"asset":{"version":"2.0"},"buffers":[{"byteLength":len(blob)}],"bufferViews":views,
        "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":1}}}],
        "textures":[{"source":0},{"source":1}],"images":[{"bufferView":1,"mimeType":"image/png"},{"bufferView":2,"mimeType":"image/png"}],
        "accessors":[{"bufferView":0},{"bufferView":3}]}
    js=json.dumps(doc).encode();js+=b" "*((-len(js))%4)
    glb=struct.pack("<5I",0x46546c67,2,28+len(js)+len(blob),len(js),0x4e4f534a)+js+struct.pack("<II",len(blob),0x004e4942)+blob
    new=old.copy();new[:4,:4,0]=np.arange(16).reshape(4,4)
    output=replace_basecolor(glb,old,new)
    outdoc,outbin=_parse_glb(output)
    for k in (0,2,3):assert _view_bytes(outdoc,outbin,k)==parts[k]
    assert np.array_equal(_png_view(outdoc,outbin,"baseColorTexture")[1],new[...,:3])
    bad=old.copy();bad[0,0,4]=1
    with pytest.raises(ValueError,match="not bound"):
        replace_basecolor(glb,old,bad)
