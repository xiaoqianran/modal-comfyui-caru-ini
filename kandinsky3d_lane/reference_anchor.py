"""Opt-in, CPU-only reference-appearance repair on a captured fixed PBR atlas.

This is NOT intrinsic albedo recovery or model retraining. Only front-visible,
already-observed texels may influence baseColor; the original MR and geometry
remain byte identical. Unknown areas remain the generated baseline.
"""
import io
import json
import struct
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates, gaussian_filter

from .cpu_stage import file_sha, MAX_STAGE_BYTES
from .def_replay import _read_capture, UPSTREAM


def _smooth(x, low, high):
    t = np.clip((x-low)/(high-low), 0, 1)
    return t*t*(3-2*t)


def _linear(x):
    return np.where(x <= 0.04045, x/12.92, ((x+0.055)/1.055)**2.4)


def _srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92*x, 1.055*x**(1/2.4)-0.055)


def _sample(a, coords):
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 2:
        return map_coordinates(a, coords, order=1, mode="constant", cval=0, prefilter=False)
    return np.stack([_sample(a[..., i], coords) for i in range(a.shape[-1])], axis=-1)


def _visibility_tolerance(position):
    valid = np.linalg.norm(position, axis=-1) > 1e-6
    values = []
    for axis in (0, 1):
        p, q = np.moveaxis(position, axis, 0)[:-1], np.moveaxis(position, axis, 0)[1:]
        v = np.moveaxis(valid, axis, 0)
        delta = np.linalg.norm(p-q, axis=-1)
        values.append(delta[v[:-1] & v[1:] & (delta < .05)])
    values = np.concatenate(values)
    if not values.size:
        raise ValueError("no geometry visibility calibration")
    return max(.002, float(np.percentile(values, 95))*2)


def _metrics(reference, prediction):
    d = np.asarray(prediction, np.float64)-reference
    return {"count": len(d), "mae_srgb": float(np.mean(np.abs(d))),
            "median_luma_srgb": float(np.median(prediction@np.array([.2126,.7152,.0722])))}


def anchor(baked, observed, surface, rgba, info, *, strength=.92, strategy="appearance", sigma=4.):
    """Pure array operation on one explicitly selected orthographic front view.

    Confidence is in camera/surface coordinates (not UV-chart distance), smooth
    across continuous visible surfaces; near silhouette, disocclusion and
    grazing angles the correction fades to zero. No unobserved texel changes.
    """
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("strength must be within [0,1]")
    if strategy not in ("appearance","residual") or not 0.5<=sigma<=16:
        raise ValueError("unsupported anchor strategy/sigma")
    n = baked.shape[0]
    if (baked.dtype != np.uint8 or baked.shape != (n,n,5) or not 0<n<=2048
            or observed.dtype != np.bool_ or observed.shape != (n,n)
            or surface["valid"].dtype != np.bool_ or surface["valid"].shape != (n,n)
            or rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[-1] != 4):
        raise ValueError("wrong capture layout")
    h,w = rgba.shape[:2]
    if not (8<=h<=2048 and 8<=w<=2048):
        raise ValueError("invalid reference shape")
    depth,cosine,position,matrix = (np.asarray(info[k],np.float32) for k in ("depth","cosine","position","world_to_camera"))
    if depth.shape!=(h,w) or cosine.shape!=(h,w) or position.shape!=(h,w,3) or matrix.shape!=(3,4):
        raise ValueError("mismatched projection view")
    shape=(n,n,3)
    if surface["position"].shape!=shape or surface["normal"].shape!=shape:
        raise ValueError("mismatched surface buffers")
    if any(not np.isfinite(a).all() for a in (depth,cosine,position,matrix,surface["position"],surface["normal"])):
        raise ValueError("nonfinite capture")
    rotation=matrix[:,:3]
    if not np.allclose(rotation@rotation.T,np.eye(3),rtol=0,atol=1e-4) or abs(float(np.linalg.det(rotation))-1)>1e-4 or np.linalg.norm(matrix[:,3])<.1:
        raise ValueError("invalid orthographic camera pose")
    refmask=rgba[...,3]>=250
    visible=depth>0
    common=refmask & visible
    overlap=float(common.sum()/max(1,(refmask|visible).sum()))
    if overlap<.65 or common.sum()<32:
        raise ValueError("reference/camera silhouette agreement too low for anchoring")
    # A source-confidence distance transform guards alpha/geometry edges;
    # inter-surface occlusion is independently checked against world positions.
    ed=distance_transform_edt(common).astype(np.float32)
    pos_discontinuity=np.zeros((h,w),np.bool_)
    tol=_visibility_tolerance(position)
    for axis in (0,1):
        p=np.moveaxis(position,axis,0)
        v=np.moveaxis(visible,axis,0)
        large=(np.linalg.norm(p[1:]-p[:-1],axis=-1)>tol) & v[1:] & v[:-1]
        edges=np.moveaxis(pos_discontinuity,axis,0)
        edges[1:] |= large
        edges[:-1] |= large
    interior=distance_transform_edt(~pos_discontinuity).astype(np.float32) if pos_discontinuity.any() else np.full((h,w),max(h,w),dtype=np.float32)
    source_weight=_smooth(ed,2,6)*_smooth(interior,1,3)*_smooth(cosine,.65,.90)
    source_weight*=common
    if strategy=="residual":
        source_weight=gaussian_filter(source_weight,2.)*_smooth(ed,1,4)*common
    index=np.flatnonzero((surface["valid"] & observed).ravel())
    if not index.size:
        raise ValueError("empty observed atlas surface")
    result=baked.copy()
    weight_map=np.zeros((n,n),np.float32)
    correction_count=0
    # Sparse chunking avoids materializing 2K camera grids for every view.
    confidence_count=0
    before_parts=[];after_parts=[];target_parts=[]
    direction=-matrix[:,:3].T@matrix[:,3]
    direction/=np.linalg.norm(direction)
    target_linear=_linear(rgba[...,:3].astype(np.float32)/255)
    if strategy=="residual":
        raw=np.asarray(info.get("raw_rgb"),dtype=np.float32)
        if raw.shape!=(h,w,3) or not np.isfinite(raw).all() or raw.min()<0 or raw.max()>1:
            raise ValueError("residual strategy requires actual raw view RGB")
        support=common.astype(np.float32)
        denom=np.maximum(gaussian_filter(support,sigma),1e-6)
        residual=gaussian_filter((target_linear-_linear(raw))*support[...,None],(sigma,sigma,0))/denom[...,None]
    for start in range(0,len(index),262144):
        idx=index[start:start+262144]
        p=surface["position"].reshape(-1,3)[idx]
        normals=surface["normal"].reshape(-1,3)[idx]
        pc=p@matrix[:,:3].T+matrix[:,3]
        x=(pc[:,0]+.5)*w-.5
        y=(.5-pc[:,1])*h-.5
        coords=np.stack((y,x))
        sample_p=_sample(position, coords)
        delta=np.linalg.norm(sample_p-p,axis=-1)
        surface_cos=normals@direction
        confidence=_sample(source_weight,coords)*_smooth(surface_cos,.60,.88)
        confidence*=1-_smooth(delta,tol*.5,tol)
        confidence*=((np.linalg.norm(sample_p,axis=-1)>1e-6)&(delta<=tol)
                    &(x>=0)&(x<=w-1)&(y>=0)&(y<=h-1))
        confidence=np.clip(confidence,0,1)
        wgt=confidence*strength
        supported=wgt>0
        if not supported.any(): continue
        chosen=idx[supported]
        target=_sample(target_linear,coords[:,supported])
        orig=baked.reshape(-1,5)[chosen,:3].astype(np.float32)/255
        if strategy=="appearance":
            out=_srgb(_linear(orig)*(1-wgt[supported,None])+target*wgt[supported,None])
        else:
            out=_srgb(_linear(orig)+_sample(residual,coords[:,supported])*wgt[supported,None])
        new=np.clip(np.floor(out*255+.5),0,255).astype(np.uint8)
        result.reshape(-1,5)[chosen,:3]=new
        weight_map.ravel()[chosen]=wgt[supported]
        correction_count+=int(np.count_nonzero(np.any(new!=baked.reshape(-1,5)[chosen,:3],axis=-1)))
        high=confidence[supported]>.8
        if high.any():
            confidence_count+=int(high.sum())
            before_parts.append(orig[high]);after_parts.append(new[high].astype(np.float32)/255);target_parts.append(_srgb(target[high]))
    if not confidence_count and strength>0:
        raise ValueError("no high-confidence surface support")
    if not np.array_equal(result[...,3:],baked[...,3:]) or not np.array_equal(result[weight_map==0],baked[weight_map==0]):
        raise RuntimeError("unexpected change outside baseColor/projected support")
    metrics={"strength":float(strength),"strategy":strategy,"sigma":float(sigma),"silhouette_iou":overlap,"visibility_tolerance":tol,
             "observed_texels":int(observed.sum()),"observed_surface_texels":len(index),
             "anchored_texels":int(np.count_nonzero(weight_map>0)),
             "changed_rgb_texels":correction_count,"high_confidence_texels":confidence_count,
             "unobserved_texels_changed":0,"roughness_metallic_values_changed":0}
    if confidence_count:
        b,a,t=map(np.concatenate,(before_parts,after_parts,target_parts))
        metrics.update(before=_metrics(t,b),after=_metrics(t,a),target=_metrics(t,t))
    return result,weight_map,metrics


def _parse_glb(data):
    if len(data)<28: raise ValueError("truncated GLB")
    magic,version,size,n,kind=struct.unpack_from("<5I",data)
    if (magic,version,size,kind)!=(0x46546c67,2,len(data),0x4e4f534a):
        raise ValueError("invalid GLB header")
    length,typ=struct.unpack_from("<II",data,20+n)
    if typ!=0x004e4942 or 28+n+length!=len(data):
        raise ValueError("expected one JSON and one BIN chunk")
    doc=json.loads(data[20:20+n])
    if len(doc["buffers"])!=1 or doc["buffers"][0].get("uri"):
        raise ValueError("expected one embedded buffer")
    return doc,data[28+n:]


def _view_bytes(doc,bin_data,i):
    v=doc["bufferViews"][i]
    start=v.get("byteOffset",0);end=start+v["byteLength"]
    if v.get("buffer",0)!=0 or not 0<=start<end<=len(bin_data):
        raise ValueError("invalid buffer view")
    return bin_data[start:end]


def _png_view(doc,blob,slot):
    mat=doc["materials"][0]["pbrMetallicRoughness"]
    image=doc["images"][doc["textures"][mat[slot]["index"]]["source"]]
    if image["mimeType"]!="image/png" or "uri" in image:
        raise ValueError("expected embedded PNG")
    i=image["bufferView"]
    with Image.open(io.BytesIO(_view_bytes(doc,blob,i))) as im:
        return i,np.asarray(im.convert("RGB"))


def replace_basecolor(glb,original,candidate):
    """Replace only embedded RGB PNG, retaining every other bufferView exactly."""
    doc,blob=_parse_glb(glb)
    if len(doc["materials"])!=1:
        raise ValueError("candidate only supports captured one-material GLB")
    i,base=_png_view(doc,blob,"baseColorTexture")
    j,mr=_png_view(doc,blob,"metallicRoughnessTexture")
    if (i==j or not np.array_equal(base,original[...,:3])
            or not np.array_equal(mr[...,1],original[...,3])
            or not np.array_equal(mr[...,2],original[...,4])
            or not np.array_equal(candidate[...,3:],original[...,3:])):
        raise ValueError("GLB not bound to original capture or MR changed")
    if any(a.get("bufferView")==i for a in doc.get("accessors",[])) or sum(x.get("bufferView")==i for x in doc["images"])!=1:
        raise ValueError("baseColor bufferView shared")
    view=doc["bufferViews"][i];start=view.get("byteOffset",0);end=start+view["byteLength"]
    padded=(end+3)//4*4
    if start%4 or padded>len(blob) or any(blob[end:padded]):
        raise ValueError("nonstandard image padding")
    png=io.BytesIO();Image.fromarray(candidate[...,:3]).save(png,format="PNG")
    new=png.getvalue();new_padded=new+b"\0"*((-len(new))%4)
    delta=len(new_padded)-(padded-start)
    orig_views=[_view_bytes(doc,blob,k) for k in range(len(doc["bufferViews"]))]
    for k,v in enumerate(doc["bufferViews"]):
        if k==i:
            v["byteLength"]=len(new);continue
        a=v.get("byteOffset",0);b=a+v["byteLength"]
        if a>=padded: v["byteOffset"]=a+delta
        elif b>start: raise ValueError("overlapping GLB bufferViews")
    newblob=blob[:start]+new_padded+blob[padded:]
    doc["buffers"][0]["byteLength"]+=delta
    js=json.dumps(doc,separators=(",",":")).encode()
    js+=b" "*((-len(js))%4)
    result=struct.pack("<5I",0x46546c67,2,28+len(js)+len(newblob),len(js),0x4e4f534a)+js+struct.pack("<II",len(newblob),0x004e4942)+newblob
    check,bb=_parse_glb(result)
    if not all(_view_bytes(check,bb,k)==v for k,v in enumerate(orig_views) if k!=i):
        raise RuntimeError("non-baseColor GLB data changed")
    if not np.array_equal(_png_view(check,bb,"baseColorTexture")[1],candidate[...,:3]):
        raise RuntimeError("new texture readback differs")
    return result


def replay(capture,glb,destination,*,strength=.92,strategy="appearance",sigma=4.):
    """Explicit offline entrypoint; digest-verified actual inputs only."""
    from safetensors import safe_open
    capture,glb,destination=map(Path,(capture,glb,destination))
    if destination.exists(): raise FileExistsError(destination)
    started=perf_counter()
    a,ir=_read_capture(capture,"input")
    out,orr=_read_capture(capture,"output")
    surface,dr=_read_capture(capture,"def")
    _,ur=_read_capture(capture,"uv")
    manifest=json.loads((capture/"diffusion.json").read_text("utf8"))
    tensor=capture/"diffusion.safetensors"
    if (ir["kind"]!="actual_model_prediction" or ir["upstream"]!=UPSTREAM
        or orr["input_sha256"]!=ir["sha256"] or dr["prepared_sha256"]!=ir["prepared_sha256"]
        or ur["prepared_sha256"]!=ir["prepared_sha256"] or dr["uv_artifact_sha256"]!=ur["sha256"]
        or manifest["capture_input_sha256"]!=ir["sha256"]
        or not 0<tensor.stat().st_size<=MAX_STAGE_BYTES
        or tensor.stat().st_size!=manifest["artifact"]["bytes"]
        or file_sha(tensor)!=manifest["artifact"]["sha256"]):
        raise ValueError("unverified actual model capture")
    with safe_open(str(tensor),framework="np") as t:
        rgba=t.get_tensor("aligned_rgba")
    centers=[-a[f"{i}_world_to_camera"][:,:3].T@a[f"{i}_world_to_camera"][:,3] for i in range(6)]
    # Pinned upstream transforms glTF +Z front to Blender -Y.
    scores=[c@np.array([0,-1,0])/np.linalg.norm(c) for c in centers]
    front=int(np.argmax(scores))
    if scores[front]<.996: raise ValueError("no matching axis-aligned front view")
    info={k:a[f"{front}_{k}"] for k in ("position","depth","cosine","world_to_camera")}
    info["raw_rgb"]=a[f"{front}_view"][...,:3]
    prepared_s=perf_counter()-started
    t=perf_counter()
    candidate,weights,metrics=anchor(out["baked"],out["observed"],surface,rgba,info,strength=strength,strategy=strategy,sigma=sigma)
    compute_s=perf_counter()-t
    if strength>0 and metrics["after"]["mae_srgb"] >= metrics["before"]["mae_srgb"]:
        raise RuntimeError("appearance anchor failed reference fidelity gate")
    t=perf_counter()
    import trimesh
    source=glb.read_bytes()
    mesh=trimesh.load(io.BytesIO(source),file_type="glb",force="mesh",process=False)
    if (not np.array_equal(mesh.faces,a["faces"]) or not np.array_equal(mesh.vertices,a["vertices"].astype(np.float32))
            or not np.allclose(mesh.visual.uv,a["uv"],rtol=0,atol=6e-8)
            or not np.array_equal(surface["normalized_vertices"],a["normalized_vertices"])
            or not np.array_equal(surface["normalized_normals"],a["normalized_normals"])):
        raise ValueError("GLB geometry/UV does not match actual captured mesh")
    payload=replace_basecolor(source,out["baked"],candidate)
    destination.mkdir(parents=True,exist_ok=False)
    (destination/"anchored.glb").write_bytes(payload)
    np.savez(destination/"anchored-atlas.npz",baked=candidate,weight=weights)
    report={"mode":"actual_fixed_atlas_appearance_anchor","physical_albedo_ground_truth":False,"production_ready":False,
            "source_code_sha256":file_sha(Path(__file__)),
            "capture_def_sha256":dr["sha256"],"capture_uv_sha256":ur["sha256"],
            "capture_output_sha256":orr["sha256"],"capture_diffusion_sha256":manifest["artifact"]["sha256"],
            "source_glb_sha256":file_sha(glb),"input_sha256":ir["sha256"],
            "front_view_index":front,"front_direction_dot":float(scores[front]),"metrics":metrics,
            "timings_s":{"read_capture":prepared_s,"anchor":compute_s,"export":perf_counter()-t},
            "files":{p.name:{"bytes":p.stat().st_size,"sha256":file_sha(p)} for p in destination.iterdir()}}
    (destination/"report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    return report


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",required=True,type=Path)
    p.add_argument("--glb",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--strength",default=.92,type=float)
    p.add_argument("--strategy",choices=("appearance","residual"),default="appearance")
    p.add_argument("--sigma",type=float,default=4.)
    args=p.parse_args()
    print(json.dumps(replay(args.capture,args.glb,args.out,strength=args.strength,strategy=args.strategy,sigma=args.sigma),indent=2))


if __name__=="__main__":
    main()
