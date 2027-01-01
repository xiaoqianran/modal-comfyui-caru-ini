"""Offline, data-only gates shared by the runner and Terra. No Modal import."""
import hashlib
import io
import json
import struct
from pathlib import Path

LOCK = json.loads(Path(__file__).with_name("models.lock.json").read_text("utf-8-sig"))
MODES = {"geo": ("dino", "geo"), "tex": ("tex",), "both": ("dino", "geo", "tex")}
FACE_LIMIT = 150_000
GPU_TIMEOUT = 900
GPU_PROFILES = {
    "RTX-PRO-6000": {"sm": "120", "capability": (12,0), "name": "RTX PRO 6000", "blender_sm": "120", "attention": "kandi"},
    "L40S": {"sm": "89", "capability": (8,9), "name": "L40S", "blender_sm": "86", "attention": "fa2"},
}
OPTIMIZATIONS=("baseline","cpu-overlap")

def gpu_profile(gpu):
    return GPU_PROFILES[gpu]

def cache_keys(gpu):
    sm=gpu_profile(gpu)["sm"]
    return (f"py312-cu128-t271-sm{sm}-9e93523",f"py312-cu128-t271-sm{sm}-b1965ad")

def validate_gpu(gpu, count, name, capability):
    spec=gpu_profile(gpu)
    if count!=1 or tuple(capability)!=spec["capability"] or spec["name"] not in name:
        raise RuntimeError(f"unexpected GPU for {gpu}: {count} x {name} {capability}")
MAX_IMAGE = 20 << 20
MAX_GLB = 256 << 20


def plan(mode,gpu='RTX-PRO-6000',optimization='baseline'):
    if optimization not in OPTIMIZATIONS or (mode=='geo' and optimization!='baseline'):
        raise ValueError('CPU overlap applies to texture-containing modes only')
    spec=gpu_profile(gpu)
    selected = MODES[mode]
    return {"mode": mode, "weights_bytes": sum(f["size"] for k in selected for f in LOCK[k]["files"]),
            "sources": {k: LOCK[k]["id"] + "@" + LOCK[k]["revision"] for k in selected},
            "gpu": gpu, "expected_sm": spec["sm"], "geometry_attention": spec["attention"],
            "optimization": optimization, "gpu_timeout_s": GPU_TIMEOUT, "min": 0, "max": 1,
            "retries": 0, "compute_region": None, "tex_mesh_face_limit": FACE_LIMIT,
            "status": "experimental-unaccepted", "renderer": "Blender 5.3.1 candidate"}


def check_node_source(source):
    """Verify the pinned node entry contracts without importing CUDA-only Comfy."""
    import ast
    tree=ast.parse(source)
    classes={n.name:n for n in tree.body if isinstance(n,ast.ClassDef)}
    expected={"LoadKandinsky3D":["cls","model","dino"],
              "GenerateKandinsky3DMesh":["cls","pipeline","image","mask","seed","coarse_steps","detail_steps","target_faces"]}
    for name,args in expected.items():
        methods={n.name:n for n in classes[name].body if isinstance(n,ast.FunctionDef)}
        if [a.arg for a in methods["execute"].args.args]!=args:
            raise ValueError(f"upstream node signature changed: {name}")
        schema=methods["define_schema"]
        if not any(isinstance(n,ast.keyword) and n.arg=="node_id" and
                   isinstance(n.value,ast.Constant) and n.value.value==name for n in ast.walk(schema)):
            raise ValueError(f"upstream node ID changed: {name}")


def verify_file(path, meta, full=True):
    size = path.stat().st_size
    if size != meta["size"]:
        raise ValueError(f"wrong byte count: {path.name}")
    if not full:
        return
    wanted = meta["digest"]
    if len(wanted) == 64:
        h = hashlib.sha256()
    else:
        h = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != wanted:
        raise ValueError(f"model integrity mismatch: {path.name}")


def alpha_image(data):
    from PIL import Image
    if not data or len(data) > MAX_IMAGE:
        raise ValueError("supply an RGBA PNG no larger than 20 MiB")
    with Image.open(io.BytesIO(data)) as im:
        if im.format != "PNG" or im.mode != "RGBA" or max(im.size) > 4096:
            raise ValueError("expected an RGBA PNG up to 4096 px")
        lo, hi = im.getchannel("A").getextrema()
        if lo == hi or hi == 0:
            raise ValueError("expected a visible foreground with a supplied varying alpha mask")
        return im.copy()


def _item(seq, i):
    if type(i) is not int or not 0 <= i < len(seq):
        raise ValueError("unresolved glTF index")
    return seq[i]


def inspect_glb(data, *, pbr=False):
    """Positive indexed triangle geometry; both PBR textures embedded and referenced."""
    if not 28 <= len(data) <= MAX_GLB:
        raise ValueError("GLB size outside bounds")
    magic, ver, size, n, kind = struct.unpack_from("<4sIIII", data)
    if (magic, ver, size, kind) != (b"glTF", 2, len(data), 0x4e4f534a) or n%4 or 28+n > size:
        raise ValueError("invalid GLB envelope")
    doc = json.loads(data[20:20+n])
    blen, btype = struct.unpack_from("<II", data, 20+n)
    if btype != 0x004e4942 or 28+n+blen != size or blen == 0:
        raise ValueError("invalid embedded GLB buffer")
    if len(doc["buffers"]) != 1 or any("uri" in v for v in doc["buffers"]+doc.get("images",[])):
        raise ValueError("external GLB resources not accepted")
    bufsize=doc["buffers"][0]["byteLength"]
    if not 0 < bufsize <= blen or blen-bufsize>3:
        raise ValueError("invalid buffer length")
    views=doc["bufferViews"]
    for v in views:
        if v["buffer"] != 0 or min(v.get("byteOffset",0),v["byteLength"])<0 or v.get("byteOffset",0)+v["byteLength"]>bufsize:
            raise ValueError("bufferView exceeds BIN")
    binary=memoryview(data)[28+n:]
    def values(acc,kind):
        formats={"VEC3":(5126,"<3f"),"VEC2":(5126,"<2f")}
        if kind=="SCALAR":
            if acc["componentType"] not in (5121,5123,5125): raise ValueError("invalid index encoding")
            fmt={5121:"<B",5123:"<H",5125:"<I"}[acc["componentType"]]
        else:
            component,fmt=formats[kind]
            if acc["componentType"]!=component: raise ValueError("unexpected attribute encoding")
        v=_item(views,acc["bufferView"])
        width=struct.calcsize(fmt); stride=v.get("byteStride",width); offset=acc.get("byteOffset",0); num=acc["count"]
        if acc["type"]!=kind or acc.get("sparse") or num<1 or stride<width or offset<0 or offset+(num-1)*stride+width>v["byteLength"]:
            raise ValueError("invalid accessor range")
        start=v.get("byteOffset",0)+offset
        if stride==width: return struct.iter_unpack(fmt,binary[start:start+num*width])
        return (struct.unpack_from(fmt,binary,start+i*stride) for i in range(num))
    from math import isfinite
    checked=set()
    count=0
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            pos=_item(doc["accessors"],prim["attributes"]["POSITION"])
            idx=_item(doc["accessors"],prim["indices"])
            if (prim.get("mode",4)!=4 or pos["type"]!="VEC3" or pos["count"]<3 or
                idx["type"]!="SCALAR" or idx["count"]<=0 or idx["count"]%3):
                raise ValueError("expected indexed triangles")
            if any(not all(map(isfinite,xyz)) for xyz in values(pos,"VEC3")) or any(i>=pos["count"] for i, in values(idx,"SCALAR")):
                raise ValueError("nonfinite vertices or out-of-range index")
            count += idx["count"]//3
            if pbr:
                uv=_item(doc["accessors"],prim["attributes"]["TEXCOORD_0"])
                if uv["count"]!=pos["count"] or any(not all(map(isfinite,xy)) for xy in values(uv,"VEC2")):
                    raise ValueError("invalid UV")
                mat=_item(doc["materials"],prim["material"])["pbrMetallicRoughness"]
                for prop in ("baseColorTexture","metallicRoughnessTexture"):
                    tex=_item(doc["textures"],mat[prop]["index"])
                    img=_item(doc["images"],tex["source"])
                    v=_item(views,img["bufferView"])
                    start=28+n+v.get("byteOffset",0)
                    if v["byteLength"]<8 or not (data[start:start+8]==b"\x89PNG\r\n\x1a\n" or data[start:start+2]==b"\xff\xd8"):
                        raise ValueError("missing embedded PBR image")
                    if img["bufferView"] not in checked:
                        from PIL import Image
                        with Image.open(io.BytesIO(data[start:start+v["byteLength"]])) as im:
                            im.verify()
                        checked.add(img["bufferView"])
    if count == 0:
        raise ValueError("empty mesh")
    return {"triangles":count, "bytes":len(data), "sha256":hashlib.sha256(data).hexdigest(), "pbr":pbr}
