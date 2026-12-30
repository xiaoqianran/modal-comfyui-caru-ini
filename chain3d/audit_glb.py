"""Read-only checks for the native 3D worker's indexed GLB output."""
import hashlib
import json
import struct
import sys
from pathlib import Path
import numpy as np

def audit(folder):
    folder = Path(folder)
    path = folder / "result.glb"
    receipt = json.loads((folder / "report.json").read_text())["glb"]
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != receipt["sha256"]:
            raise ValueError("Local file differs from GPU export")
        f.seek(0)
        magic, version, total, length, tag = struct.unpack("<4sIII4s", f.read(20))
        assert (magic, version, total, tag) == (b"glTF", 2, path.stat().st_size, b"JSON")
        doc = json.loads(f.read(length))
        n, tag = struct.unpack("<I4s", f.read(8))
        base = f.tell()
        assert tag == b"BIN\0" and base + n == total
    def read(idx):
        a = doc["accessors"][idx]
        view = doc["bufferViews"][a["bufferView"]]
        dtype = {5126:"<f4",5125:"<u4",5123:"<u2"}[a["componentType"]]
        cols = {"SCALAR":1,"VEC2":2,"VEC3":3}[a["type"]]
        offset = base + view.get("byteOffset",0) + a.get("byteOffset",0)
        assert "byteStride" not in view
        return np.memmap(path, mode="r", offset=offset, dtype=dtype, shape=(a["count"],cols))
    p, = doc["meshes"][0]["primitives"]
    attrs = p["attributes"]
    xyz, normals, uv = [read(attrs[k]) for k in ("POSITION","NORMAL","TEXCOORD_0")]
    assert all(np.isfinite(a).all() and len(a)==len(xyz) for a in (xyz,normals,uv))
    faces = read(p["indices"]).reshape(-1,3)
    assert faces.max() < len(xyz) and len(faces)==receipt["faces"]
    # Merge exact XYZ duplicates across UV seams before counting edge incidence.
    _, ids = np.unique(xyz.view("V12").ravel(), return_inverse=True)
    triangles = ids.astype(np.uint64)[faces]
    pairs = np.empty((3,len(faces)), dtype=np.uint64)
    for i in range(3):
        a,b=triangles[:,i],triangles[:,(i+1)%3]
        pairs[i]=(np.minimum(a,b)<<32) | np.maximum(a,b)
    _, count = np.unique(pairs,return_counts=True)
    return dict(vertices=len(xyz),faces=len(faces),boundary_edges=int((count==1).sum()),
                nonmanifold_edges=int((count>2).sum()),uv_range=[float(uv.min()),float(uv.max())],
                sha256=receipt["sha256"])

if __name__=="__main__":
    print(json.dumps(audit(sys.argv[1]), indent=2))
