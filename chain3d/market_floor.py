"""Optional inset floor for the audited market fixture only. Never edit the source."""
from pathlib import Path
import json, struct, sys, io
import numpy as np
from PIL import Image

MARKET = "077daa7abf63b9fff1255e814d86893cb93b2e94430eed825c905a5269813648"

def repair(folder):
    report=json.loads((folder/"report.json").read_text())
    if report["proof"]["input"]["sha256"] != MARKET:
        raise ValueError("Only the audited market reference is supported")
    from audit_glb import audit
    audit(folder)
    with (folder/"result.glb").open("rb") as f:
        f.seek(12)
        n, tag=struct.unpack("<I4s",f.read(8))
        doc=json.loads(f.read(n))
        n, tag=struct.unpack("<I4s",f.read(8))
        data=f.read(n)
    views=doc["bufferViews"]
    def view(idx):
        row=views[idx]
        a=row.get("byteOffset",0)
        return memoryview(data)[a:a+row["byteLength"]]
    x,y,z=np.frombuffer(view(0),"<f4").reshape(-1,3).T
    floor=(abs(y+.5821)<.0004)
    rim=floor & (x>-.218)&(x<-.145)&(z>-.30)&(z<.205)
    gap=(x>-.11)&(x<-.024)&(z>-.23)&(z<.16)&(abs(y+.586)<.01)
    if rim.sum()<500 or gap.sum()>100:
        raise ValueError("Floor no longer matches inspected geometry")
    uv=np.frombuffer(view(2),"<f4").reshape(-1,2)[rim]
    im=np.asarray(Image.open(io.BytesIO(view(doc["images"][0]["bufferView"]))))[:,:,:3]
    u,v=(uv*4095).round().astype(int).T
    samples=im[v,u].astype(float)/255
    rgb=np.median(np.where(samples<=.04045,samples/12.92,((samples+.055)/1.055)**2.4),axis=0)
    # Recess both surfaces to avoid coplanar flicker against the surviving floor.
    lo,hi=-.5906,-.5827
    x0,x1,z0,z1=-.15,.107,-.315,.218
    points=np.array([[a,b,c] for b in (lo,hi) for c in (z0,z1) for a in (x0,x1)],"<f4")
    tris=np.array([[0,1,3],[0,3,2],[4,7,5],[4,6,7],[0,4,5],[0,5,1],
                   [2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]],"<u2")
    start=len(data)
    def append(arr,kind,target,component,**kwargs):
        nonlocal start
        views.append(dict(buffer=0,byteOffset=start,byteLength=arr.nbytes,target=target))
        start+=arr.nbytes
        doc["accessors"].append(dict(bufferView=len(views)-1,componentType=component,
            count=len(arr),type=kind,**kwargs))
        return len(doc["accessors"])-1
    pos=append(points,"VEC3",34962,5126,min=points.min(0).tolist(),max=points.max(0).tolist())
    idx=append(tris.ravel(),"SCALAR",34963,5123)
    doc["materials"].append(dict(name="Floor inset",pbrMetallicRoughness=dict(
        baseColorFactor=[*rgb.tolist(),1],metallicFactor=0,roughnessFactor=.85)))
    doc["meshes"].append(dict(primitives=[dict(attributes={"POSITION":pos},indices=idx,
        material=len(doc["materials"])-1,mode=4)]))
    doc["nodes"].append(dict(name="Market floor insert",mesh=len(doc["meshes"])-1))
    doc["scenes"][0]["nodes"].append(len(doc["nodes"])-1)
    doc["buffers"][0]["byteLength"]=start
    header=json.dumps(doc,separators=(",",":")).encode()
    header+=b" "*(-len(header)%4)
    target=folder/"market-floor.glb"
    with target.open("xb") as f:
        f.write(struct.pack("<4sIII4s",b"glTF",2,28+len(header)+start,len(header),b"JSON"))
        f.write(header)
        f.write(struct.pack("<I4s",start,b"BIN\0"))
        f.write(data)
        f.write(points.tobytes())
        f.write(tris.tobytes())
    print(target, "linear RGB",rgb,"rim samples",len(samples))

if __name__=="__main__":
    repair(Path(sys.argv[1]))
