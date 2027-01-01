from types import SimpleNamespace
import json
import math
import pytest

from mesh_graph_bridge.bridge import Asset,MeshJob,GEOMETRY,GLTF
from mesh_graph_bridge.nodes import WorkerPort,build_nodes,wire_handle,from_wire


def payload():
    # Minimal native metadata only: the production worker supplies real numeric validation.
    return SimpleNamespace(vertices=SimpleNamespace(shape=(3,3)),faces=SimpleNamespace(shape=(1,3)))


def test_dependency_free_graph_token_and_single_job_lifetime():
    asset=Asset(payload(),GEOMETRY,GLTF,"geometry")
    count=[]
    p=WorkerPort(reference_bytes=lambda k:b"source",decode_reference=lambda b:b,validate=lambda a:None,
        load_geometry=lambda k:asset,generate={},refine={"native":lambda a,i:a},
        strip_material=lambda *_:None,texture=lambda *_:None,
        export_verified=lambda a:(count.append(a.native) or "verified.glb"))
    nodes=build_nodes(p)
    assert "CaruBridgeGenerate" not in nodes
    assert math.isnan(nodes["CaruBridgeMeshInput"].IS_CHANGED())
    incoming=nodes["CaruBridgeMeshInput"]().execute("a"*32,"b"*32)[0]
    # Comfy can't pass arbitrary file paths or pickle-backed native mesh payloads.
    with pytest.raises(ValueError):from_wire({**incoming,"path":"bad"})
    wire=json.loads(json.dumps(incoming))
    with pytest.raises(RuntimeError,match="already owns"):p.source("a"*32,"b"*32)
    out=nodes["CaruBridgeRefine"]().execute(wire,"native")[0]
    assert nodes["CaruBridgeMeshOutput"]().execute(out)==("verified.glb",)
    assert count[0] is asset.native
    with pytest.raises(RuntimeError,match="No active"):p.output(out)


def test_source_gate_rejects_foreign_and_decode_bound():
    seen=[]
    a=MeshJob(b"actual-image",lambda b:(seen.append(b) or b),check=lambda a:None)
    b=MeshJob(b"other-image",lambda b:b,check=lambda a:None)
    assert seen==[b"actual-image"]
    handle=a.mesh_input(Asset(payload(),GEOMETRY,GLTF,"native"))
    with pytest.raises(ValueError,match="Foreign"):b.mesh_output(handle,lambda x:x)
    assert from_wire(wire_handle(handle))==handle
    a.close();b.close()


def test_verified_metre_units_cannot_be_silently_lost():
    from mesh_graph_bridge.bridge import METRIC
    job=MeshJob(b"img",lambda b:b,check=lambda a:None)
    h=job.mesh_input(Asset(payload(),GEOMETRY,GLTF,"calibrated-input",METRIC))
    assert h.units==METRIC
    with pytest.raises(ValueError,match="violates"):
        job.refine(h,lambda a,i:Asset(payload(),GEOMETRY,GLTF,"lost-units"))
    assert job.closed


def test_wangp_tensor_dtype_bridge_keeps_device():
    from mesh_graph_bridge.native import make_wangp_mesh
    class Tensor:
        def __init__(self,dtype,device):self.dtype=dtype;self.device=device
        def float(self):return Tensor("float32",self.device)
        def long(self):return Tensor("int64",self.device)
    v,f=Tensor("float16","cuda:0"),Tensor("int32","cuda:0")
    result=make_wangp_mesh(v,f,lambda a,b:(a,b))
    assert [t.dtype for t in result]==["float32","int64"]
    assert all(t.device=="cuda:0" for t in result)
    with pytest.raises(ValueError,match="device"):make_wangp_mesh(v,Tensor("int32","cpu"),lambda a,b:None)
