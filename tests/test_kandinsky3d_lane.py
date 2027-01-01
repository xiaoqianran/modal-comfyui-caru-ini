"""Local public-entry tests: no credentials, model weights, network, or GPU."""
import contextlib
import hashlib
import io
import json
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image
from kandinsky3d_lane import __main__ as cli
from kandinsky3d_lane import contracts as c


def img(mode="RGBA",flat=False):
    im=Image.new(mode,(8,8),"white")
    if not flat: im.putpixel((0,0),(0,0,0,0) if mode=="RGBA" else (0,0,0))
    b=io.BytesIO(); im.save(b,"PNG")
    return b.getvalue()


def triangle(*,index=2,external=False,pbr=False):
    xyz=struct.pack("<9f",0,0,0,1,0,0,0,1,0)
    idx=struct.pack("<3I",0,1,index)
    uv=struct.pack("<6f",0,0,1,0,0,1)
    png=img()
    chunks=[xyz,idx,uv,png]
    body=b"".join(chunks)
    views=[{"buffer":0,"byteOffset":sum(map(len,chunks[:i])),"byteLength":len(chunk)} for i,chunk in enumerate(chunks)]
    prim={"indices":1,"attributes":{"POSITION":0},"mode":4}
    d={"asset":{"version":"2.0"},"meshes":[{"primitives":[prim]}],"bufferViews":views,
       "buffers":[{"byteLength":len(body)}],"accessors":[
        {"bufferView":i,"componentType":ty,"count":3,"type":t} for i,ty,t in
        ((0,5126,"VEC3"),(1,5125,"SCALAR"),(2,5126,"VEC2"))]}
    if external:d["buffers"][0]["uri"]="payload.bin"
    if pbr:
        prim.update(material=0)
        prim["attributes"]["TEXCOORD_0"]=2
        d.update(materials=[{"pbrMetallicRoughness":{k:{"index":0} for k in
                      ("baseColorTexture","metallicRoughnessTexture")}}],
                 textures=[{"source":0}],images=[{"bufferView":3,"mimeType":"image/png"}])
    raw=json.dumps(d).encode();raw+=b" "*(-len(raw)%4)
    body+=bytes(-len(body)%4)
    return struct.pack("<4sIIII",b"glTF",2,28+len(raw)+len(body),len(raw),0x4e4f534a)+raw+struct.pack("<II",len(body),0x004e4942)+body


@pytest.mark.parametrize("mode",c.MODES)
def test_plan_no_credentials(mode,monkeypatch,capsys):
    monkeypatch.setattr(cli,"cli",lambda *_: pytest.fail("Modal called"))
    assert cli.main(["plan","--mode",mode])==0
    p=json.loads(capsys.readouterr().out)
    assert p["sources"]==c.plan(mode)["sources"] and p["compute_region"] is None and p["retries"]==0


def test_cpu_schema_contract_does_not_import_cuda():
    source = """
class LoadKandinsky3D:
    def define_schema(cls): return Schema(node_id="LoadKandinsky3D")
    def execute(cls, model, dino=""): raise RuntimeError("not executed")
class GenerateKandinsky3DMesh:
    def define_schema(cls): return Schema(node_id="GenerateKandinsky3DMesh")
    def execute(cls, pipeline, image, mask, seed, coarse_steps=0, detail_steps=0, target_faces=0):
        raise RuntimeError("not executed")
"""
    c.check_node_source(source)
    with pytest.raises(ValueError): c.check_node_source(source.replace("model, dino","wrong, dino"))


def test_weights():
    assert c.plan("both")["weights_bytes"]==45_135_985_945
    for spec in c.LOCK.values():
        assert len(spec["revision"])==40
        for f in spec["files"]:
            assert f["size"]>0 and len(f["digest"])==(64 if f["path"].endswith("safetensors") else 40)


@pytest.mark.parametrize("lfs",[False,True])
def test_file_integrity(tmp_path,lfs):
    f=tmp_path/"w"; f.write_bytes(b"abc")
    digest=hashlib.sha256(b"abc").hexdigest() if lfs else hashlib.sha1(b"blob 3\x00abc",usedforsecurity=False).hexdigest()
    meta={"size":3,"digest":digest}
    c.verify_file(f,meta)
    f.write_bytes(b"abd")
    with pytest.raises(ValueError): c.verify_file(f,meta)


def test_alpha_and_pbr():
    assert c.alpha_image(img()).mode=="RGBA"
    assert c.inspect_glb(triangle(pbr=True),pbr=True)["triangles"]==1
    for data in (img("RGB"),img(flat=True)):
        with pytest.raises(ValueError): c.alpha_image(data)


@pytest.mark.parametrize("data,pbr",[(triangle(),True),(triangle(index=100),False),
                                    (triangle(external=True),False),(triangle()[:-2],False)])
def test_bad_mesh(data,pbr):
    with pytest.raises((ValueError,KeyError)):c.inspect_glb(data,pbr=pbr)


def test_guard_before_modal(tmp_path,monkeypatch):
    monkeypatch.setattr(cli,"cli",lambda *_: pytest.fail("Modal called for invalid input"))
    f=tmp_path/"bad.png"; f.write_bytes(img(flat=True))
    with pytest.raises(ValueError):cli.main(["run","--profile","test","--image",str(f)])


def test_unaccepted_gpu_requires_explicit_candidate(tmp_path,monkeypatch):
    monkeypatch.setattr(cli,"cli",lambda *_: pytest.fail("Modal called without candidate gate"))
    f=tmp_path/"good.png"; f.write_bytes(img())
    with pytest.raises(SystemExit):
        cli.main(["run","--profile","test","--image",str(f)])


def test_error_cancels_and_checks_exact_app(tmp_path,monkeypatch):
    app=Mock(app_id="ap-owned")
    app.run.return_value=contextlib.nullcontext()
    fn=Mock()
    fn.spawn.return_value.object_id="fc-1"
    fn.spawn.return_value.get.side_effect=ValueError("fixture failure")
    release=Mock(return_value={"state":"stopped","owned_containers":0})
    monkeypatch.setattr(cli,"release",release)
    with pytest.raises(ValueError,match="fixture failure"):cli.bounded(app,fn,(),"main",1,tmp_path,"infer")
    fn.spawn.return_value.cancel.assert_called_once_with(terminate_containers=True)
    app.stop.assert_called_once()
    release.assert_called_once_with("ap-owned","main")
    assert json.loads((tmp_path/"infer-lifecycle.json").read_text())["release_verified"]


def test_release_requires_both_evidence(monkeypatch):
    seen=[]
    def fake(*args,**kw):
        seen.append(args)
        if "info" in args: return SimpleNamespace(stdout=json.dumps({"app_id":"ap-owned","lifecycle":{"state":"stopped"}}))
        if "list" in args: return SimpleNamespace(stdout="[]" if len(seen)>3 else '[{"app_id":"ap-owned","container_id":"ta-first"}]')
        return SimpleNamespace(stdout="")
    monkeypatch.setattr(cli,"cli",fake)
    monkeypatch.setattr(cli.time,"sleep",lambda _:None)
    assert cli.release("ap-owned","main")["owned_containers"]==0
    assert sum("list" in args for args in seen)==2
    assert ("container","stop","ta-first","--yes") in seen
    assert all("ap-owned" in args or args==("container","stop","ta-first","--yes") for args in seen)


def test_release_refuses_foreign_container(monkeypatch):
    seen=[]
    def fake(*args,**kw):
        seen.append(args)
        if "info" in args: return SimpleNamespace(stdout=json.dumps({"app_id":"ap-owned","lifecycle":{"state":"stopped"}}))
        if "list" in args: return SimpleNamespace(stdout='[{"app_id":"ap-other","container_id":"ta-other"}]')
        return SimpleNamespace(stdout="")
    monkeypatch.setattr(cli,"cli",fake)
    with pytest.raises(RuntimeError,match="unverified container ownership"):
        cli.release("ap-owned","main")
    assert not any(args[:2]==("container","stop") for args in seen)
