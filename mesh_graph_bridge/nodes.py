"""A one-job worker port and ComfyUI node-factory seam.

This module has no imported ComfyUI or model dependencies and is NOT auto-registered.
A deployment must supply verified native stage callables and an authorized token store.
"""
from dataclasses import asdict
from threading import RLock
import re

from .bridge import MeshJob,Handle,GEOMETRY,OVOXEL,BAKED,GLTF,NATIVE,LOCAL,METRIC


def token(value):
    if not isinstance(value,str) or re.fullmatch("[0-9a-f]{32}",value) is None:
        raise ValueError("Expected a prepared job-scoped opaque token, not a path")
    return value


def wire_handle(h):
    return asdict(h)


def from_wire(value):
    if not isinstance(value,dict) or set(value)!={"session","serial","kind","frame","units"}:
        raise ValueError("Invalid mesh wire handle")
    token(value["session"])
    if value["units"] not in (LOCAL,METRIC) or (value["frame"]==NATIVE and value["units"]!=LOCAL) or type(value["serial"]) is not int or value["serial"]<=0 or (value["kind"],value["frame"]) not in (
            (GEOMETRY,GLTF),(OVOXEL,NATIVE),(BAKED,GLTF)):
        raise ValueError("Invalid mesh wire identity")
    return Handle(**value)


class WorkerPort:
    """Promise one active graph job per loaded native model session.

    Token lookups must verify ownership and exact input hashes outside this bridge.
    export_verified must perform final artifact validation and return approved output identifier.
    """
    def __init__(self,*,reference_bytes,decode_reference,validate,load_geometry,generate,refine,
                 strip_material,texture,export_verified):
        self._lookup=reference_bytes
        self._decode=decode_reference
        self._check=validate
        self._loader=load_geometry
        self._generators=dict(generate)
        self._refiners=dict(refine)
        self._strip=strip_material
        self._texture=texture
        self._export=export_verified
        self._lock=RLock()
        self._job=None

    @property
    def generators(self):return tuple(sorted(self._generators))
    @property
    def refiners(self):return tuple(sorted(self._refiners))

    def _start(self,reference_token):
        if self._job is not None:raise RuntimeError("Worker already owns an active graph")
        self._job=MeshJob(self._lookup(token(reference_token)),self._decode,check=self._check)
        return self._job

    def close(self):
        with self._lock:
            if self._job:self._job.close()
            self._job=None

    def source(self,reference_token,mesh_token):
        with self._lock:
            job=self._start(reference_token)
            try:
                return wire_handle(job.mesh_input(self._loader(token(mesh_token))))
            except BaseException:self.close();raise

    def generate(self,reference_token,backend):
        with self._lock:
            if backend not in self._generators:raise ValueError("Generator not in verified lane")
            job=self._start(reference_token)
            try:return wire_handle(job.generate(self._generators[backend]))
            except BaseException:self.close();raise

    def _stage(self,op,handle,stage):
        if self._job is None:raise RuntimeError("No active graph job")
        job=self._job
        h=from_wire(handle)
        try:return getattr(job,op)(h,stage)
        except BaseException:
            # Invalid foreign handles must not cancel separate jobs. Native-stage errors close
            # their own payload registry in MeshJob._replace/mesh_output.
            if job.closed:self.close()
            raise

    def geometry_only(self,handle):
        with self._lock:return wire_handle(self._stage("geometry_only",handle,self._strip))

    def refine(self,handle,backend):
        with self._lock:
            if backend not in self._refiners:raise ValueError("Refiner not in verified lane")
            return wire_handle(self._stage("refine",handle,self._refiners[backend]))

    def material(self,handle):
        with self._lock:return wire_handle(self._stage("material",handle,self._texture))

    def output(self,handle):
        with self._lock:
            result=self._stage("mesh_output",handle,self._export)
            self.close()
            if not isinstance(result,str) or not result:raise RuntimeError("Missing verified output identifier")
            return result


def build_nodes(port):
    """Bind Comfy V1 node classes to a trusted port or socket proxy.

    A real runner imports/exports this mapping only after building its native profile.
    No GPU model objects in Comfy's graph cache; handles are deliberately non-cacheable.
    """
    generators=tuple(port.generators)
    refiners=tuple(port.refiners)

    class Stateful:
        CATEGORY="Caru3D/experimental"
        FUNCTION="execute"
        RETURN_TYPES=("CARU_MESH_HANDLE",)
        @classmethod
        def IS_CHANGED(cls,**kwargs):
            # ComfyUI must not reuse a consumed handle on the next queue.
            return float("nan")

    class MeshInput(Stateful):
        @classmethod
        def INPUT_TYPES(cls):
            return {"required":{"reference":("STRING",),"mesh":("STRING",)}}
        def execute(self,reference,mesh):
            return (port.source(token(reference),token(mesh)),)

    class Generate(Stateful):
        @classmethod
        def INPUT_TYPES(cls):
            return {"required":{"reference":("STRING",),"backend":(list(generators),)}}
        def execute(self,reference,backend):
            if backend not in generators:raise ValueError("Generator not enabled")
            return (port.generate(token(reference),backend),)

    class GeometryOnly(Stateful):
        @classmethod
        def INPUT_TYPES(cls):return {"required":{"mesh":("CARU_MESH_HANDLE",)}}
        def execute(self,mesh):
            from_wire(mesh)
            return (port.geometry_only(mesh),)

    class Refine(Stateful):
        @classmethod
        def INPUT_TYPES(cls):
            return {"required":{"mesh":("CARU_MESH_HANDLE",),"backend":(list(refiners),)}}
        def execute(self,mesh,backend):
            from_wire(mesh)
            if backend not in refiners:raise ValueError("Refiner not enabled")
            return (port.refine(mesh,backend),)

    class Material(Stateful):
        @classmethod
        def INPUT_TYPES(cls):return {"required":{"mesh":("CARU_MESH_HANDLE",)}}
        def execute(self,mesh):
            from_wire(mesh)
            return (port.material(mesh),)

    class MeshOutput(Stateful):
        RETURN_TYPES=("STRING",)
        OUTPUT_NODE=True
        @classmethod
        def INPUT_TYPES(cls):return {"required":{"mesh":("CARU_MESH_HANDLE",)}}
        def execute(self,mesh):
            from_wire(mesh)
            return (port.output(mesh),)

    mapping={"CaruBridgeMeshInput":MeshInput,"CaruBridgeGeometryOnly":GeometryOnly,
             "CaruBridgeMaterial":Material,"CaruBridgeMeshOutput":MeshOutput}
    if generators:mapping["CaruBridgeGenerate"]=Generate
    if refiners:mapping["CaruBridgeRefine"]=Refine
    return mapping
