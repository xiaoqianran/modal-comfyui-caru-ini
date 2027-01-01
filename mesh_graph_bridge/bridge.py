"""Opt-in worker-side mesh handoff. No CUDA, ComfyUI, numpy or Modal imports here.

A job owns the actual native objects; the graph sees opaque job-scoped handles.
The bridge never serializes a mesh, loads weights or changes model settings.
"""
from __future__ import annotations

from dataclasses import dataclass
from secrets import token_hex
from typing import Callable
from hashlib import sha256


GEOMETRY = "geometry"
OVOXEL = "ovoxel_pbr"
BAKED = "baked_pbr"
GLTF = "gltf+y_up+z_front"
NATIVE = "ovoxel_native"
LOCAL = "mesh-local"
METRIC = "verified-metre"


@dataclass(frozen=True)
class Asset:
    native: object
    kind: str
    frame: str
    backend: str
    units: str=LOCAL

    def __post_init__(self):
        if self.units not in (LOCAL,METRIC) or (self.frame==NATIVE and self.units!=LOCAL):
            raise ValueError("Unsupported mesh unit contract")
        if not self.backend or self.native is None:
            raise ValueError("Missing native mesh/adapter")
        if (self.kind,self.frame) not in ((GEOMETRY,GLTF),(OVOXEL,NATIVE),(BAKED,GLTF)):
            raise ValueError("Unsupported material/frame contract")
        vertices=self.native.vertices
        faces=self.native.faces
        if len(vertices.shape)!=2 or vertices.shape[1]!=3 or vertices.shape[0]<3:
            raise ValueError("Expected Nx3 vertices")
        if len(faces.shape)!=2 or faces.shape[1]!=3 or faces.shape[0]<1:
            raise ValueError("Expected indexed triangles")
        if self.kind==GEOMETRY and (hasattr(self.native,"layout") and hasattr(self.native,"attrs") or any(getattr(self.native,k,None) is not None for k in ("base_color","metallic_roughness"))):
            raise ValueError("Geometry handle cannot silently retain material")
        if self.kind==OVOXEL:
            if not all(hasattr(self.native,x) for x in ("attrs","coords","layout","voxel_size","origin")):
                raise ValueError("Native PBR voxels missing")
            expected={"base_color":slice(0,3),"metallic":slice(3,4),"roughness":slice(4,5),"alpha":slice(5,6)}
            if self.native.layout!=expected or self.native.attrs.shape[-1]!=6:
                raise ValueError("Unexpected native PBR layout")
        if self.kind==BAKED:
            if not all(getattr(self.native,x,None) is not None for x in ("uvs","base_color","metallic_roughness")):
                raise ValueError("Missing baked UV/PBR maps")


@dataclass(frozen=True)
class Handle:
    session: str
    serial: int
    kind: str
    frame: str
    units: str=LOCAL


class MeshJob:
    """Sequential, one-use payload handles; a failed stage invalidates only its job.

    Native stages are trusted callables supplied by an immutable worker recipe.
    No remote module names, path strings or arbitrary imports are accepted.
    """
    def __init__(self, reference: bytes, decode_reference: Callable[[bytes],object], *,
                 check: Callable[[Asset],None], max_meshes: int=4):
        if not isinstance(reference,bytes) or not 1<=len(reference)<=20*1024**2:
            raise ValueError("Reference must be bounded original image bytes")
        if not callable(check) or not callable(decode_reference) or not 1<=max_meshes<=16:
            raise ValueError("Native numerical gate required")
        self.reference_sha256=sha256(reference).hexdigest()
        self.reference=decode_reference(reference)
        if self.reference is None:raise ValueError("Missing decoded reference")
        self._check=check
        self._session=token_hex(16)
        self._entries={}
        self._serial=0
        self._closed=False
        self._max=max_meshes

    @property
    def closed(self):return self._closed

    def _open(self):
        if self._closed:raise RuntimeError("Mesh job closed")

    def close(self):
        self._entries.clear()
        self.reference=None
        self._closed=True

    def __enter__(self):
        self._open()
        return self

    def __exit__(self,*_):
        self.close()

    def _reference_copy(self):
        return self.reference.copy() if hasattr(self.reference,"copy") else self.reference

    def _put(self,asset):
        self._open()
        if not isinstance(asset,Asset):
            raise TypeError("Expected Asset")
        self._check(asset)
        if len(self._entries)>=self._max:raise RuntimeError("Mesh handle budget exceeded")
        self._serial+=1
        handle=Handle(self._session,self._serial,asset.kind,asset.frame,asset.units)
        self._entries[handle]=asset
        return handle

    def _get(self,handle,allowed):
        self._open()
        if not isinstance(handle,Handle) or handle.session!=self._session or handle not in self._entries:
            raise ValueError("Foreign, stale or consumed mesh handle")
        asset=self._entries[handle]
        if asset.kind not in allowed:raise ValueError("Wrong material type; use an explicit geometry conversion")
        return asset

    def mesh_input(self,asset):
        return self._put(asset)

    def generate(self,stage):
        self._open()
        try:
            return self._put(stage(self._reference_copy()))
        except BaseException:
            self.close();raise

    def _replace(self,handle,allowed,stage,output_kind):
        previous=self._get(handle,allowed)
        # Stage functions may mutate native objects. Never continue a failed job.
        try:
            output=stage(previous,self._reference_copy())
            if output.kind!=output_kind or output.units!=previous.units:
                raise ValueError("Stage output violates requested material state")
            del self._entries[handle]
            return self._put(output)
        except BaseException:
            self.close();raise

    def geometry_only(self,handle,convert):
        """Explicit and lossy material discard, never an implicit topology edit."""
        return self._replace(handle,(OVOXEL,BAKED),convert,GEOMETRY)

    def refine(self,handle,stage):
        return self._replace(handle,(GEOMETRY,),stage,GEOMETRY)

    def material(self,handle,stage):
        return self._replace(handle,(GEOMETRY,),stage,BAKED)

    def mesh_output(self,handle,export):
        """Only terminal export is allowed. The pinned native exporter runs in its worker."""
        asset=self._get(handle,(GEOMETRY,OVOXEL,BAKED))
        try:
            result=export(asset)
            del self._entries[handle]
            return result
        except BaseException:
            self.close();raise
