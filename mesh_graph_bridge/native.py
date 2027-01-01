"""Thin, optional adapters for pinned native workers; never imports GPU dependencies at module import.

Source pinning and model loading remain the responsibility of the existing native recipes.
No runtime benchmark is asserted by these CPU-exercisable entrypoints.
"""
from .bridge import Asset,GEOMETRY,OVOXEL,BAKED,GLTF,NATIVE


def make_wangp_mesh(vertices,faces,mesh_type=None):
    """The WanGP Mesh contract is float32 vertices and int64 face indices.
    O-Voxel faces are int32. Convert dtype on the already selected device,
    not by silently moving through CPU or changing the index order.
    """
    if not hasattr(vertices,"device") or not hasattr(faces,"device") or vertices.device!=faces.device:
        raise ValueError("Explicit device-resident tensor converter required")
    if mesh_type is None:
        from shared.mesh3d import Mesh
        mesh_type=Mesh
    return mesh_type(vertices.float(),faces.long())


def canonical_geometry(verts,faces,make_mesh,*,source_frame):
    """GLTF coordinates: +Y up, +Z front, original scale; O-Voxel export rotates x,z,-y.

    The native PBR attrs/coords must stay in their source coordinate frame. This function
    explicitly discards material; faces are preserved and no texturing data is inherited.
    Torch input remains on its original device; numpy input remains numpy.
    """
    if source_frame==NATIVE:
        # Out-of-place rotation (determinant +1); no winding reversal.
        vertices=verts[:,[0,2,1]]
        vertices=vertices.clone() if hasattr(vertices,"clone") else vertices.copy()
        vertices[:,2]*=-1
    elif source_frame==GLTF:
        vertices=verts
    else:
        raise ValueError("Unknown source axis contract")
    return make_mesh(vertices,faces)


def discard_material(asset,reference,make_mesh):
    geometry=canonical_geometry(asset.native.vertices,asset.native.faces,make_mesh,source_frame=asset.frame)
    return Asset(geometry,GEOMETRY,GLTF,asset.backend,asset.units)


def trellis_native(pipe,image,*,dino_rights_verified=False,seed=42,profile="native",max_tokens=98304):
    """Original BF16/FP16 checkpoint pipeline; no Fast approximations besides explicit Sage."""
    if dino_rights_verified is not True:raise PermissionError("Verified official DINOv3 rights required")
    if profile not in ("native","sage") or type(seed)is not int or type(max_tokens)is not int or max_tokens!=98304:
        raise ValueError("Use the validated original 1536/98304-token profile")
    pipe.configure_profile(profile,pipeline_type="1536_cascade")
    if pipe.enable_faster or pipe.low_vram:
        raise RuntimeError("Unexpected cache acceleration/offload")
    for stage in ("sparse_structure","shape_slat","tex_slat"):
        if getattr(pipe,stage+"_sampler_params")["steps"]!=12:
            raise RuntimeError("Native sampler settings changed")
    meshes,latents=pipe.run(image,seed=seed,pipeline_type="1536_cascade",
                           max_num_tokens=max_tokens,return_latent=True)
    if int(latents[2])!=1536 or len(meshes)!=1:
        raise RuntimeError("Unexpected resolution fallback/batch")
    return Asset(meshes[0],OVOXEL,NATIVE,"trellis2-"+profile)


def trellis_geometry(pipe,image,make_mesh,seed_state,empty_cache,*,dino_rights_verified=False,seed=42,profile="native"):
    """Use the pinned 1536 cascade's existing sparse/shape/decoder methods, skip texture flow.

    Caller supplies actual torch.manual_seed and torch.cuda.empty_cache. Shape-only path needs real GPU parity gate;
    weight loading is still the original pinned recipe (do not claim fewer weights).
    """
    if dino_rights_verified is not True:raise PermissionError("Verified official DINOv3 rights required")
    if profile not in ("native","sage") or type(seed)is not int:
        raise ValueError("Bad attention/seed")
    pipe.configure_profile(profile,pipeline_type="1536_cascade")
    if pipe.enable_faster or pipe.low_vram:
        raise RuntimeError("Unexpected cache acceleration/offload")
    for stage in ("sparse_structure","shape_slat"):
        if getattr(pipe,stage+"_sampler_params")["steps"]!=12:
            raise RuntimeError("Native sampler settings changed")
    image=pipe.preprocess_image(image)
    seed_state(seed)
    cond_512=pipe.get_cond([image],512)
    cond_1024=pipe.get_cond([image],1024)
    if hasattr(pipe.shape_slat_sampler,"set_coords_scores"):
        pipe.shape_slat_sampler.set_coords_scores(None)
    coords,_=pipe.sample_sparse_structure(cond_512,32,1,{},collect_scores=pipe.enable_voxel_visualization)
    shape,res=pipe.sample_shape_slat_cascade(cond_512,cond_1024,
        pipe.models["shape_slat_flow_model_512"],pipe.models["shape_slat_flow_model_1024"],
        512,1536,coords,{},98304)
    if int(res)!=1536:raise RuntimeError("Geometry resolution fallback")
    empty_cache()
    meshes,_=pipe.decode_shape_slat(shape,res)
    if len(meshes)!=1:raise RuntimeError("Expected one mesh")
    meshes[0].fill_holes()
    mesh=canonical_geometry(meshes[0].vertices,meshes[0].faces,make_mesh,source_frame=NATIVE)
    return Asset(mesh,GEOMETRY,GLTF,"trellis2-"+profile)


def blip_native(pipe,generate,decode,make_mesh,*,views,text=None,resolution=1024,material="pbr",seed=42,private_research=False,dino_rights_verified=False):
    """BLIP's validated adapter functions generate(pipe, text, views, ...) and decode(...).

    'views' is the original verified image path sequence in the native worker.
    Caller checks licensing/weights before model construction.
    """
    if private_research is not True or dino_rights_verified is not True:
        raise PermissionError("BLIP-3D is private noncommercial research only; verify official DINOv3 rights")
    if resolution not in (512,1024) or material not in ("geometry","pbr"):
        raise ValueError("Unsupported BLIP profile")
    lat=generate(pipe,text,views,resolution,material,seed)
    if lat.info.get("empty") or int(lat.resolution)!=resolution:
        raise RuntimeError("BLIP empty or resolution fallback")
    result=decode(pipe.dec.shape,pipe.dec.tex if material=="pbr" else None,lat)
    if lat.info.get("fill_holes_failed"):
        raise RuntimeError("Native fill-holes failed")
    if material=="pbr":
        return Asset(result,OVOXEL,NATIVE,"blip3d")
    return Asset(canonical_geometry(result.vertices,result.faces,make_mesh,source_frame=NATIVE),
                 GEOMETRY,GLTF,"blip3d")


def hi3d_stage(asset,image,*,model,refine,seed=42,license_reviewed=False):
    """Call existing worker.hi3d_refine(model, mesh, image, seed); no disk handoff.
    Native refiner returns input-frame WanGP Mesh; numerical/frame gates are external.
    """
    if license_reviewed is not True:raise PermissionError("Verify Hi3D Open License and WanGP terms")
    if asset.kind!=GEOMETRY or asset.frame!=GLTF:
        raise ValueError("Hi3D requires canonical geometry")
    output=refine(model,asset.native,image,seed)
    return Asset(output,GEOMETRY,GLTF,"hi3d",asset.units)


def ultrashape_stage(asset,image,*,files,refine,gpu,seed=42,to_trimesh,license_reviewed=False,verified_compute_region=None):
    """Existing worker.ultrashape(...) expects CPU trimesh, returns trimesh.
    Explicit CPU conversion: not GPU-resident, but no GLB/PLY write/read.
    """
    if license_reviewed is not True or verified_compute_region!="us":
        raise PermissionError("Verify UltraShape license and current US-only deployment profile")
    if asset.kind!=GEOMETRY or asset.frame!=GLTF:
        raise ValueError("UltraShape requires canonical geometry")
    result,_,frame=refine(image,to_trimesh(asset.native),files,seed,gpu)
    if frame.get("units")!="input" or frame.get("axis_permutation")!=[0,1,2]:
        raise RuntimeError("Unexpected UltraShape frame contract")
    return Asset(result,GEOMETRY,GLTF,"ultrashape",asset.units)


def supra_stage(asset,image,*,texturer,to_wangp,seed=42,license_reviewed=False):
    """WanGP's pinned SUPRA callable; only geometry, explicit converter, 4K.
    Reuse original image and don't copy prior textures after topology changes.
    """
    if license_reviewed is not True:raise PermissionError("Verify SUPRA and WanGP model terms")
    if asset.kind!=GEOMETRY or asset.frame!=GLTF:
        raise ValueError("SUPRA needs canonical geometry")
    result=texturer.texture(to_wangp(asset.native),"supratex",reference_image=image,
                            texture_size=4096,max_faces=0,seed=seed)
    return Asset(result,BAKED,GLTF,"supra",asset.units)
