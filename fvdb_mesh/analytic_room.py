"""Owned, reproducible static indoor RGB sequence with known geometry; no external media."""
from pathlib import Path
import numpy as np
from PIL import Image


def render(folder: Path, n=16, size=512):
    folder.mkdir(parents=True, exist_ok=False)
    v,u = np.indices((size,size))
    f = .9*size
    rays = np.stack(((u-(size-1)/2)/f,(v-(size-1)/2)/f,np.ones_like(v)),axis=-1)
    boxes = [
        ([-4,-3,8],[4,3,8.25],[181,178,163]), ([-4,1.2,.4],[4,1.4,9],[143,106,75]),
        ([-4,-3,.4],[-3.8,2,9],[121,145,165]),([3.8,-3,.4],[4,2,9],[150,105,103]),
        ([-1.9,-.2,4.9],[-.8,1.2,6.1],[63,134,155]), ([.15,-.55,6],[1.6,1.2,7.3],[190,119,63]),
        ([-.5,.42,3.8],[.3,1.2,4.6],[157,106,138]), ([1.6,.15,4.8],[2.65,1.2,5.8],[110,147,79]),
    ]
    depths=[]
    for i in range(n):
        t=i/(n-1)
        origin=np.array([-.68+1.36*t, -.12*np.sin(t*np.pi),.11*np.sin(2*np.pi*t)])
        nearest=np.full((size,size),np.inf)
        rgb=np.full((size,size,3),[176,171,159],dtype=np.uint8)
        for b,(lo,hi,color) in enumerate(boxes):
            a=(np.array(lo)-origin)/rays; c=(np.array(hi)-origin)/rays
            entry=np.minimum(a,c).max(-1); exit=np.maximum(a,c).min(-1)
            ok=(entry>0)&(entry<nearest)&(exit>=entry)
            if not ok.any(): continue
            xyz=origin + rays[ok]*entry[ok,None]
            tile=np.floor(xyz*6).astype(int).sum(1)%2
            tex=0.83+0.15*tile+0.12*np.sin(xyz @ [13+b, 21-b, 11+b])
            rgb[ok]=(np.array(color)*tex[:,None]).clip(0,255).astype(np.uint8)
            nearest[ok]=entry[ok]
        Image.fromarray(rgb).save(folder/f"{i:06d}.png")
        depths.append(np.where(np.isfinite(nearest),nearest,0).astype(np.float32))
    return np.stack(depths)


def depth_error(scene, truth):
    # Compare a global scale fitted only to frame zero against independent renderer Z
    # on later frames. These views were input to the network, not held-out RGB views.
    pred=scene["depth"]; valid=scene["valid"] & (pred>0)
    if pred.shape != truth.shape:
        return {"comparable":False, "reason":"processed pixel grid differs; do not silently resize ground truth"}
    valid &= truth>0
    scale=float(np.median(truth[0][valid[0]] / pred[0][valid[0]]))
    err=np.abs(pred[1:]*scale-truth[1:])/np.maximum(truth[1:],1e-8)
    return {"comparable":True,"unknown_global_scale_fit_first_view":scale,
            "median_abs_rel_later_views":float(np.median(err[valid[1:]])),
            "valid_fraction":float(valid.mean())}
