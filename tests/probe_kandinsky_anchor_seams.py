import numpy as np,json,hashlib
from pathlib import Path
import argparse
p=argparse.ArgumentParser(description="Measure approximate same-geometric-edge pairs on two immutable repaired atlases; no GPU.")
p.add_argument("--capture",type=Path,required=True)
p.add_argument("--residual",type=Path,required=True)
p.add_argument("--direct",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
args=p.parse_args()
src,dst=args.capture,args.residual
with np.load(src/'input.npz') as z:v=z['vertices'];f=z['faces'];uv=z['uv']
with np.load(src/'def.npz') as z:face_id=z['face_id'];valid=z['valid'];pos=z['position']
with np.load(src/'output.npz') as z:base=z['baked'];observed=z['observed']
with np.load(dst/'anchored-atlas.npz') as z:new=z['baked'];weight=z['weight']
# Exact source geometry edge identity (duplicated position indices from xatlas).
_,idx=np.unique(v,axis=0,return_inverse=True)
idx=idx.reshape(-1)
fids=np.tile(np.arange(len(f)),3)
a,b,c=np.concatenate([f[:,0],f[:,1],f[:,2]]),np.concatenate([f[:,1],f[:,2],f[:,0]]),np.concatenate([f[:,2],f[:,0],f[:,1]])
switch=idx[a]>idx[b]; aa=np.where(switch,b,a);bb=np.where(switch,a,b)
aa,bb=map(np.asarray,(aa,bb)); keys=np.stack((idx[aa],idx[bb]),-1)
order=np.lexsort((keys[:,1],keys[:,0]));k=keys[order]
start=np.r_[True,np.any(k[1:]!=k[:-1],axis=1)]
starts=np.flatnonzero(start);counts=np.diff(np.r_[starts,len(k)])
q=starts[counts==2]
i,j=order[q],order[q+1]
seam=(aa[i]!=aa[j])|(bb[i]!=bb[j]);i=i[seam];j=j[seam]
n=base.shape[0]
def uv_inner(e):
 mid=(uv[aa[e]]+uv[bb[e]])/2
 toward=uv[c[e]]-mid
 edge=uv[bb[e]]-uv[aa[e]]
 h=np.abs(edge[:,0]*toward[:,1]-edge[:,1]*toward[:,0])/np.maximum(np.linalg.norm(edge,axis=1),1e-10)
 t=1.25/n/np.maximum(h,1e-9)
 q=mid+t[:,None]*toward
 xx=np.clip(np.floor(q[:,0]*n).astype(int),0,n-1); yy=np.clip(np.floor((1-q[:,1])*n).astype(int),0,n-1)
 good=(h*n>3)&(face_id[yy,xx]==fids[e])&observed[yy,xx]&valid[yy,xx]
 return yy,xx,good
y1,x1,g1=uv_inner(i);y2,x2,g2=uv_inner(j)
close=np.linalg.norm(pos[y1,x1]-pos[y2,x2],axis=-1)<.006
mask=g1&g2&close
w1,w2=weight[y1,x1],weight[y2,x2]
b=np.linalg.norm((base[y1,x1,:3].astype(float)-base[y2,x2,:3].astype(float))/255.,axis=-1)
a=np.linalg.norm((new[y1,x1,:3].astype(float)-new[y2,x2,:3].astype(float))/255.,axis=-1)
def s(x):
 if not len(x):return {'count':0}
 return {'count':len(x),'median':float(np.median(x)), 'p95':float(np.percentile(x,95)), 'mean':float(np.mean(x))}
r={'geometric_shared_chart_edges':int(len(i)),'valid_inner_pair_close':int(mask.sum()),'note':'nearest interior texel pairs approximately 1.25 atlas px from each chart seam; both correspond to same geometry edge, not exact shared coordinates. Not universal seam proof.'}
for label,sel in [('both_high',mask&(w1>.7)&(w2>.7)),('one_transition',mask&(np.maximum(w1,w2)>0)&(np.minimum(w1,w2)<=.7)),('neither',mask&(w1==0)&(w2==0))]:
 r[label]={'before_rgb_L2':s(b[sel]),'after_rgb_L2':s(a[sel]),'weight_delta':s(np.abs(w1[sel]-w2[sel]))}
# Local Sobel-style scan where support fades; same-face only, no atlas chart crossing.
for axis in (0,1):
  a0,a1=np.moveaxis(base,axis,0)[:-1],np.moveaxis(base,axis,0)[1:]
  b0,b1=np.moveaxis(new,axis,0)[:-1],np.moveaxis(new,axis,0)[1:]
  w=np.moveaxis(weight,axis,0);fa=np.moveaxis(face_id,axis,0)
  keep=(fa[:-1]>=0)&(fa[:-1]==fa[1:])&(np.maximum(w[:-1],w[1:])>0)&(np.minimum(w[:-1],w[1:])<.15)
  r['same_face_transition_axis'+str(axis)]={'weight_delta':s(np.abs(w[:-1]-w[1:])[keep]),
       'before_rgb_L2':s(np.linalg.norm((a0[...,:3][keep].astype(float)-a1[...,:3][keep].astype(float))/255.,axis=-1)),
       'after_rgb_L2':s(np.linalg.norm((b0[...,:3][keep].astype(float)-b1[...,:3][keep].astype(float))/255.,axis=-1))}

with np.load(args.direct/'anchored-atlas.npz',allow_pickle=False) as zz:
 direct,weight_direct=zz['baked'],zz['weight']
d=np.linalg.norm((direct[y1,x1,:3].astype(float)-direct[y2,x2,:3].astype(float))/255.,axis=-1)
d1,d2=weight_direct[y1,x1],weight_direct[y2,x2]
common_high=mask&(w1>.7)&(w2>.7)&(d1>.7)&(d2>.7)
common_transition=mask&(np.maximum(w1,w2)>0)&(np.minimum(w1,w2)<=.7)&(np.maximum(d1,d2)>0)&(np.minimum(d1,d2)<=.7)
comparison={}
for label,sel in [('both_high_same_pairs',common_high),('transition_same_pairs',common_transition)]:
 comparison[label]={'baseline':s(b[sel]),'direct_appearance':s(d[sel]),'residual_sigma4':s(a[sel])}
args.out.write_text(json.dumps({'residual':r,'shared_pairs':comparison},indent=2));print(hashlib.sha256(args.out.read_bytes()).hexdigest())
