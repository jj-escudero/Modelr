"""Experimental rollback: undo a recorded repair on an unobserved, connected patch
only when it introduces an unexplained boundary that both the previous stage and
a second same-UV Paint estimate independently leave continuous. No donor colour is copied."""
from pathlib import Path
import numpy as np,json,argparse
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image
from material_vote import rgb
from confirmed_component import seam_pairs
def guard(job,base,alternate,previous,later,out):
 out.mkdir(exist_ok=False);idx=np.fromfile(job/'index.bin','i4');N=len(idx);tex=rgb(base);T=len(tex);cur=tex.reshape(-1,3)[idx]
 A,B,V=[rgb(f).reshape(-1,3)[idx] for f in (previous,later,alternate)]
 delta=B-A;mag=abs(delta).max(1);live=abs(cur-B).max(1)<5
 cov=np.fromfile(job/'coverage.bin','B')[idx]>0;pos=np.fromfile(job/'pos.bin','f').reshape(-1,3);nn=np.fromfile(job/'nrm.bin','f').reshape(-1,3)
 key=np.full((T,T),-1,'i4');key.flat[idx]=np.arange(N)
 sl,sr=seam_pairs(job/'mesh.tmesh',T,key);L=[];R=[]
 for l,r in [(key[:-1],key[1:]),(key[:,:-1],key[:,1:]),(sl,sr)]:
  ok=(l>=0)&(r>=0);l=l[ok];r=r[ok];ok=(((pos[l]-pos[r])**2).sum(1)<.009**2)&((nn[l]*nn[r]).sum(1)>.72)
  L.append(l[ok]);R.append(r[ok])
 l=np.concatenate(L);r=np.concatenate(R)
 # Preserve all observed points and all work since the evaluated stage.
 active=(~cov)&live&(mag>5);rows=np.flatnonzero(active)
 if not len(rows):Image.fromarray(tex.astype('B')).save(out/'albedo.png');(out/'informe.json').write_text('{"changed":0}');return
 lookup=np.full(N,-1,'i4');lookup[rows]=np.arange(len(rows))
 ok=active[l]&active[r];el=l[ok];er=r[ok];similar=(abs(delta[el]-delta[er]).max(1)<25)&(abs(B[el]-B[er]).max(1)<25)&(abs(A[el]-A[er]).max(1)<28)
 _,cc=connected_components(coo_matrix((np.ones(int(similar.sum()),'B'),(lookup[el[similar]],lookup[er[similar]])),shape=(len(rows),len(rows))).tocsr(),directed=False)
 labels=np.full(N,-1,'i4');labels[rows]=cc
 # Only count actual exterior edges into an unchanged neighbour, not an arbitrary cut of the clustering.
 interesting=labels[l]!=labels[r];el=l[interesting];er=r[interesting];inside=np.r_[el,er];outside=np.r_[er,el]
 good=(labels[inside]>=0)&(mag[outside]<6)&live[outside];q=inside[good];t=outside[good];lab=labels[q]
 a=abs(A[q]-A[t]).max(1);b=abs(B[q]-B[t]).max(1);v=abs(V[q]-V[t]).max(1)
 invented=(b>20)&(b>a+14)&(a<16)&(v<13)
 # A border that used to be strong, improves after native repair and is weak in the alternate
 # is evidence against wholesale rollback. Equally, protect a strong new accent supported by V.
 contrary=((a>b+12)&(v<b+6))|((v>20)&(b>a+10)&(abs(v-b)<12))
 counts=np.bincount(cc);freq=lambda m:np.bincount(lab,weights=m,minlength=len(counts));g=freq(invented);bad=freq(contrary);total=freq(np.ones(len(lab)))
 report=[];new=cur.copy()
 for tag in np.flatnonzero((counts>=12)&(total>=6)&(g>=5)&(g>=.18*total)&(bad<=.12*g)):
  rs=rows[cc==tag];test=(lab==tag)&invented
  # The numerical comparison is relative to that neighbour in the alternate; never assume equal exposure between generations.
  alt_pred=A[t[test]]+(V[q[test]]-V[t[test]])
  gain=np.median(abs(alt_pred-B[q[test]]).max(1)-abs(alt_pred-A[q[test]]).max(1))
  if gain<12:continue
  # If the patch has no nearby coverage at all, this remains a hypothesis, not a basis for a large overhaul.
  if len(rs)>4500 and not cov[t[test]].any():continue
  new[rs]=A[rs];report.append({'texels':len(rs),'boundary':int(total[tag]),'new_edges':int(g[tag]),'contrary':int(bad[tag]),'gain':round(float(gain),2)})
 tex.reshape(-1,3)[idx]=new;Image.fromarray(tex.round().clip(0,255).astype('B')).save(out/'albedo.png')
 (out/'informe.json').write_text(json.dumps({'changed':int((cur!=new).any(1).sum()),'patches':report},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['job','base','alternate','previous','later','out']:p.add_argument(k,type=Path)
 guard(**vars(p.parse_args()))
