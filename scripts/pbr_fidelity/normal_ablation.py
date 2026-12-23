"""Controlled smooth-normal comparison; never infer equivalence from vertex count.
Accepts a single indexed primitive and refuses ambiguous normal correspondences."""
from pathlib import Path
import numpy as np,json,struct,argparse
from PIL import Image,ImageDraw
from material_vote import rgb
from oblique import raster,render
def read(p):
 b=p.read_bytes();assert b[:4]==b'glTF';n=struct.unpack_from('<I',b,12)[0];doc=json.loads(b[20:20+n]);buf=b[28+n:]
 assert len(doc['meshes'])==1 and len(doc['meshes'][0]['primitives'])==1
 prim=doc['meshes'][0]['primitives'][0];assert prim.get('mode',4)==4
 def get(i):
  a=doc['accessors'][i];v=doc['bufferViews'][a['bufferView']];assert 'sparse' not in a and 'byteStride' not in v and not v.get('buffer',0)
  t={5126:'<f4',5125:'<u4',5123:'<u2'}[a['componentType']];dim={'SCALAR':1,'VEC3':3,'VEC2':2}[a['type']]
  return np.frombuffer(buf,t,count=a['count']*dim,offset=v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,dim)
 arr={k:get(i) for k,i in prim['attributes'].items()};return arr,get(prim['indices']).reshape(-1,3)
def main(flat,painted,job,albedo,finish,out):
 out.mkdir(exist_ok=False);a,fa=read(flat);b,fb=read(painted)
 ua,ia=np.unique(a['POSITION'],axis=0,return_inverse=True);ub,ib=np.unique(b['POSITION'],axis=0,return_inverse=True);assert np.array_equal(ua,ub)
 def canonical(f):return sorted(tuple(np.roll(tri,-np.argmin(tri))) for tri in f)
 assert canonical(ia[fa])==canonical(ib[fb]);face_map={}
 for tri,ids in zip(fa,ia[fa]):
  start=-np.argmin(ids);key=tuple(np.roll(ids,start));assert key not in face_map
  face_map[key]=a['NORMAL'][np.roll(tri,start)]
 corner=np.stack([np.roll(face_map[tuple(np.roll(ids,-np.argmin(ids)))],np.argmin(ids),axis=0) for ids in ib[fb]])
 raw=np.fromfile(job/'mesh.tmesh','<u4');nv,nf=map(int,raw[:2]);nrm=raw[2+nv*3:2+nv*6].view('<f4').reshape(-1,3);v=raw[2:2+nv*3].view('<f4').reshape(-1,3)
 assert np.array_equal(v,b['POSITION']) and np.array_equal(nrm,b['NORMAL']) and np.array_equal(raw[2+nv*8:].reshape(-1,3),fb)
 n=corner.reshape(-1,3);old=nrm[fb].reshape(-1,3);delta=np.rad2deg(np.arccos(np.clip((n*old).sum(1)/np.maximum(np.linalg.norm(n,axis=1)*np.linalg.norm(old,axis=1),1e-8),-1,1)))
 uv=b['TEXCOORD_0'];assert np.array_equal(uv,raw[2+nv*6:2+nv*8].view('<f4').reshape(-1,2))
 mem=np.concatenate([np.array([3*nf,nf],'<u4'),v[fb].ravel().view('<u4'),n.ravel().view('<u4'),uv[fb].ravel().view('<u4'),np.arange(3*nf,dtype='<u4')]);mem.tofile(out/'solo-normales.tmesh')
 tex=rgb(albedo);mr=rgb(finish);sheet=Image.new('RGB',(3*400,3*413),'white');draw=ImageDraw.Draw(sheet);summary={}
 for j,az in enumerate([160,180,200]):
  cam=raster(job/'mesh.tmesh',0,az,600);other=raster(out/'solo-normales.tmesh',0,az,600)
  assert np.array_equal(cam[0][:,:,:2],other[0][:,:,:2]) and np.array_equal(cam[1],other[1])
  ims=[render(*cam,tex),render(*cam,tex,mr),render(*other,tex,mr)]
  d=abs(np.array(ims[1]).astype('i2')-np.array(ims[2])).max(2);ys,xs=np.where(cam[1]);roi=cam[1]&(np.indices(d.shape)[0]>ys.min()+.72*(ys.max()-ys.min()))
  if roi.any():summary[str(az)]={'leg_pixels':int(roi.sum()),'mean_max_channel_change':round(float(d[roi].mean()),2),'fraction_gt_8':round(float((d[roi]>8).mean()),3)}
  for i,im in enumerate(ims):
   sheet.paste(im.crop((100,135,500,535)),(400*j,413*i));draw.text((400*j+4,413*i+400),['Albedo sin luz','PBR: normales de la malla pintada','Mismo PBR: normales de la malla sin pintar'][i]+f' / {az}',fill='black')
 sheet.save(out/'comparativa.jpg');(out/'informe.json').write_text(json.dumps({'normal_change_degrees_percentiles':np.percentile(delta,[50,90,99,100]).tolist(),'views':summary},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['flat','painted','job','albedo','finish','out']:p.add_argument(k,type=Path)
 main(**vars(p.parse_args()))
