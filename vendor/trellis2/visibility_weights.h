#pragma once
// Experimental shape-guided weighting. Uses only the normalized input surface and view directions.
// No image projection, recoloring, UV/geometry editing, new neural model or per-asset tuning.
#include "tri_bvh.h"
#include "shape_encoder.h"
#include "mesh_io.h"
#include "multiview.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <cstdio>

namespace step2 {
using P3=std::array<float,3>;
inline P3 minus(const P3&a,const P3&b){return{a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
inline P3 cross(const P3&a,const P3&b){return{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
inline float dot(const P3&a,const P3&b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
inline P3 vert(const trellis::Mesh&m,int f,int j){int i=m.faces[3*f+j];return{m.verts[3*i],m.verts[3*i+1],m.verts[3*i+2]};}
struct Ray { const trellis::Mesh* mesh; P3 p,d; int source_face; bool hit=false; };
inline bool ray_visit(void* data,int32_t f) {
 auto& r=*static_cast<Ray*>(data);if(f==r.source_face)return true;
 P3 a=vert(*r.mesh,f,0),e1=minus(vert(*r.mesh,f,1),a),e2=minus(vert(*r.mesh,f,2),a);
 P3 h=cross(r.d,e2);float det=dot(e1,h);
 if(std::abs(det)<1e-10f)return true;
 P3 s=minus(r.p,a);float u=dot(s,h)/det;if(u< -1e-5f||u>1.00001f)return true;
 P3 q=cross(s,e1);float v=dot(r.d,q)/det;if(v< -1e-5f||u+v>1.00001f)return true;
 float t=dot(e2,q)/det;
 if(t>2e-5f&&t<2.0f){r.hit=true;return false;}return true;
}
inline bool visible(const trellis::TriBvh& bvh,const trellis::Mesh& mesh,int f,P3 p,const P3& d) {
 P3 lo,hi;
 for(int k=0;k<3;++k){float e=p[k]+2*d[k];lo[k]=std::min(p[k],e)-1e-6f;hi[k]=std::max(p[k],e)+1e-6f;}
 Ray r{&mesh,p,d,f};bvh.visit_overlapping(lo.data(),hi.data(),ray_visit,&r);return !r.hit;
}
inline std::vector<float> visible_weights(const trellis::Mesh&mesh,const trellis::ShapeLatent& enc,
   const std::vector<trellis::ViewSpec>& views,const trellis::BlendParams& blend,
   const std::vector<float>& radial) {
 const int res=enc.grid*16,g=enc.grid,V=(int)views.size(),N=(int)enc.coords.size();
 if(N<=0 || V<=1 || radial.size()!=size_t(V)*N)throw std::runtime_error("invalid visibility inputs");
 // Accumulate occupied fine voxel locations into eight octants of each token; 
 // use each octant's mean and full voxel count, not the center of the object's bbox.
 struct Acc { double x=0,y=0,z=0;int n=0; };
 std::vector<std::array<Acc,8>> oct(N);std::vector<int> lut(size_t(g)*g*g,-1);
 auto key=[&](int x,int y,int z){return (size_t(x)*g+y)*g+z;};
 for(int n=0;n<N;++n){const auto& c=enc.coords[n];lut.at(key(c[0],c[1],c[2]))=n;}
 for(const auto& c:enc.fine_coords){
  int token=lut.at(key(c[0]/16,c[1]/16,c[2]/16));
  if(token<0)throw std::runtime_error("fine coordinate without latent parent");
  int o=(c[0]%16>=8?1:0)+(c[1]%16>=8?2:0)+(c[2]%16>=8?4:0);
  auto&a=oct[token][o];a.x+=c[0]+.5;a.y+=c[1]+.5;a.z+=c[2]+.5;++a.n;
 }
 const auto bvh=trellis::TriBvh::build(mesh.verts.data(),mesh.V(),mesh.faces.data(),mesh.F());
 std::vector<P3> directions;for(const auto&v:views) directions.push_back(trellis::view_dir_grid(v.az_deg,v.el_deg,blend));
 std::vector<float> result=radial;
 size_t fallback=0;double before=0,after=0,weight=0;std::vector<double> scores(V);
 for(int n=0;n<N;++n){
  std::fill(scores.begin(),scores.end(),0.);double mass=0;std::vector<double> seen(V);
  for(const auto&a:oct[n]){
   if(!a.n)continue;
   P3 p{float(a.x/a.n/res-.5),float(a.y/a.n/res-.5),float(a.z/a.n/res-.5)};
   auto h=bvh.closest(p.data());if(h.face<0)continue;
   P3 q{h.point[0],h.point[1],h.point[2]};auto normal=cross(minus(vert(mesh,h.face,1),vert(mesh,h.face,0)),minus(vert(mesh,h.face,2),vert(mesh,h.face,0)));
   float len=std::sqrt(dot(normal,normal));if(len<1e-10f)continue;
   mass+=a.n;
   for(int v=0;v<V;++v){
    float facing=dot(normal,directions[v])/len;
    if(facing<=0.01f || !visible(bvh,mesh,h.face,q,directions[v]))continue;
    scores[v]+=a.n*facing;seen[v]+=a.n;
   }
  }
  double sum=0;for(auto x:scores)sum+=x;
  if(sum>0){
   // Fixed 10% original prior for continuous soft blend; no hard material boundaries.
   for(int v=0;v<V;++v)result[size_t(v)*N+n]=.1f*radial[size_t(v)*N+n]+.9f*float(scores[v]/sum);
  }else ++fallback;
  for(int v=0;v<V;++v){before+=radial[size_t(v)*N+n]*seen[v];after+=result[size_t(v)*N+n]*seen[v];}
  weight+=mass;
 }
 printf("      [STEP2] visibility prior: %zu/%d tokens fallback (no facing visible surface); weighted visible mass %.3f -> %.3f\n",fallback,N,weight?before/weight:0.,weight?after/weight:0.);
 return result;
}
}
