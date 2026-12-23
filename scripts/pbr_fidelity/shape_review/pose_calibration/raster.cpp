#include <algorithm>
#include <cmath>
#include <cstdint>
// Orthographic pixel-centre raster in the native camera's local frame.
// Camera-space +z points to the viewer. Barycentrics refer to original face order.
extern "C" int render_ortho(const double *v,int nv,const int32_t *faces,int nf,
  int res,int32_t *owner,float *depth,float *ba) {
 if(nv<3||nf<1||res<2)return 0;
 std::fill_n(owner,res*res,-1); std::fill_n(depth,res*res,-1.e8f);
 std::fill_n(ba,2*res*res,0.f);
 for(int i=0;i<nf;i++){
  const int a=faces[3*i],b=faces[3*i+1],c=faces[3*i+2];
  if(a<0||b<0||c<0||a>=nv||b>=nv||c>=nv)return 0;
  auto A=v+3*a,B=v+3*b,C=v+3*c;
  double x=B[0]-A[0],y=B[1]-A[1],u=C[0]-A[0],w=C[1]-A[1],det=x*w-y*u;
  if(std::abs(det)<1.e-12)continue;
  int L=std::max(0,(int)std::ceil(std::min({A[0],B[0],C[0]})-1.e-7)),H=std::min(res-1,(int)std::floor(std::max({A[0],B[0],C[0]})+1.e-7));
  int U=std::max(0,(int)std::ceil(std::min({A[1],B[1],C[1]})-1.e-7)),D=std::min(res-1,(int)std::floor(std::max({A[1],B[1],C[1]})+1.e-7));
  for(int j=U;j<=D;j++)for(int k=L;k<=H;k++){
   double X=k-A[0],Y=j-A[1],s=(X*w-Y*u)/det,t=(x*Y-y*X)/det;
   if(s< -1.e-7||t< -1.e-7||s+t>1.0000001)continue;
   float z=A[2]+s*(B[2]-A[2])+t*(C[2]-A[2]);int id=j*res+k;
   if(z>depth[id]){depth[id]=z;owner[id]=i;ba[2*id]=s;ba[2*id+1]=t;}
  }
 }
 return 1;
}
