#include "uv_bake.h"
#include "tri_bvh.h"
#include "mesh_io.h"
#include "cgltf.h"
#include "stb_image_write.h"
#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
namespace trellis { PresetUvBakeStats bake_preset_uv_audited(BakedMesh&, const VoxelPbr&, const std::string&); }
using namespace trellis;
static void req(bool ok, const char* m){if(!ok) throw std::runtime_error(m);}
template<class T> void read(std::ifstream& f, std::vector<T>& v,size_t n){v.resize(n);f.read(reinterpret_cast<char*>(v.data()),sizeof(T)*n);req(bool(f),"truncated dump");}
template<class T> void write(const std::string& p,const std::vector<T>& v){std::ofstream f(p,std::ios::binary);f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));req(bool(f),"write error");}
using P=std::array<float,3>;
using Tri=std::array<P,3>;
static P point(const std::vector<float>&v,int i){return {v[i*3],v[i*3+1],v[i*3+2]};}
static std::multiset<Tri> triangles(const Mesh& m){std::multiset<Tri> s; for(size_t i=0;i<m.faces.size();i+=3){Tri a={point(m.verts,m.faces[i]),point(m.verts,m.faces[i+1]),point(m.verts,m.faces[i+2])};std::sort(a.begin(),a.end());s.insert(a);}return s;}
int main(int argc,char**argv){try{
 req(argc==6,"usage: preset-baker source_shape.glb approved.glb field.post T out-prefix");
 std::string prefix=argv[5],err;
 Mesh original,target; MeshNorm a,b;
 req(load_mesh(argv[1],original,err),err.c_str());req(load_mesh(argv[2],target,err),err.c_str());
 req(triangles(original)==triangles(target),"Paint has no exact corner-to-corner Shape match");
 req(normalize_mesh_trellis(original,a),"invalid shape");req(normalize_mesh_trellis(target,b),"invalid target");
 req(a.scale==b.scale && std::equal(a.center,a.center+3,b.center),"target norm differs from original");
 req(triangles(original)==triangles(target),"triangles differ after native normalization");
 std::ifstream f(argv[3],std::ios::binary);req(bool(f),"field open failed");std::vector<int32_t> h;read(f,h,4);
 const int V=h[0],F=h[1],N=h[2],res=h[3];req(V>0&&F>0&&N>0&&(res==512||res==1024),"bad dump header");
 Mesh source;read(f,source.verts,V*3);read(f,source.faces,F*3);std::vector<std::array<int,3>> coords; std::vector<float> pbr;
 read(f,coords,N);read(f,pbr,N*6);req(f.peek()==EOF,"unexpected trailing data");
 for(auto c:coords) for(int x:c) req(x>=0&&x<res,"invalid voxel coord");
 for(float x:pbr) req(std::isfinite(x)&&x>=0&&x<=1,"invalid PBR scalar");
 std::set<P> dv;for(int i=0;i<source.V();++i)dv.insert(point(source.verts,i));
 size_t absent=0;for(int i=0;i<target.V();++i)absent+=!dv.count(point(target.verts,i));
 auto orig=triangles(original),dump=triangles(source);size_t absent_tri=0; for(auto& q:orig)absent_tri+=!dump.count(q);
 req(absent==0&&absent_tri==0,"dump source geometry does not contain all original corners/faces");
 cgltf_data* data=nullptr;cgltf_options opts{};req(cgltf_parse_file(&opts,argv[2],&data)==cgltf_result_success,"target cgltf parse");
 req(cgltf_load_buffers(&opts,data,argv[2])==cgltf_result_success,"target buffers");
 req(data->meshes_count==1&&data->meshes[0].primitives_count==1&&data->nodes_count==1,"expected single primitive/node");
 auto& prim=data->meshes[0].primitives[0]; cgltf_accessor* uv=nullptr;
 for(cgltf_size i=0;i<prim.attributes_count;++i)if(prim.attributes[i].type==cgltf_attribute_type_texcoord && prim.attributes[i].index==0)uv=prim.attributes[i].data;
 req(uv&&uv->count==size_t(target.V()),"UV count mismatch");
 BakedMesh mesh;mesh.T=std::stoi(argv[4]);mesh.verts=target.verts;mesh.faces=target.faces;mesh.uv.resize(uv->count*2);
 req(cgltf_accessor_unpack_floats(uv,mesh.uv.data(),mesh.uv.size())==mesh.uv.size(),"UV unpack");cgltf_free(data);
 // The approved atlas can contain truly collapsed triangles (zero physical AND UV area).
 // They contribute no rasterized surface. Skip ONLY on the temporary raster iterator;
 // all original indices, vertices, normals and UV remain in the GLB and in target/source.
 std::vector<int32_t> raster_faces;size_t skipped=0;
 for(size_t x=0;x<target.faces.size();x+=3){
  int i=target.faces[x],j=target.faces[x+1],k=target.faces[x+2];
  double ux=mesh.uv[2*j]-mesh.uv[2*i],uy=mesh.uv[2*j+1]-mesh.uv[2*i+1];
  double vx=mesh.uv[2*k]-mesh.uv[2*i],vy=mesh.uv[2*k+1]-mesh.uv[2*i+1];
  if(ux*vy-uy*vx==0){
   auto p=point(target.verts,i),q=point(target.verts,j),r=point(target.verts,k);
   double a[3],b[3];for(int c=0;c<3;c++){a[c]=double(q[c])-p[c];b[c]=double(r[c])-p[c];}
   req(a[1]*b[2]-a[2]*b[1]==0&&a[2]*b[0]-a[0]*b[2]==0&&a[0]*b[1]-a[1]*b[0]==0,
       "nonzero surface has collapsed UV; cannot faithfully bake without UV edit");
   ++skipped;std::cout<<"zero surface and zero UV area, ignored for raster ONLY, original face "<<x/3<<"\n";continue;
  }
  raster_faces.insert(raster_faces.end(),target.faces.begin()+x,target.faces.begin()+x+3);
 }
 mesh.faces=raster_faces;std::cout<<"raster triangles "<<raster_faces.size()/3<<" of "<<target.F()<<"; zero-area "<<skipped<<"; target unchanged\n";
 auto bvh=TriBvh::build(source.verts.data(),V,source.faces.data(),F); VoxelPbr vox{&coords,&pbr,res,&bvh};
 auto stock=mesh; auto t=std::chrono::steady_clock::now(); const auto s=bake_preset_uv(stock,vox);
 double stock_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count(); t=std::chrono::steady_clock::now();
 const auto audit=bake_preset_uv_audited(mesh,vox,prefix);
 double audit_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
 req(mesh.verts==target.verts&&mesh.faces==raster_faces&&mesh.uv==stock.uv,"bake altered destination arrays");
 req(stock.base==mesh.base&&stock.mr==mesh.mr&&s.covered_texels==audit.covered_texels&&s.missing_voxel_texels==audit.missing_voxel_texels&&s.projected_samples==audit.projected_samples&&s.maximum_source_distance==audit.maximum_source_distance,"audited bake differed from stock");
 // Encode the identical validated RGBA byte buffers directly; no color-space
 // conversion or alpha premultiplication. glTF defines baseColor as sRGB and
 // metallic-roughness as linear G/B, independent of PNG profile metadata.
 req(stbi_write_png((prefix+"-base.png").c_str(),mesh.T,mesh.T,4,stock.base.data(),mesh.T*4)!=0,"base PNG write failed");
 req(stbi_write_png((prefix+"-mr.png").c_str(),mesh.T,mesh.T,4,stock.mr.data(),mesh.T*4)!=0,"MR PNG write failed");
 std::cout<<std::setprecision(12)<<"CENTER "<<a.center[0]<<" "<<a.center[1]<<" "<<a.center[2]<<" SCALE "<<a.scale<<"\n";
 std::cout<<"Original "<<original.V()<<" V "<<original.F()<<" F; target "<<target.V()<<" V "<<target.F()<<" F; dump "<<V<<" V "<<F<<" F; all original triangle corner positions found exactly in dump; no absent triangles "<<absent_tri<<" / vertices "<<absent<<"\n";
 std::cout<<"FIELD "<<res<<" resolution, "<<N<<" voxels "<<pbr.size()*sizeof(float)<<" PBR bytes\n";
 std::cout<<"COVERED "<<s.covered_texels<<" MISSING "<<s.missing_voxel_texels<<" PROJECTIONS "<<s.projected_samples<<" >0.008 "<<s.projected_samples_above_0_008<<" MAX "<<s.maximum_source_distance<<"\n";
 std::cout<<"STOCK AND AUDITED MAPS BIT IDENTICAL; original algorithm "<<stock_s<<" s; diagnostic "<<audit_s<<" s\n";
 return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
