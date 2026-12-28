// Port of the STEP7 native matching + STEP6F UV guard. No dependency on Python.
#include "CShapeGeometry.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <utility>
#include <vector>
namespace {
using V = std::array<double,3>;
using Key = std::pair<int,int>;
V operator+(V a,V b){return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};}
V operator-(V a,V b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
V operator*(V a,double b){return {a[0]*b,a[1]*b,a[2]*b};}
double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
V cross(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
double length(V a){return std::sqrt(dot(a,a));}
V unit(V a){return a*(1./std::max(length(a),1e-30));}
constexpr double pi=3.14159265358979323846;
double angle(V a,V b){return std::acos(std::clamp(dot(a,b),-1.,1.))*180./pi;}
struct Incident{int face,a,b,c;};
struct Edge{int a,b,u,v; double w; std::array<uint32_t,4> quad;};
struct GraphEdge{int a,b; std::vector<Incident> incident;};
std::vector<int> match(int nf, std::vector<int> d,const std::vector<int>& locked,const std::vector<Edge>& e){
 int ne=int(e.size());
 std::vector<int> mate(nf,-1);
 std::vector<std::vector<int>> adj(nf); std::map<Key,int> lookup;
 for(int k=0;k<ne;++k){auto &q=e[k];adj[q.a].push_back(k);adj[q.b].push_back(k);lookup[{q.a,q.b}]=k;}
 auto other=[&](int k,int v){return e[k].a==v?e[k].b:e[k].a;};
 auto val=[&](int v,int delta){if(locked[v])return 0.;double z=d[v]-4;return .12*((z+delta)*(z+delta)-z*z);};
 auto gain=[&](const std::vector<int>& rem,const std::vector<int>& add){
    std::map<int,int> delta; double w=0;
    for(int k:rem){w-=e[k].w;delta[e[k].u]++;delta[e[k].v]++;}
    for(int k:add){w+=e[k].w;delta[e[k].u]--;delta[e[k].v]--;}
    for(auto [v,x]:delta)w-=val(v,x);
    return w;
 };
 auto install=[&](const std::vector<int>& rem,const std::vector<int>& add){
   for(int k:rem){mate[e[k].a]=mate[e[k].b]=-1;d[e[k].u]++;d[e[k].v]++;}
   for(int k:add){mate[e[k].a]=mate[e[k].b]=k;d[e[k].u]--;d[e[k].v]--;}
 };
 std::vector<int> order(ne);std::iota(order.begin(),order.end(),0);
 std::vector<double> weights(ne);for(int k=0;k<ne;++k)weights[k]=gain({}, {k});
 std::stable_sort(order.begin(),order.end(),[&](int x,int y){return weights[x]>weights[y];});
 for(int k:order){auto q=e[k];if(mate[q.a]<0&&mate[q.b]<0&&gain({}, {k})>0)install({}, {k});}
 auto find=[&](int a,int b){if(a>b)std::swap(a,b);auto p=lookup.find({a,b});return p==lookup.end()?-1:p->second;};
 for(int r=0;r<20;++r){
   int accepted=0;
   for(int k=0;k<ne;++k){
     auto q=e[k];int i=mate[q.a],j=mate[q.b];
     if(i==k||j==k)continue;
     std::vector<int> rem; if(i>=0)rem.push_back(i);if(j>=0)rem.push_back(j);
     double best=1e-10; std::vector<int> br,ba;
     auto consider=[&](std::vector<int> rr,std::vector<int> aa){
       if(aa.size()<rr.size())return;
       std::set<int> used;
       for(int x:aa)if(!used.insert(e[x].a).second||!used.insert(e[x].b).second)return;
       double g=gain(rr,aa);
       if(g>best){best=g;br=rr;ba=aa;}
     };
     if(rem.size()<2){
       consider(rem,{k});
       if(rem.size()==1){int x=i>=0?other(i,q.a):other(j,q.b);
        for(int p:adj[x])if(mate[other(p,x)]<0)consider(rem,{k,p});
       }
     }else{
       int a=other(i,q.a),b=other(j,q.b);int l=find(a,b);
       if(l>=0)consider(rem,{k,l});
       for(int p:adj[a]){
         int x=other(p,a),m=mate[x];
         if(m<0)consider(rem,{k,p});
         else if(m!=i&&m!=j){int y=other(m,x),n=find(b,y);if(n>=0)consider({i,j,m},{k,p,n});}
       }
       for(int p:adj[b])if(mate[other(p,b)]<0)consider(rem,{k,p});
     }
     if(!ba.empty()){install(br,ba);accepted++;}
   }
   if(!accepted)break;
 }
 return mate;
}
}
extern "C" int32_t modelr_group_quads(const float* pp,const float* nn,uint32_t nv32,const uint32_t* ff,
 uint32_t nf32,const float* uv,uint32_t* paired,uint32_t* quads) {
 try {
  if(!pp||!nn||!ff||!paired||!quads||nv32<3||nf32<1||nv32>INT32_MAX||nf32>INT32_MAX/3)return 1;
  int nv=int(nv32),nf=int(nf32);
  std::vector<V> p(nv),n(nv),pn(nv),t(nv),b(nv);
  std::map<V,int> counts; V lo={INFINITY,INFINITY,INFINITY},hi={-INFINITY,-INFINITY,-INFINITY};
  for(int i=0;i<nv;++i){for(int k=0;k<3;++k){p[i][k]=pp[3LL*i+k];n[i][k]=nn[3LL*i+k];if(!std::isfinite(p[i][k])||!std::isfinite(n[i][k]))return 1;lo[k]=std::min(lo[k],p[i][k]);hi[k]=std::max(hi[k],p[i][k]);}counts[p[i]]++;}
  double extent=std::max({hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]});
  std::vector<int> dup(nv),locked(nv),degree(nv),invalid(nf);
  for(int i=0;i<nv;++i){dup[i]=locked[i]=counts[p[i]]>1;pn[i]=(p[i]-lo)*(1./std::max(extent,1e-30));V z=std::abs(n[i][2])>.85?V{1,0,0}:V{0,0,1};t[i]=unit(cross(n[i],z));b[i]=unit(cross(n[i],t[i]));}
  std::map<Key,int> lookup;std::vector<GraphEdge> edges;
  for(int f=0;f<nf;++f){
   int q[3];for(int c=0;c<3;++c){auto v=ff[3LL*f+c];if(v>=nv32)return 1;q[c]=int(v);if(uv&&(!std::isfinite(uv[6LL*f+2*c])||!std::isfinite(uv[6LL*f+2*c+1])))return 1;}
   V x=pn[q[1]]-pn[q[0]], y=pn[q[2]]-pn[q[0]],z=pn[q[2]]-pn[q[1]];
   double quality=2*std::sqrt(3.)*length(cross(x,y))/std::max(dot(x,x)+dot(y,y)+dot(z,z),1e-30);
   invalid[f]=extent<=1e-20||quality<.1||dup[q[0]]||dup[q[1]]||dup[q[2]];
   for(int c=0;c<3;++c){int a=q[c],b=q[(c+1)%3];Key key=std::minmax(a,b);auto [it,fresh]=lookup.emplace(key,int(edges.size()));if(fresh)edges.push_back({key.first,key.second,{}});edges[it->second].incident.push_back({f,a,b,q[(c+2)%3]});}
  }
  std::vector<double> lens;for(auto& e:edges){if(e.a!=e.b){degree[e.a]++;degree[e.b]++;if(e.incident.size()!=2)locked[e.a]=locked[e.b]=1;}auto &s=e.incident;if(s.size()>2||(s.size()==2&&(s[0].a!=s[1].b||s[0].b!=s[1].a)))for(auto h:s)invalid[h.face]=1;double l=length(p[e.b]-p[e.a]);if(l>0)lens.push_back(l);}
  std::sort(lens.begin(),lens.end());double med=lens.empty()?1.:(lens[(lens.size()-1)/2]+lens[lens.size()/2])*.5;
  std::vector<double> cr(nv),ci(nv),num(nv);
  auto accum=[&](int i,V d){double theta=std::atan2(dot(d,b[i]),dot(d,t[i]));double w=std::clamp(length(d)/med,.25,2.);cr[i]+=w*std::cos(4*theta);ci[i]+=w*std::sin(4*theta);num[i]+=w;};
  for(int side=0;side<2;++side)for(auto &e:edges){int x=side?e.b:e.a,y=side?e.a:e.b;accum(x,p[y]-p[x]);}
  auto align=[&](int i,V d){double theta=4*std::atan2(dot(d,b[i]),dot(d,t[i]));return (std::cos(theta)*cr[i]+std::sin(theta)*ci[i])/std::max(num[i],1e-30);};
  auto compatible=[&](int f,int g,int v){if(!uv)return true;int a=-1,b=-1;for(int k=0;k<3;++k){if(ff[3LL*f+k]==uint32_t(v))a=k;if(ff[3LL*g+k]==uint32_t(v))b=k;}return a>=0&&b>=0&&uv[6LL*f+2*a]==uv[6LL*g+2*b]&&uv[6LL*f+2*a+1]==uv[6LL*g+2*b+1];};
  std::vector<Edge> candidates;
  for(auto& ed:edges){
   if(ed.incident.size()!=2)continue;
   auto i=ed.incident[0],j=ed.incident[1];
   if(i.face==j.face||invalid[i.face]||invalid[j.face]||i.a!=j.b||i.b!=j.a)continue;
   std::array<int,4> q={i.a,j.c,i.b,i.c};std::set<int> uniq(q.begin(),q.end());if(uniq.size()!=4)continue;
   if(!compatible(i.face,j.face,i.a)||!compatible(i.face,j.face,i.b))continue;
   V v[4],u[4];double l[4],minL=INFINITY,maxL=0,sum=0;
   for(int k=0;k<4;++k)v[k]=pn[q[k]];
   for(int k=0;k<4;++k){V delta=v[(k+1)%4]-v[k];l[k]=length(delta);u[k]=unit(delta);minL=std::min(minL,l[k]);maxL=std::max(maxL,l[k]);sum+=l[k];}
   if(minL<=1e-30||maxL/minL>6.)continue;
   V cross1=cross(v[1]-v[0],v[2]-v[0]),cross2=cross(v[2]-v[0],v[3]-v[0]);
   V n1=unit(cross1),n2=unit(cross2),no=unit(n1+n2);double dih=angle(n1,n2);if(dih>40)continue;
   double corner=180.,warp=0.;V center=(v[0]+v[1]+v[2]+v[3])*.25;bool good=true;
   for(int k=0;k<4;++k){double a=angle(u[k],u[(k+3)%4]*-1.);if(a<20||a>160||dot(cross(u[(k+3)%4],u[k]),no)<=.20)good=false;corner=std::min(corner,std::min(a,180-a));warp=std::max(warp,std::abs(dot(v[k]-center,no))/(sum*.25));}
   if(!good||warp>.12)continue;
   V U=v[2]-v[0],VV=v[3]-v[1],W=v[0]-v[1];
   double aa=dot(U,U),bb=dot(U,VV),cc=dot(VV,VV),dd=dot(U,W),ee=dot(VV,W);
   double den=std::max(aa*cc-bb*bb,1e-30),s=(bb*ee-cc*dd)/den,tx=(aa*ee-bb*dd)/den;
   if(s<=0||s>=1||tx<=0||tx>=1||length(W+U*s-VV*tx)>.005)continue;
   double opposite=std::sqrt(std::min(l[0],l[2])/std::max(l[0],l[2])*std::min(l[1],l[3])/std::max(l[1],l[3]));
   double area=(length(cross1)+length(cross2))*.5,compact=16*area/(sum*sum);
   double score=.42*std::sin(corner*pi/180)+.23*opposite+.22*compact+.13*std::max(0.,1-dih/60);
   double flow=-.5*(align(q[0],U)+align(q[2],U*-1.));
   candidates.push_back({std::min(i.face,j.face),std::max(i.face,j.face),q[0],q[2],1+score+.18*flow,{uint32_t(q[0]),uint32_t(q[1]),uint32_t(q[2]),uint32_t(q[3])}});
  }
  std::sort(candidates.begin(),candidates.end(),[](auto&a,auto&b){return Key{a.a,a.b}<Key{b.a,b.b};});
  auto mate=match(nf,degree,locked,candidates);
  std::fill(paired,paired+nf,UINT32_MAX);std::fill(quads,quads+4LL*nf,UINT32_MAX);
  for(int f=0;f<nf;++f)if(mate[f]>=0){auto& e=candidates[mate[f]];paired[f]=uint32_t(f==e.a?e.b:e.a);if(f==e.a)std::copy(e.quad.begin(),e.quad.end(),quads+4LL*f);}
  return 0;
 } catch (...) { return 1; }
}
