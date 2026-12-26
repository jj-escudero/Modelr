#pragma once
#include "GeometryMath.hpp"
#include <map>
#include <set>
#include <numeric>
#include <tuple>

namespace modelr {
using PointKey=std::array<double,3>;
inline PointKey key(Vec p) { return {p.x,p.y,p.z}; }
using EdgeKey=std::array<PointKey,2>;
using FaceKey=std::array<PointKey,3>;

struct DisjointSet {
    std::vector<Index> parent;
    explicit DisjointSet(size_t n):parent(n){std::iota(parent.begin(),parent.end(),0);}
    Index root(Index x){while(parent[x]!=x){parent[x]=parent[parent[x]];x=parent[x];}return x;}
    void join(Index a,Index b){a=root(a);b=root(b);if(a!=b)parent[std::max(a,b)]=std::min(a,b);}
};
struct Use { Index face,x,y,opposite; };
using EdgeMap=std::map<Edge,std::vector<Use>>;
inline EdgeMap edges(const std::vector<Face>& f){
    EdgeMap result;
    for(Index i=0;i<f.size();i++)for(int j=0;j<3;j++){
        Index x=f[i][j],y=f[i][(j+1)%3];result[edge(x,y)].push_back({i,x,y,f[i][(j+2)%3]});
    }
    return result;
}
struct Weld {
    std::vector<Index> ids;
    std::vector<PointKey> coords;
    std::vector<uint32_t> counts;
    explicit Weld(const std::vector<Vec>& p) {
        std::map<PointKey,Index> map;
        for(auto v:p){
            auto [it,inserted]=map.emplace(key(v),Index(coords.size()));
            if(inserted){coords.push_back(it->first);counts.push_back(0);}
            ids.push_back(it->second);counts[it->second]++;
        }
    }
    Face face(Face f) const {return {ids[f[0]],ids[f[1]],ids[f[2]]};}
};
// Weld only exact positions, never nearby vertices. Disconnected fragments
// of at most 64 triangles are deliberately frozen, as in STEP 6.
inline std::vector<uint8_t> smallFaces(const Weld& w,const std::vector<Face>& f) {
    DisjointSet ds(w.coords.size());
    for(Face a:f){auto t=w.face(a);ds.join(t[0],t[1]);ds.join(t[1],t[2]);}
    std::vector<uint32_t> sizes(w.coords.size(),0);
    for(auto a:f)sizes[ds.root(w.ids[a[0]])]++;
    std::vector<uint8_t> small;small.reserve(f.size());
    for(auto a:f)small.push_back(sizes[ds.root(w.ids[a[0]])]<=64);
    return small;
}
struct Topology {
    int64_t euler=0;
    size_t components=0;
    // Not merely counts: original defect coordinates, multiplicity and winding.
    std::map<EdgeKey,std::array<int,2>> defects;
    std::map<FaceKey,int> degenerate,duplicate;
    bool operator==(const Topology& b)const{
        return euler==b.euler && components==b.components && defects==b.defects &&
            degenerate==b.degenerate && duplicate==b.duplicate;
    }
};
inline Topology topology(const std::vector<Vec>& p,const std::vector<Face>& f) {
    Weld w(p);DisjointSet ds(w.coords.size());std::vector<uint8_t> used(w.coords.size());
    std::map<Edge,std::array<int,2>> uses;
    std::map<Face,int> multiplicity;
    Topology out;
    auto signature=[&](Face t){FaceKey k={w.coords[t[0]],w.coords[t[1]],w.coords[t[2]]};std::sort(k.begin(),k.end());return k;};
    for(auto a:f){
        auto t=w.face(a);auto canon=sorted(t);multiplicity[canon]++;
        for(int j=0;j<3;j++){
            Index x=t[j],y=t[(j+1)%3];used[x]=1;ds.join(x,y);
            auto &u=uses[edge(x,y)];u[0]++;u[1]+=w.coords[x]<w.coords[y]?1:-1;
        }
        if(canon[0]==canon[1]||canon[1]==canon[2]||norm(normal(triangle(p,a)))<1e-15)out.degenerate[signature(canon)]++;
    }
    for(auto &[e,u]:uses)if(u[0]!=2||std::abs(u[1])==2){
        EdgeKey k={w.coords[e[0]],w.coords[e[1]]};std::sort(k.begin(),k.end());out.defects[k]=u;
    }
    for(auto &[t,n]:multiplicity)if(n>1)out.duplicate[signature(t)]=n;
    std::set<Index> components;int64_t vertices=0;
    for(Index i=0;i<used.size();i++)if(used[i]){vertices++;components.insert(ds.root(i));}
    out.euler=vertices-int64_t(uses.size())+int64_t(f.size());out.components=components.size();
    return out;
}
inline std::vector<uint8_t> protectedVertices(const std::vector<Vec>& p,const std::vector<Face>& f) {
    Weld w(p);std::vector<uint8_t> lock(p.size());
    for(Index i=0;i<p.size();i++)lock[i]=w.counts[w.ids[i]]>1;
    auto es=edges(f);
    for(auto &[e,l]:es)if(l.size()!=2 || l[0].x==l[1].x)lock[e[0]]=lock[e[1]]=1;
    auto small=smallFaces(w,f);
    std::map<Face,int> count;for(auto a:f)count[sorted(w.face(a))]++;
    for(Index i=0;i<f.size();i++){
        auto a=sorted(w.face(f[i]));
        if(small[i]||count[a]>1||a[0]==a[1]||a[1]==a[2]||norm(normal(triangle(p,f[i])))<1e-15)
            for(auto v:f[i])lock[v]=1;
    }
    return lock;
}
}
