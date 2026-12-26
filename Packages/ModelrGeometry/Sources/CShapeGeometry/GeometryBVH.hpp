#pragma once
#include "GeometryMath.hpp"
#include <numeric>
#include <set>
#include <functional>
#include <stdexcept>

namespace modelr {
struct Cancelled {};
struct CancelCheck {
    ModelrGeometryCancelled callback;
    void *context;
    mutable unsigned counter=0;
    void poll() const { if(callback && callback(context)) throw Cancelled{}; }
    void tick() const { if((++counter&255)==0) poll(); }
};

// Triangle BVH shared by the dense nearest-point reference and the mutable
// low-poly collision index. Face IDs never change until compaction. Refitting
// only edited leaves makes intersection checks local, not O(F) per collapse.
class BVH {
    struct Node { Box box; int left=-1,right=-1,parent=-1; size_t begin=0,end=0; };
    const std::vector<Vec>& p;
    const std::vector<Face>& f;
    const std::vector<uint8_t>* active;
    const CancelCheck& cancel;
    std::vector<Index> ids;
    std::vector<Box> faceBounds;
    std::vector<int> leaf;
    std::vector<Node> nodes;
    bool alive(Index i) const { return !active || (*active)[i]; }
    int build(size_t begin,size_t end,int parent) {
        cancel.tick();
        int at=int(nodes.size());
        nodes.emplace_back(); nodes[at].parent=parent;
        nodes[at].begin=begin;nodes[at].end=end;
        Box b,centers;
        for(size_t i=begin;i<end;i++){ b.add(faceBounds[ids[i]]); auto q=faceBounds[ids[i]]; centers.add((q.lo+q.hi)*.5); }
        nodes[at].box=b;
        if(end-begin<=6) { for(size_t i=begin;i<end;i++) leaf[ids[i]]=at;return at; }
        Vec span=centers.hi-centers.lo;
        int axis=span.y>span.x?1:0; if(span.z>span[axis])axis=2;
        size_t mid=(begin+end)/2;
        std::nth_element(ids.begin()+begin,ids.begin()+mid,ids.begin()+end,[&](Index x,Index y){
            double a=faceBounds[x].lo[axis]+faceBounds[x].hi[axis],b=faceBounds[y].lo[axis]+faceBounds[y].hi[axis];
            return a==b?x<y:a<b;
        });
        int l=build(begin,mid,at),r=build(mid,end,at);
        nodes[at].left=l;nodes[at].right=r;
        return at;
    }
    void refitNode(int i) {
        auto &n=nodes[i]; Box b;
        if(n.left<0){for(size_t k=n.begin;k<n.end;k++)if(alive(ids[k]))b.add(faceBounds[ids[k]]);}
        else {b.add(nodes[n.left].box);b.add(nodes[n.right].box);}
        n.box=b;
    }
    void nearest(int i,Vec point,double& best) const {
        const auto &n=nodes[i];
        if(!n.box.valid()||n.box.distance2(point)>=best)return;
        if(n.left<0){
            for(size_t k=n.begin;k<n.end;k++){Index id=ids[k];if(alive(id)&&faceBounds[id].distance2(point)<best)best=std::min(best,triangleDistance2(point,triangle(p,f[id])));}
        } else {
            int l=n.left,r=n.right;
            if(nodes[r].box.distance2(point)<nodes[l].box.distance2(point))std::swap(l,r);
            nearest(l,point,best);nearest(r,point,best);
        }
    }
    void candidates(int i, Box box, Index id, Tri t, std::set<Pair>& result) const {
        auto &n=nodes[i]; if(!n.box.overlaps(box)) return;
        if(n.left<0){
            for(size_t k=n.begin;k<n.end;k++){
                Index other=ids[k];if(other==id||!alive(other)||!faceBounds[other].overlaps(box)||shares(f[id],f[other]))continue;
                if(intersects(t,triangle(p,f[other]))) result.insert(edge(id,other));
            }
        } else {candidates(n.left,box,id,t,result);candidates(n.right,box,id,t,result);}
    }
public:
    BVH(const std::vector<Vec>& p_,const std::vector<Face>& f_,const std::vector<uint8_t>* a,const CancelCheck& c)
        :p(p_),f(f_),active(a),cancel(c),ids(f.size()),faceBounds(f.size()),leaf(f.size()) {
        std::iota(ids.begin(),ids.end(),0);
        for(Index i=0;i<f.size();i++){cancel.tick();faceBounds[i]=bounds(triangle(p,f[i]));}
        nodes.reserve(f.size()/2+4);build(0,ids.size(),-1);
    }
    double distance(Vec point) const {
        double best=INFINITY;nearest(0,point,best);return std::sqrt(best);
    }
    void refit(const std::vector<Index>& changed) {
        std::set<int,std::greater<int>> dirty; // children have greater IDs than parents
        for(Index id:changed){if(alive(id))faceBounds[id]=bounds(triangle(p,f[id]));
            for(int i=leaf[id];i>=0;i=nodes[i].parent)dirty.insert(i);}
        for(int i:dirty)refitNode(i);
    }
    std::set<Pair> pairs(const std::vector<Index>& changed) const {
        std::set<Pair> result;
        for(Index id:changed)if(alive(id)){cancel.tick();candidates(0,faceBounds[id],id,triangle(p,f[id]),result);}
        return result;
    }
};
}
