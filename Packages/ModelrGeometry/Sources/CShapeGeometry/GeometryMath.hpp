#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace modelr {
using Index = uint32_t;
using Face = std::array<Index, 3>;
using Edge = std::array<Index, 2>;
using Pair = std::array<Index, 2>;
struct Vec {
    double x = 0, y = 0, z = 0;
    double operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
    Vec operator+(Vec b) const { return {x+b.x,y+b.y,z+b.z}; }
    Vec operator-(Vec b) const { return {x-b.x,y-b.y,z-b.z}; }
    Vec operator*(double s) const { return {x*s,y*s,z*s}; }
    Vec operator/(double s) const { return {x/s,y/s,z/s}; }
    bool finite() const { return std::isfinite(x)&&std::isfinite(y)&&std::isfinite(z); }
};
inline double dot(Vec a, Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
inline Vec cross(Vec a, Vec b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
inline double norm2(Vec a) { return dot(a,a); }
inline double norm(Vec a) { return std::sqrt(norm2(a)); }
inline Vec minv(Vec a, Vec b) { return {std::min(a.x,b.x),std::min(a.y,b.y),std::min(a.z,b.z)}; }
inline Vec maxv(Vec a, Vec b) { return {std::max(a.x,b.x),std::max(a.y,b.y),std::max(a.z,b.z)}; }
inline Edge edge(Index a, Index b) { return {std::min(a,b),std::max(a,b)}; }
inline Face sorted(Face f) { std::sort(f.begin(),f.end()); return f; }
inline bool shares(Face a, Face b) { for(auto i:a) for(auto j:b) if(i==j) return true; return false; }
using Tri = std::array<Vec,3>;
inline Tri triangle(const std::vector<Vec>& p, Face f) { return {p[f[0]],p[f[1]],p[f[2]]}; }
inline Vec normal(Tri t) { return cross(t[1]-t[0],t[2]-t[0]); }
inline Vec centroid(Tri t) { return (t[0]+t[1]+t[2])/3.; }
inline double quality(Tri t) {
    return 2*std::sqrt(3.)*norm(normal(t))/std::max(1e-30,norm2(t[1]-t[0])+norm2(t[2]-t[1])+norm2(t[0]-t[2]));
}
struct Box {
    Vec lo{INFINITY,INFINITY,INFINITY}, hi{-INFINITY,-INFINITY,-INFINITY};
    bool valid() const { return lo.x<=hi.x && lo.y<=hi.y && lo.z<=hi.z; }
    void add(Vec p) { lo=minv(lo,p); hi=maxv(hi,p); }
    void add(Box b) { if (b.valid()) { add(b.lo); add(b.hi); } }
    bool overlaps(Box b) const {
        constexpr double eps=1e-10; // normalized units, conservative broad phase
        return valid() && b.valid() && lo.x<=b.hi.x+eps && hi.x>=b.lo.x-eps &&
            lo.y<=b.hi.y+eps && hi.y>=b.lo.y-eps && lo.z<=b.hi.z+eps && hi.z>=b.lo.z-eps;
    }
    double distance2(Vec p) const {
        auto d=[](double x,double l,double h){return std::max({l-x,x-h,0.});};
        return norm2({d(p.x,lo.x,hi.x),d(p.y,lo.y,hi.y),d(p.z,lo.z,hi.z)});
    }
};
inline Box bounds(Tri t) { Box b; for(auto v:t) b.add(v); return b; }
inline double segmentDistance2(Vec p, Vec a, Vec b) {
    Vec e=b-a; double l=norm2(e);
    return norm2(p-(a+e*(l>0 ? std::clamp(dot(p-a,e)/l,0.,1.) : 0.)));
}
// Closest point to a triangle, with a segment fallback for degenerate input.
inline double triangleDistance2(Vec p, Tri t) {
    Vec a=t[0],b=t[1],c=t[2],ab=b-a,ac=c-a,ap=p-a;
    if(norm2(cross(ab,ac))<1e-32)
        return std::min({segmentDistance2(p,a,b),segmentDistance2(p,b,c),segmentDistance2(p,c,a)});
    double d1=dot(ab,ap),d2=dot(ac,ap);
    if(d1<=0&&d2<=0) return norm2(ap);
    Vec bp=p-b; double d3=dot(ab,bp),d4=dot(ac,bp);
    if(d3>=0&&d4<=d3) return norm2(bp);
    double vc=d1*d4-d3*d2;
    if(vc<=0&&d1>=0&&d3<=0) return norm2(p-(a+ab*(d1/(d1-d3))));
    Vec cp=p-c; double d5=dot(ab,cp),d6=dot(ac,cp);
    if(d6>=0&&d5<=d6) return norm2(cp);
    double vb=d5*d2-d1*d6;
    if(vb<=0&&d2>=0&&d6<=0) return norm2(p-(a+ac*(d2/(d2-d6))));
    double va=d3*d6-d5*d4;
    if(va<=0&&(d4-d3)>=0&&(d5-d6)>=0) return norm2(p-(b+(c-b)*((d4-d3)/((d4-d3)+(d5-d6)))));
    double inv=1/(va+vb+vc);
    return norm2(p-(a+ab*(vb*inv)+ac*(vc*inv)));
}
// Triangle intersection via separating axes. Planar axes are also tested
// (otherwise coplanar disjoint triangles cannot be distinguished). Near-touch
// is treated conservatively as contact. Degenerate triangles remain protected.
inline bool intersects(Tri a, Tri b) {
    auto separated=[&](Vec axis) {
        double len=norm(axis); if(len<1e-20) return false;
        axis=axis/len;
        double al=dot(a[0],axis),ah=al,bl=dot(b[0],axis),bh=bl;
        for(int i=1;i<3;i++){double x=dot(a[i],axis),y=dot(b[i],axis);al=std::min(al,x);ah=std::max(ah,x);bl=std::min(bl,y);bh=std::max(bh,y);}
        return ah<bl-1e-10 || bh<al-1e-10;
    };
    Vec an=normal(a),bn=normal(b);
    if(separated(an)||separated(bn)) return false;
    for(int i=0;i<3;i++){
        Vec ae=a[(i+1)%3]-a[i],be=b[(i+1)%3]-b[i];
        if(separated(cross(an,ae))||separated(cross(bn,be))) return false;
        for(int j=0;j<3;j++) if(separated(cross(ae,b[(j+1)%3]-b[j]))) return false;
    }
    return true;
}
}
