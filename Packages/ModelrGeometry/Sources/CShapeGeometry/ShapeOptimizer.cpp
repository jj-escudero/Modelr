#include "CShapeGeometry.h"
#include "GeometryBVH.hpp"
#include "GeometryTopology.hpp"
#include <chrono>
#include <queue>
#include <optional>

namespace modelr {
using Clock=std::chrono::steady_clock;
inline double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
constexpr double regularization=.003, qualityWeight=.12;
struct Quadric {
    double q[4][4]{};
    void addPlane(Vec n,double offset,double area) {
        double h[]={n.x,n.y,n.z,offset};
        for(int i=0;i<4;i++)for(int j=0;j<4;j++)q[i][j]+=h[i]*h[j]*area;
    }
    Quadric operator+(const Quadric& b)const{
        Quadric o;for(int i=0;i<4;i++)for(int j=0;j<4;j++)o.q[i][j]=q[i][j]+b.q[i][j];return o;
    }
    double mass()const{return std::max(q[0][0]+q[1][1]+q[2][2],1e-30);}
    double error(Vec p)const{
        double h[]={p.x,p.y,p.z,1},e=0;
        for(int j=0;j<4;j++){double a=0;for(int i=0;i<4;i++)a+=h[i]*q[i][j];e+=a*h[j];}
        return std::max(0.,e/mass());
    }
    Vec target(Vec mid)const{
        // Regularized 3x3 QEM system with pivoted Gaussian elimination.
        double lambda=regularization*mass(),m[3][4];
        for(int i=0;i<3;i++){for(int j=0;j<3;j++)m[i][j]=q[i][j]+(i==j?lambda:0);m[i][3]=-q[i][3]+lambda*mid[i];}
        for(int i=0;i<3;i++){
            int p=i;for(int j=i+1;j<3;j++)if(std::abs(m[j][i])>std::abs(m[p][i]))p=j;
            if(std::abs(m[p][i])<1e-40)return mid;
            for(int j=i;j<4;j++)std::swap(m[i][j],m[p][j]);
            for(int j=i+1;j<3;j++){double d=m[j][i]/m[i][i];for(int k=i;k<4;k++)m[j][k]-=d*m[i][k];}
        }
        double x[3]{};
        for(int i=2;i>=0;i--){double v=m[i][3];for(int j=i+1;j<3;j++)v-=m[i][j]*x[j];x[i]=v/m[i][i];}
        return {x[0],x[1],x[2]};
    }
};
template<class T> std::vector<T> intersection(const std::set<T>& a,const std::set<T>& b){
    std::vector<T> out;std::set_intersection(a.begin(),a.end(),b.begin(),b.end(),std::back_inserter(out));return out;
}
inline Face replace(Face f,Index v,Index w){for(auto &x:f)if(x==v)x=w;return f;}
inline Tri movedTriangle(const std::vector<Vec>& p,Face f,Index w,Vec x){
    return {f[0]==w?x:p[f[0]],f[1]==w?x:p[f[1]],f[2]==w?x:p[f[2]]};
}
struct Candidate {
    double cost; Index v,w; uint32_t ev,ew; Vec x;
    bool operator>(const Candidate& b)const{
        return std::tie(cost,v,w,ev,ew,x.x,x.y,x.z)>std::tie(b.cost,b.v,b.w,b.ev,b.ew,b.x.x,b.x.y,b.x.z);
    }
};

// STEP 6 safe_reduce.py: collapse an edge only when the link condition,
// orientation and triangle quality hold; compare the old/new patch against
// the dense Shape and refuse newly intersecting non-adjacent face pairs.
class Reducer {
    std::vector<Vec>& p;
    std::vector<Face>& f;
    const BVH& dense;
    const CancelCheck& cancel;
    ModelrGeometryStats& stats;
    std::vector<uint8_t> lock,active;
    std::vector<std::set<Index>> incident;
    std::vector<Quadric> quadrics;
    std::vector<uint32_t> epoch;
    std::priority_queue<Candidate,std::vector<Candidate>,std::greater<Candidate>> heap;
    size_t alive;
    BVH collision;

    std::set<Index> neighbors(Index v)const{
        std::set<Index> result;
        for(Index id:incident[v])for(Index w:f[id])if(w!=v)result.insert(w);
        return result;
    }
    std::optional<Candidate> evaluate(Index v,Index w){
        if(lock[v]||lock[w]||incident[v].empty()||incident[w].empty())return {};
        auto both=intersection(incident[v],incident[w]);if(both.size()!=2)return {};
        std::set<Index> opposite;
        for(auto id:both)for(auto x:f[id])if(x!=v&&x!=w)opposite.insert(x);
        auto vn=neighbors(v),wn=neighbors(w);
        auto common=intersection(vn,wn);
        if(opposite.size()!=2 || !std::equal(common.begin(),common.end(),opposite.begin(),opposite.end()))return {};
        std::vector<Index> ids;
        for(auto id:incident[v])if(!incident[w].count(id))ids.push_back(id);
        if(ids.empty())return {};
        size_t nv=ids.size();
        for(auto id:incident[w])if(!incident[v].count(id))ids.push_back(id);
        if(ids.size()==nv)return {};
        struct Patch { Face face; Vec oldNormal; double oldArea,oldQuality; };
        std::vector<Patch> patch;patch.reserve(ids.size());std::set<Face> unique;
        double qsum=0,qmin=INFINITY;
        for(Index id:ids){
            Face nf=replace(f[id],v,w);if(!unique.insert(sorted(nf)).second)return {};
            Tri t=triangle(p,f[id]);Vec n=normal(t);double q=quality(t);
            patch.push_back({nf,n,norm(n),q});qsum+=q;qmin=std::min(qmin,q);
        }
        Quadric q=quadrics[v]+quadrics[w];
        Vec mid=(p[v]+p[w])*.5;double len=norm(p[v]-p[w]);
        std::array<Vec,4> candidates={q.target(mid),mid,p[v],p[w]};
        std::optional<Candidate> best;
        for(Vec x:candidates){
            if(!x.finite()||norm(x-mid)>std::max(len*.8,1e-8))continue;
            double sum=0,minq=INFINITY;bool valid=true;
            for(auto &a:patch){
                Tri t=movedTriangle(p,a.face,w,x);Vec n=normal(t);double area=norm(n),qn=quality(t);
                if(area<1e-12||dot(a.oldNormal,n)<.65*a.oldArea*area||qn<std::min(a.oldQuality,.075)){
                    valid=false;break;
                }
                sum+=qn;minq=std::min(minq,qn);
            }
            if(!valid)continue;
            double penalty=std::max(0.,(qsum-sum)/patch.size())+std::max(0.,qmin-minq);
            double cost=std::sqrt(q.error(x))+std::sqrt(regularization)*len*.5+qualityWeight*len*penalty;
            if(std::isfinite(cost)&&(!best||cost<best->cost))best=Candidate{cost,v,w,epoch[v],epoch[w],x};
        }
        return best;
    }
    void enqueue(Index v){
        cancel.tick();
        if(lock[v]||incident[v].empty())return;
        for(Index w:neighbors(v))if(w>v){auto ev=evaluate(v,w);if(ev)heap.push(*ev);}
    }
    void apply(Candidate c) {
        Index v=c.v,w=c.w;
        auto both=intersection(incident[v],incident[w]);
        std::set<Index> ring=incident[v];ring.insert(incident[w].begin(),incident[w].end());
        auto near=neighbors(v);auto wn=neighbors(w);near.insert(wn.begin(),wn.end());near.insert(v);near.insert(w);
        std::vector<Index> changed(ring.begin(),ring.end());
        std::vector<Face> old;old.reserve(changed.size());
        for(Index id:changed)old.push_back(f[id]);
        double od=std::max(dense.distance(p[v]),dense.distance(p[w])), nd=dense.distance(c.x);
        for(Index id:changed)if(!std::binary_search(both.begin(),both.end(),id)){
            od=std::max(od,dense.distance(centroid(triangle(p,f[id]))));
            nd=std::max(nd,dense.distance(centroid(movedTriangle(p,replace(f[id],v,w),w,c.x))));
        }
        if(nd>od+.00065){stats.dense_rejected++;return;}
        auto prior=collision.pairs(changed);
        Vec oldw=p[w];p[w]=c.x;
        for(Index id:changed)f[id]=replace(f[id],v,w);
        for(Index id:both)active[id]=0;
        collision.refit(changed);
        auto after=collision.pairs(changed);
        if(!std::includes(prior.begin(),prior.end(),after.begin(),after.end())){
            p[w]=oldw;for(size_t i=0;i<changed.size();i++)f[changed[i]]=old[i];
            for(Index id:both)active[id]=1;
            collision.refit(changed);stats.intersection_rejected++;return;
        }
        for(size_t i=0;i<changed.size();i++){
            Index id=changed[i];for(Index x:old[i])incident[x].erase(id);
            if(active[id])for(Index x:f[id])incident[x].insert(id);
        }
        quadrics[w]=quadrics[w]+quadrics[v];alive-=both.size();stats.collapses++;
        // Invalidate all costs whose endpoints' one-rings changed. Each edge
        // is enqueued once per changed version (including its lower endpoint).
        for(Index k:near)epoch[k]++;
        std::set<Edge> update;
        for(Index k:near)for(Index j:neighbors(k))update.insert(edge(k,j));
        for(auto e:update){cancel.tick();auto ev=evaluate(e[0],e[1]);if(ev)heap.push(*ev);}
    }
public:
    Reducer(std::vector<Vec>& p_,std::vector<Face>& f_,const BVH& d,const CancelCheck& c,ModelrGeometryStats& s)
        :p(p_),f(f_),dense(d),cancel(c),stats(s),lock(protectedVertices(p,f)),active(f.size(),1),
         incident(p.size()),quadrics(p.size()),epoch(p.size()),alive(f.size()),collision(p,f,&active,c) {
        stats.locked_vertices=uint32_t(std::count(lock.begin(),lock.end(),1));
        for(Index i=0;i<f.size();i++){
            cancel.tick();Tri t=triangle(p,f[i]);Vec n=normal(t);double area=norm(n);
            n=n/std::max(area,1e-30);double off=-dot(n,t[0]);
            for(Index v:f[i]){incident[v].insert(i);quadrics[v].addPlane(n,off,area);}
        }
    }
    void run(size_t target) {
        for(Index i=0;i<p.size();i++)enqueue(i);
        while(alive>target&&!heap.empty()){
            cancel.tick();auto c=heap.top();heap.pop();
            if(epoch[c.v]!=c.ev||epoch[c.w]!=c.ew)continue;
            apply(c);
        }
        // Keep the Python STEP 6 ordering: ascending input vertex IDs, faces
        // in original index order. Unused vertices are dropped.
        std::vector<uint8_t> used(p.size());
        for(Index i=0;i<f.size();i++)if(active[i])for(Index v:f[i])used[v]=1;
        std::vector<Index> map(p.size());std::vector<Vec> compact;
        for(Index i=0;i<p.size();i++)if(used[i]){map[i]=Index(compact.size());compact.push_back(p[i]);}
        std::vector<Face> ff;ff.reserve(alive);
        for(Index i=0;i<f.size();i++)if(active[i]){auto a=f[i];for(Index& v:a)v=map[v];ff.push_back(a);}
        p=std::move(compact);f=std::move(ff);
    }
};

struct Flip { double score; Index i,j,c,d; Face first,second; };
inline std::pair<double,double> deviation(Tri a,Tri b,const BVH& dense){
    static constexpr double bary[][3]={{1./3,1./3,1./3},{.5,.5,0},{.5,0,.5},{0,.5,.5},{.6,.2,.2},{.2,.6,.2},{.2,.2,.6}};
    double maximum=0,sum=0;
    for(auto t:{a,b})for(auto &w:bary){
        double dist=dense.distance(t[0]*w[0]+t[1]*w[1]+t[2]*w[2]);maximum=std::max(maximum,dist);sum+=dist*dist;
    }
    return {maximum,std::sqrt(sum/14)};
}
// STEP 6 flip.py, after the 90% collapse pass: at most five iterations,
// rewarding local q gain and rejecting orientation/dense distance regression.
static void flips(std::vector<Vec>& p,std::vector<Face>& f,const BVH& dense,const CancelCheck& cancel,ModelrGeometryStats& stats){
    BVH collision(p,f,nullptr,cancel);
    auto small=smallFaces(Weld(p),f);
    for(int iteration=0;iteration<5;iteration++){
        cancel.poll();auto es=edges(f);
        std::vector<Flip> moves;
        for(auto &[key,l]:es){
            cancel.tick();if(l.size()!=2)continue;
            auto [i,x,y,c]=l[0];auto [j,yy,xx,d]=l[1];
            if(small[i]||small[j]||yy!=y||xx!=x||c==d||es.count(edge(c,d)))continue;
            Face old1{x,y,c},old2{y,x,d},new1{c,d,y},new2{d,c,x};
            Tri a=triangle(p,old1),b=triangle(p,old2),u=triangle(p,new1),v=triangle(p,new2);
            double q1=quality(a),q2=quality(b),q3=quality(u),q4=quality(v);
            double oldMin=std::min(q1,q2),newMin=std::min(q3,q4);
            double oldMean=(q1+q2)*.5,newMean=(q3+q4)*.5;
            if(newMin<oldMin+.04||newMean<oldMean+.015)continue;
            Vec e1=p[y]-p[x],e2=p[c]-p[d],rhs=p[c]-p[x];
            double aa=dot(e1,e1),bb=dot(e1,e2),cc=dot(e2,e2),det=aa*cc-bb*bb;
            if(det<=1e-20*aa*cc)continue;
            double t1=dot(e1,rhs),t2=dot(e2,rhs);
            double s=(t1*cc-t2*bb)/det,t=(t2*aa-t1*bb)/det;
            if(!(s>.025&&s<.975&&t>.025&&t<.975)||norm(e1*s+e2*t-rhs)>.0015)continue;
            Vec ref=normal(a)+normal(b);ref=ref/std::max(norm(ref),1e-30);
            bool oriented=true;for(Tri tri:{a,b,u,v}){Vec n=normal(tri);if(dot(n,ref)/std::max(norm(n),1e-30)<.94){oriented=false;break;}}
            if(!oriented)continue;
            auto od=deviation(a,b,dense),nd=deviation(u,v,dense);
            if(nd.first>od.first+.0003||nd.second>od.second+.00015)continue;
            moves.push_back({newMin-oldMin+newMean-oldMean,i,j,c,d,new1,new2});
        }
        std::sort(moves.begin(),moves.end(),[](auto& a,auto& b){
            if(a.score!=b.score)return a.score>b.score;
            return std::tie(a.i,a.j)<std::tie(b.i,b.j);
        });
        std::vector<uint8_t> touched(f.size());bool any=false;
        for(auto m:moves){
            cancel.tick();if(touched[m.i]||touched[m.j]||es.count(edge(m.c,m.d)))continue;
            std::vector<Index> changed{m.i,m.j};auto prior=collision.pairs(changed);
            Face a=f[m.i],b=f[m.j];f[m.i]=m.first;f[m.j]=m.second;collision.refit(changed);
            auto after=collision.pairs(changed);
            if(!std::includes(prior.begin(),prior.end(),after.begin(),after.end())){
                f[m.i]=a;f[m.j]=b;collision.refit(changed);stats.intersection_rejected++;continue;
            }
            stats.flips++;any=true;touched[m.i]=touched[m.j]=1;es[edge(m.c,m.d)]={};
        }
        if(!any)break;
    }
}

static bool load(const float* pp,Index nv,const uint32_t* ff,Index nf,std::vector<Vec>& p,std::vector<Face>& f,const CancelCheck& cancel){
    if(!pp||!ff||nv<3||nf==0)return false;
    p.reserve(nv);f.reserve(nf);
    for(Index i=0;i<nv;i++){cancel.tick();size_t k=size_t(i)*3;Vec v{pp[k],pp[k+1],pp[k+2]};if(!v.finite())return false;p.push_back(v);}
    for(Index i=0;i<nf;i++){cancel.tick();size_t k=size_t(i)*3;Face a{ff[k],ff[k+1],ff[k+2]};for(auto v:a)if(v>=nv)return false;f.push_back(a);}
    return true;
}
}

extern "C" int32_t modelr_optimize_shape(const float *positions,uint32_t vertex_count,
                             const uint32_t *faces,uint32_t face_count,
                             const float *dense_positions,uint32_t dense_vertex_count,
                             const uint32_t *dense_faces,uint32_t dense_face_count,
                             float *out_positions,uint32_t *out_faces,
                             ModelrGeometryStats *stats,ModelrGeometryCancelled cancelled,void *context) {
    using namespace modelr;
    if(!stats||!out_positions||!out_faces)return 2;
    *stats={};
    try {
        CancelCheck cancel{cancelled,context};cancel.poll();
        std::vector<Vec> p,d;std::vector<Face> f,df;
        if(!load(positions,vertex_count,faces,face_count,p,f,cancel)||
           !load(dense_positions,dense_vertex_count,dense_faces,dense_face_count,d,df,cancel)) return 2;
        const auto initial=topology(p,f);
        Box b;for(Vec x:d)b.add(x);Vec origin=b.lo,span=b.hi-b.lo;double scale=std::max({span.x,span.y,span.z});
        if(!std::isfinite(scale)||scale<=0)return 3;
        for(auto &x:p)x=(x-origin)/scale;
        for(auto &x:d)x=(x-origin)/scale;
        cancel.poll();
        auto begin=Clock::now();
        BVH dense(d,df,nullptr,cancel);
        // Collapses remove exactly two faces. Match the approved nearest
        // achievable parity, never exceeding the original capped mesh.
        size_t target=size_t(face_count)*9/10;target+=(face_count-target)%2;
        stats->target_faces=uint32_t(target);
        {Reducer reducer(p,f,dense,cancel,*stats);reducer.run(target);}
        stats->reduce_seconds=elapsed(begin);
        auto flipStart=Clock::now();flips(p,f,dense,cancel,*stats);stats->flip_seconds=elapsed(flipStart);
        cancel.poll();
        // Audit in actual float32 output coordinates, not only local doubles.
        for(auto &x:p){Vec v=x*scale+origin;x={float(v.x),float(v.y),float(v.z)};if(!x.finite())return 3;}
        if(p.size()<3||f.empty()||p.size()>vertex_count||f.size()>face_count||!(topology(p,f)==initial))return 3;
        cancel.poll();
        for(size_t i=0;i<p.size();i++){out_positions[3*i]=float(p[i].x);out_positions[3*i+1]=float(p[i].y);out_positions[3*i+2]=float(p[i].z);}
        for(size_t i=0;i<f.size();i++)for(int j=0;j<3;j++)out_faces[3*i+j]=f[i][j];
        stats->output_vertices=uint32_t(p.size());stats->output_faces=uint32_t(f.size());
        return 0;
    } catch(const Cancelled&) {return 1;} catch(...) {return 3;}
}
