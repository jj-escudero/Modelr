#include "uv_bake.h"
#include "voxel_pbr_sampler.h"
#include "tri_bvh.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <fstream>
#include <iomanip>
#include <string>
namespace trellis { namespace { using detail::VoxSampler;
void dilate_full(std::vector<uint8_t>& base, std::vector<uint8_t>& mr, std::vector<uint8_t>& mask, int T) {
    std::vector<int> queue;
    queue.reserve((size_t)T * T / 4);
    for (int y = 0; y < T; ++y) for (int x = 0; x < T; ++x)
        if (mask[(size_t)y*T + x]) queue.push_back(y*T + x);
    static const int DX[4] = {1, -1, 0, 0}, DY[4] = {0, 0, 1, -1};
    for (size_t qi = 0; qi < queue.size(); ++qi) {
        const int t = queue[qi], x = t % T, y = t / T;
        for (int d = 0; d < 4; ++d) {
            const int xx = x + DX[d], yy = y + DY[d];
            if (xx < 0 || yy < 0 || xx >= T || yy >= T) continue;
            const size_t s = (size_t)yy*T + xx;
            if (mask[s]) continue;
            for (int c = 0; c < 4; ++c) { base[4*s+c] = base[4*(size_t)t+c]; mr[4*s+c] = mr[4*(size_t)t+c]; }
            mask[s] = 1;
            queue.push_back((int)s);
        }
    }
}

}
PresetUvBakeStats bake_preset_uv_audited(BakedMesh& mesh, const VoxelPbr& vox, const std::string& prefix) {
    if (!vox.ok() || !vox.feats || vox.feats->size() != vox.coords->size()*6 ||
        mesh.T < 128 || mesh.T > 4096 || mesh.verts.empty() || mesh.verts.size()%3 ||
        mesh.uv.size()*3 != mesh.verts.size()*2 || mesh.faces.empty() || mesh.faces.size()%3)
        throw std::invalid_argument("Invalid preset UV bake input");
    for (float x : mesh.verts) if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite preset position");
    for (float x : mesh.uv) if (!std::isfinite(x) || x < 0 || x > 1) throw std::invalid_argument("Invalid preset UV");
    for (int32_t x : mesh.faces) if (x < 0 || size_t(x) >= mesh.verts.size()/3)
        throw std::invalid_argument("Invalid preset face index");
    const int T = mesh.T;
    mesh.base.assign(size_t(T)*T*4, 0);
    mesh.mr.assign(size_t(T)*T*4, 0);
    std::vector<uint8_t> inside(size_t(T)*T, 0), written(size_t(T)*T, 0);
    VoxSampler sampler(vox);
    PresetUvBakeStats stats;
    std::vector<uint8_t> support(size_t(T)*T,0), strict_hits(size_t(T)*T,0);
    std::vector<double> distances;
    size_t projected_direct=0, projected_fallback=0, projected_missing=0;
    auto u8 = [](float x) { x=std::clamp(x*255.f,0.f,255.f); return uint8_t(x); };
    for (size_t f=0; f<mesh.faces.size()/3; ++f) {
        const int32_t* id=&mesh.faces[3*f];
        float px[3],py[3];
        for (int j=0; j<3; ++j) {
            px[j]=mesh.uv[2*id[j]]*T;
            py[j]=mesh.uv[2*id[j]+1]*T;
        }
        const float d=(py[1]-py[2])*(px[0]-px[2])+(px[2]-px[1])*(py[0]-py[2]);
        if (std::abs(d)<1e-12f) throw std::invalid_argument("Degenerate preset UV triangle");
        const int x0=std::max(0,int(std::floor(std::min({px[0],px[1],px[2]}))));
        const int y0=std::max(0,int(std::floor(std::min({py[0],py[1],py[2]}))));
        const int x1=std::min(T-1,int(std::ceil(std::max({px[0],px[1],px[2]}))));
        const int y1=std::min(T-1,int(std::ceil(std::max({py[0],py[1],py[2]}))));
        for (int y=y0; y<=y1; ++y) for (int x=x0; x<=x1; ++x) {
            const float fx=x+.5f,fy=y+.5f;
            const float w0=((py[1]-py[2])*(fx-px[2])+(px[2]-px[1])*(fy-py[2]))/d;
            const float w1=((py[2]-py[0])*(fx-px[2])+(px[0]-px[2])*(fy-py[2]))/d;
            const float w2=1-w0-w1;
            if (w0<-.001f || w1<-.001f || w2<-.001f) continue;
            const size_t t=size_t(y)*T+x;
            inside[t]=1;
            if (w0>1e-6f && w1>1e-6f && w2>1e-6f && strict_hits[t]<255) ++strict_hits[t];
            float p[3]{};
            for (int k=0; k<3; ++k)
                p[k]=w0*mesh.verts[3*id[0]+k]+w1*mesh.verts[3*id[1]+k]+w2*mesh.verts[3*id[2]+k];
            const float* sample_point=p;
            TriBvh::Hit source_hit;
            if (vox.snap) {
                source_hit=vox.snap->closest(p);
                if (source_hit.face<0) continue;
                ++stats.projected_samples;
                const double distance=std::sqrt(double(source_hit.dist2));
                distances.push_back(distance);
                stats.maximum_source_distance=std::max(stats.maximum_source_distance,distance);
                stats.projected_samples_above_0_008+=distance>0.008;
                sample_point=source_hit.point;
            }
            float sample[6], diagnostic[6];
            const bool direct=sampler.trilinear(sample_point,diagnostic);
            if (!sampler.sample(sample_point,sample)) {++projected_missing; continue;}
            if (direct) ++projected_direct; else ++projected_fallback;
            support[t]=direct?1:2;
            mesh.base[4*t]=u8(sample[0]);mesh.base[4*t+1]=u8(sample[1]);
            mesh.base[4*t+2]=u8(sample[2]);mesh.base[4*t+3]=u8(sample[5]);
            mesh.mr[4*t]=0;mesh.mr[4*t+1]=u8(sample[4]);
            mesh.mr[4*t+2]=u8(sample[3]);mesh.mr[4*t+3]=255;
            written[t]=1;
        }
    }
    for (size_t t=0; t<inside.size(); ++t) {
        stats.covered_texels+=written[t]!=0;
        stats.missing_voxel_texels+=inside[t] && !written[t];
    }
    if (!stats.covered_texels) throw std::runtime_error("No preset UV texels sampled from PBR volume");
    size_t direct_texels=0, fallback_texels=0, overlaps=0;
    for(size_t t=0;t<inside.size();++t) {
        if(inside[t]&&!written[t]) support[t]=3;
        direct_texels+=support[t]==1; fallback_texels+=support[t]==2; overlaps+=strict_hits[t]>1;
    }
    auto dump=[&](const std::string& path,const std::vector<uint8_t>& v) {
        std::ofstream f(path,std::ios::binary); f.write(reinterpret_cast<const char*>(v.data()),v.size());
        if(!f) throw std::runtime_error("Failed diagnostic write");
    };
    dump(prefix+"-coverage.raw",support); dump(prefix+"-strict-hits.raw",strict_hits);
    std::sort(distances.begin(),distances.end());
    auto quantile=[&](double q){return distances.empty()?0.:distances[size_t(q*(distances.size()-1))];};
    std::ofstream f(prefix+"-audit.json"); f<<std::setprecision(12)
      <<"{\n  \"atlas_size\": "<<T<<",\n  \"covered\": "<<stats.covered_texels
      <<",\n  \"missing\": "<<stats.missing_voxel_texels<<",\n  \"direct_trilinear_texels\": "<<direct_texels
      <<",\n  \"voxel_fallback_texels\": "<<fallback_texels<<",\n  \"strict_overlap_texels\": "<<overlaps
      <<",\n  \"projected_samples\": "<<stats.projected_samples<<",\n  \"projected_samples_above_0_008\": "<<stats.projected_samples_above_0_008
      <<",\n  \"sample_calls_direct\": "<<projected_direct<<",\n  \"sample_calls_fallback\": "<<projected_fallback<<",\n  \"sample_calls_missing\": "<<projected_missing
      <<",\n  \"snap_distance_p50\": "<<quantile(.5)<<",\n  \"snap_distance_p95\": "<<quantile(.95)<<",\n  \"snap_distance_p99\": "<<quantile(.99)
      <<",\n  \"snap_distance_max\": "<<stats.maximum_source_distance<<"\n}\n";
    if(!f) throw std::runtime_error("Failed audit report write");
    dilate_full(mesh.base,mesh.mr,written,T);
    return stats;
}

}
