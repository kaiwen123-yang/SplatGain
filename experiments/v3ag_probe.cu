// One actual CUDA tile. Independent CPU finite differences use only the inputs printed here.
#include "visibility.cuh"
#ifdef SG_RANGE_PROBE
#include "range.cuh"
#elif defined(SG_ORDERED_PROBE)
#include "ordered.cuh"
#endif
#include <iostream>
#include <iomanip>

int main(){
    using namespace sg;
    constexpr int n=4;
    Gaussian g[n]{};
    Projected projections[n]{};
    float z[n]={1.72f,1.985f,2.035f,2.4f};
    float r[n]={1.1f,1.8f,2.2f,1.6f};
    float alpha[n]={.38f,.59f,.54f,.77f};
    int id[n]={0,1,2,3};
    int2 cells[1]={make_int2(0,n)};
    for(int i=0;i<n;i++){
        g[i].p=v3(0,0,z[i]);
        g[i].alpha=alpha[i];g[i].width=r[i];
        g[i].rgb=v3(.12f+.2f*i,.65f-.14f*i,.22f+.06f*i);
        float A=1.f/(r[i]*r[i]+.09f/16.f);
        projections[i]={2.2f+.62f*i,3.4f-.25f*i,z[i],A,0.f,A,{}};
    }
    RGB rgb[W*TILE]{};
    uint16_t zref[W*TILE]{};
    for(int y=0;y<TILE;y++)for(int x=0;x<TILE;x++){
        rgb[y*W+x]={uint8_t(55+13*x),uint8_t(85+8*y),105};
        zref[y*W+x]=x==0?0:(x<4?10000:8800);
    }
    Buffer<Gaussian> field(n);field.put(g);
    Buffer<Projected> model(n);model.put(projections);
    Buffer<int2> ranges(1);ranges.put(cells);
    Buffer<int> indices(n);indices.put(id);
    Buffer<RGB> colors(W*TILE);colors.put(rgb);
    Buffer<uint16_t> measurements(W*TILE);measurements.put(zref);
    Buffer<Optical> results(n);
    for(int a=0;a<3;a++){
        results.zero();
#ifdef SG_RANGE_PROBE
        RangeProfile cfg;
        if(!a)cfg.weight=0.f;
        if(a==1)cfg.colour=0.f;
        survival_evidence<<<1,TILE*TILE>>>(field.ptr,model.ptr,indices.ptr,ranges.ptr,
                                           colors.ptr,measurements.ptr,results.ptr,n,cfg);
#elif defined(SG_ORDERED_PROBE)
        RayCost cost;
        if(!a)cost.front=cost.support=cost.margin=0.f;
        if(a==1)cost.colour=0.f;
        removal_evidence<<<1,TILE*TILE>>>(field.ptr,model.ptr,indices.ptr,ranges.ptr,
                                           colors.ptr,measurements.ptr,results.ptr,n,cost);
#else
        Visibility opt;
        opt.weight=a==0?0.f:1.f;opt.photo=a==1?0.f:12.f;
        visibility_evidence<<<1,TILE*TILE>>>(field.ptr,model.ptr,indices.ptr,ranges.ptr,
                                             colors.ptr,measurements.ptr,results.ptr,n,opt);
#endif
        CUDA(cudaGetLastError());
        Optical host[n];
        results.get(host);
        for(int i=0;i<n;i++){
            auto &o=host[i];
            auto step=local_step(o,3,1.f);
            std::cout<<std::setprecision(12)<<a<<" "<<i<<" "<<o.gradient.x<<" "<<o.gradient.y
                     <<" "<<o.metric.x<<" "<<o.metric.y<<" "<<o.metric.z<<" "<<step.x<<" "<<step.y<<"\n";
        }
    }
}
