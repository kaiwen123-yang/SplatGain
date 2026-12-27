#pragma once
#include "visibility.cuh"
#include <array>
#include <string>

namespace sg {
// Integrate the squared difference between the ray survival curve and a
// measured termination step. All abscissae use a Laplace CDF centred at d.
// The pixel colour, terminal mass and ordered prefix share one traversal.
struct RangeProfile {
    int warm=3,steps=6,mask=3,ordinary=0;
    float scale=1.5f,early=2.f,tail=.25f,weight=4.f,colour=12.f,rate=1.f;
};
inline const std::array<std::string,18> range_profiles={
    "cdf","cdf_one","cdf_many","cdf_only","cdf_notail","cdf_even","cdf_front",
    "cdf_narrow","cdf_wide","cdf_light","cdf_heavy","cdf_peak","cdf_width","cdf_tint",
    "cdf_short","cdf_cautious","cdf_depth","cdf_fast"
};
inline bool supported_profile(const std::string &s){
    return std::find(range_profiles.begin(),range_profiles.end(),s)!=range_profiles.end();
}
inline RangeProfile range_profile(const std::string& s){
    RangeProfile c;
    if(s=="cdf_one")c.warm=5;
    else if(s=="cdf_many")c.warm=1;
    else if(s=="cdf_only")c.warm=0;
    else if(s=="cdf_notail")c.tail=0.f;
    else if(s=="cdf_even")c.early=1.f;
    else if(s=="cdf_front")c.early=4.f;
    else if(s=="cdf_narrow")c.scale=.67f;
    else if(s=="cdf_wide")c.scale=3.f;
    else if(s=="cdf_light")c.weight=1.f;
    else if(s=="cdf_heavy")c.weight=12.f;
    else if(s=="cdf_peak")c.mask=1;
    else if(s=="cdf_width")c.mask=2;
    else if(s=="cdf_tint")c.ordinary=3;
    else if(s=="cdf_short")c.steps=5;
    else if(s=="cdf_cautious")c.rate=.5f;
    else if(s=="cdf_depth")c.colour=0.f;
    else if(s=="cdf_fast"){c.steps=4;c.warm=2;}
    else ensure(s=="cdf","unknown range optimization");
    return c;
}

struct RangeSum {
    float near,late,major;
};
HD float depth_coordinate(float z,float d,float inv){
    float h=.5f*expf(-fabsf(z-d)*inv);
    return z<=d?h:1.f-h;
}
HD RangeSum section(float begin,float end,float trans,float speed,float early){
    float front=early*fmaxf(0.f,fminf(end,.5f)-begin);
    float behind=fmaxf(0.f,end-fmaxf(begin,.5f));
    return {front*trans*(1.f-trans),behind*trans*trans,(front+behind)*trans*trans*speed};
}
HD RangeSum increment(RangeSum a,RangeSum b){
    return {a.near+b.near,a.late+b.late,a.major+b.major};
}
HD RangeSum remaining(RangeSum a,RangeSum b){
    return {fmaxf(a.near-b.near,0.f),fmaxf(a.late-b.late,0.f),fmaxf(a.major-b.major,0.f)};
}

__global__ void survival_evidence(const Gaussian *g,const Projected *pr,const int *ids,
        const int2 *ranges,const RGB *images,const uint16_t *measurement,Optical *out,int n,RangeProfile cfg){
    int cell=blockIdx.x;
    int x=cell%COLS*TILE+threadIdx.x%TILE;
    int y=cell%AREA/COLS*TILE+threadIdx.x/TILE;
    int address=(cell/AREA)*PIXELS+y*W+x;
    int2 list=ranges[cell];
    float d=depth(measurement[address]);
    float inv=1.f/(fminf(.15f,.025f+.008f*d*d)*cfg.scale);
    float trans=1.f,last=0.f,speed=0.f;
    float3 color=zero();
    RangeSum total{};
    int end=list.x;
    for(int j=list.x;j<list.y;j++){
        int k=ids[j];
        const auto &p=pr[k];
        const auto &v=g[k%n];
        float a=opacity(p,v.alpha,x,y);
        if(a<1.f/255.f)continue;
        float next=trans*(1.f-a);
        if(next<.0001f)break;
        if(d>0.f){
            float t=depth_coordinate(p.depth,d,inv);
            total=increment(total,section(last,t,trans,speed,cfg.early));
            last=t;
            speed+=a/(1.f-a);
        }
        color=color+v.rgb*(trans*a);
        trans=next;
        end=j+1;
    }
    total=increment(total,section(last,1.f+cfg.tail,trans,speed,cfg.early));
    color=color+v3(.05f,.05f,.05f)*trans;
    float3 error=color-convert(images[address]),prefix=zero();
    RangeSum seen{};
    trans=1.f;last=0.f;speed=0.f;
    for(int j=list.x;j<end;++j){
        int k=ids[j],i=k%n;
        const auto &p=pr[k];
        const auto &v=g[i];
        float a=opacity(p,v.alpha,x,y);
        if(a<1.f/255.f)continue;
        float r=a/(1.f-a),b=radial_response(p,x,y),mass=trans*a;
        float grad=0.f,diag=0.f;
        if(d>0.f && cfg.weight>0.f){
            float t=depth_coordinate(p.depth,d,inv);
            seen=increment(seen,section(last,t,trans,speed,cfg.early));
            auto tail=remaining(total,seen);
            grad=2.f*cfg.weight*r*(tail.near-tail.late);
            // Cauchy bound on the fixed-list Gauss-Newton term plus a
            // non-negative measure of local log-absorption curvature.
            diag=2.f*cfg.weight*r*tail.major+fabsf(grad)/(1.f-a);
            last=t;
            speed+=r;
        }
        float3 dc=(v.rgb*trans+prefix-color)*r;
        grad+=cfg.colour*dot(dc,error);
        diag+=cfg.colour*dot(dc,dc)/fmaxf(mass,1.e-8f);
        auto o=out+i;
        atomicAdd(&o->gradient.x,grad);atomicAdd(&o->gradient.y,grad*b);
        atomicAdd(&o->metric.x,diag);atomicAdd(&o->metric.y,diag*b);atomicAdd(&o->metric.z,diag*b*b);
        atomicAdd(&o->rgb.x,mass*error.x);atomicAdd(&o->rgb.y,mass*error.y);
        atomicAdd(&o->rgb.z,mass*error.z);atomicAdd(&o->rgb.w,mass);
        trans*=1.f-a;prefix=prefix+v.rgb*mass;
    }
}

inline void range_fit(Buffer<Gaussian>& field,const Cam *poses,const RGB *pixels,
                      const uint16_t *depth,int frames,KMat K,RangeProfile cfg,Visibility base){
    int n=int(field.count),step=0;
    Buffer<Gaussian> prior(n);
    Buffer<Optical> stats(n);
    CUDA(cudaMemcpy(prior.ptr,field.ptr,n*sizeof(Gaussian),cudaMemcpyDeviceToDevice));
    visit_views(field,poses,frames,K,cfg.steps,[&](int it){step=it;stats.zero();},
        [&](Projected *p,int *ids,int2 *ranges,int start,int m){
            if(step<cfg.warm)
                visibility_evidence<<<m*AREA,TILE*TILE>>>(field.ptr,p,ids,ranges,pixels+start*PIXELS,
                                                         depth+start*PIXELS,stats.ptr,n,base);
            else
                survival_evidence<<<m*AREA,TILE*TILE>>>(field.ptr,p,ids,ranges,pixels+start*PIXELS,
                                                       depth+start*PIXELS,stats.ptr,n,cfg);
        },[&](int it){
            Visibility user=base;
            if(it>=cfg.warm){user.mask=cfg.mask;user.rate=cfg.rate;}
            change_optics<<<blocks(n),BLOCK>>>(field.ptr,prior.ptr,stats.ptr,n,user);
        });
}
} // namespace sg
