#pragma once
#include "visibility.cuh"

namespace sg {
// On a fixed ordered ray every linear observation is affine in one absorption.
// The log-peak derivative is exactly the change from deleting that contribution.
struct RayCost {
    float support=1.f, front=.6f, margin=.25f, colour=12.f;
    float band=1.f, radius=.8f, coverage=.7f, rate=.65f;
    int steps=4, mask=3;
    bool curvature=true;
};
struct Record {
    float3 color;
    float probability, front, offset, mass;
};
HD Record observation(float3 c,float z,float d,float inv){
    float u=(z-d)*inv;
    float h=expf(-.5f*u*u);
    return {c,h,u<0.f?1.f-h:0.f,u,1.f};
}
HD Record added(Record a,Record b,float scale){
    return {a.color+b.color*scale,a.probability+b.probability*scale,
            a.front+b.front*scale,a.offset+b.offset*scale,a.mass+b.mass*scale};
}
HD Record deletion(Record prefix,Record total,Record value,float trans,float a){
    Record diff=added(added(prefix,total,-1.f),value,trans);
    return added(Record{},diff,a/(1.f-a));
}
struct Risk {
    float loss,hit,front,offset,coverage;
};
HD Risk metric(Record v,RayCost cfg){
    float h=fmaxf(v.probability,0.f)+.02f;
    float f=fmaxf(v.front,0.f);
    float excess=fmaxf(0.f,fabsf(v.offset)-cfg.radius*v.mass);
    float slack=fmaxf(0.f,cfg.coverage-v.mass);
    float den=sqrtf(1.f+excess*excess);
    float cost=cfg.support*logf(1.02f/h)+cfg.front*f+
               cfg.margin*(den-1.f+2.f*slack*slack);
    float k=cfg.margin*excess/den;
    return {cost,-cfg.support/h,cfg.front,copysignf(k,v.offset),-k*cfg.radius-4.f*cfg.margin*slack};
}
HD float change(Risk f,Record u){
    return f.hit*u.probability+f.front*u.front+f.offset*u.offset+f.coverage*u.mass;
}
HD float scale_estimate(Risk h,Record total,Record move,RayCost cfg,float grad){
    if(!cfg.curvature)return fabsf(grad);
    auto after=metric(added(total,move,-1.f),cfg);
    // Twice the excess over a linear prediction at the fully suppressed endpoint.
    return 2.f*fmaxf(0.f,after.loss-h.loss+grad)+fabsf(grad);
}

__global__ void removal_evidence(const Gaussian *g,const Projected *pr,const int *ids,
        const int2 *ranges,const RGB *images,const uint16_t *depths,Optical *out,int n,RayCost cfg){
    int cell=blockIdx.x;
    int x=cell%COLS*TILE+threadIdx.x%TILE;
    int y=cell%AREA/COLS*TILE+threadIdx.x/TILE;
    int address=(cell/AREA)*PIXELS+y*W+x;
    int2 list=ranges[cell];
    float d=depth(depths[address]);
    float inv=d>0.f?1.f/(fminf(.15f,.025f+.008f*d*d)*cfg.band):0.f;
    Record total{},prefix{};
    float trans=1.f;
    int end=list.x;
    for(int j=list.x;j<list.y;++j){
        int k=ids[j],i=k%n;
        float a=opacity(pr[k],g[i].alpha,x,y);
        if(a<1.f/255.f)continue;
        float next=trans*(1.f-a);
        if(next<.0001f)break;
        total=added(total,observation(g[i].rgb,pr[k].depth,d,inv),a*trans);
        trans=next;end=j+1;
    }
    total.color=total.color+v3(.05f,.05f,.05f)*trans;
    float3 error=total.color-convert(images[address]);
    Risk h=metric(total,cfg);
    trans=1.f;
    for(int j=list.x;j<end;++j){
        int k=ids[j],i=k%n;
        float a=opacity(pr[k],g[i].alpha,x,y);
        if(a<1.f/255.f)continue;
        Record value=observation(g[i].rgb,pr[k].depth,d,inv);
        Record move=deletion(prefix,total,value,trans,a);
        float b=radial_response(pr[k],x,y);
        float grad=d>0.f?change(h,move):0.f;
        float diag=d>0.f?scale_estimate(h,total,move,cfg,grad):0.f;
        float mass=a*trans;
        grad+=cfg.colour*dot(move.color,error);
        diag+=cfg.colour*dot(move.color,move.color)/fmaxf(mass,1.e-8f);
        Optical *o=out+i;
        atomicAdd(&o->gradient.x,grad);atomicAdd(&o->gradient.y,grad*b);
        atomicAdd(&o->metric.x,diag);atomicAdd(&o->metric.y,diag*b);atomicAdd(&o->metric.z,diag*b*b);
        atomicAdd(&o->rgb.x,mass*error.x);atomicAdd(&o->rgb.y,mass*error.y);
        atomicAdd(&o->rgb.z,mass*error.z);atomicAdd(&o->rgb.w,mass);
        prefix=added(prefix,value,mass);
        trans*=1.f-a;
    }
}

inline void removal_fit(Buffer<Gaussian>& field,const Cam *poses,const RGB *pixels,
                        const uint16_t *depths,int frames,KMat K,RayCost cfg){
    if(cfg.steps==0)return;
    int n=int(field.count);
    Buffer<Gaussian> prior(n);
    Buffer<Optical> stats(n);
    CUDA(cudaMemcpy(prior.ptr,field.ptr,n*sizeof(Gaussian),cudaMemcpyDeviceToDevice));
    Visibility opt;
    opt.rate=cfg.rate;opt.mask=cfg.mask;
    visit_views(field,poses,frames,K,cfg.steps,[&](int){stats.zero();},
        [&](Projected *p,int *ids,int2 *ranges,int start,int m){
            removal_evidence<<<m*AREA,TILE*TILE>>>(field.ptr,p,ids,ranges,
                pixels+start*PIXELS,depths+start*PIXELS,stats.ptr,n,cfg);
        },[&](int){
            change_optics<<<blocks(n),BLOCK>>>(field.ptr,prior.ptr,stats.ptr,n,opt);
        });
}
} // namespace sg
