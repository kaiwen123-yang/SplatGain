#pragma once
#include "colour.cuh"

namespace sg {
// A depth observation prohibits extinction in front, encourages it at the
// surface, and does not penalize the hidden background. Geometry is written
// back to 3D Gaussians. The evaluation renderer is not modified.
struct Visibility {
    int steps=0, mask=3; // mask: bit 0 peak, bit 1 footprint
    float weight=1.f, photo=12.f, rate=1.f, expand=1.f, band=1.f;
};
struct Optical {
    float2 gradient;
    float3 metric;
    float4 rgb;
};
struct RangeWeights {
    float front, hit;
};

HD RangeWeights categories(float normalized){
    float hit=expf(-.5f*square(normalized));
    return {normalized<0.f ? 1.f-hit : 0.f,hit};
}

HD float radial_response(const Projected &p,int x,int y){
    // Log width scales only the physical covariance, not the additive pixel floor.
    float dx=x-p.x,dy=y-p.y;
    float rx=p.A*dx+p.B*dy,ry=p.B*dx+p.C*dy;
    return fmaxf(0.f,dx*rx+dy*ry-(.09f/VARIANCE_DIVISOR)*(square(rx)+square(ry)));
}

HD float3 local_step(const Optical& o,int mask,float rate){
    // Strict positive damping, then a common scale on both proposed increments.
    float a=o.metric.x+.06f,b=o.metric.y,c=o.metric.z+.25f;
    float x=0.f,y=0.f;
    if(mask==3){
        float det=fmaxf(a*c-b*b,.06f*.25f);
        x=(b*o.gradient.y-c*o.gradient.x)/det;
        y=(b*o.gradient.x-a*o.gradient.y)/det;
    }else if(mask==1)x=-o.gradient.x/a;
    else if(mask==2)y=-o.gradient.y/c;
    float scale=rate/fmaxf(1.f,rate*fmaxf(fabsf(x)/.65f,fabsf(y)/.25f));
    return v3(x*scale,y*scale,scale);
}

__global__ void visibility_evidence(const Gaussian *g,const Projected *pr,const int *ids,
        const int2 *ranges,const RGB *images,const uint16_t *measurement,
        Optical *out,int n,Visibility opt){
    int cell=blockIdx.x;
    int x=cell%COLS*TILE+threadIdx.x%TILE;
    int y=cell%AREA/COLS*TILE+threadIdx.x/TILE;
    int address=(cell/AREA)*PIXELS+y*W+x;
    int2 list=ranges[cell];
    float d=depth(measurement[address]);
    float invsigma=1.f/(fminf(.15f,.025f+.008f*d*d)*opt.band);
    float front=0.f,hit=0.f,trans=1.f;
    float3 color=zero();
    int end=list.x;
    bool stopped=false;
    for(int j=list.x;j<list.y;++j){
        int k=ids[j];
        const auto &p=pr[k];
        const auto &v=g[k%n];
        float a=opacity(p,v.alpha,x,y);
        if(a<1.f/255.f)continue;
        if(d>0.f){
            auto w=categories((p.depth-d)*invsigma);
            float tau=-log1pf(-a);
            front+=w.front*tau;
            hit+=w.hit*tau;
        }
        // Past the photometric cutoff we still need evidence for the depth band.
        if(stopped)continue;
        float next=trans*(1.f-a);
        if(next<.0001f){stopped=true;continue;}
        color=color+v.rgb*(trans*a);
        trans=next;end=j+1;
    }
    color=color+v3(.05f,.05f,.05f)*trans;
    float3 error=color-convert(images[address]);
    float reaction=.98f*expf(-hit);
    float supported=reaction/(1.f-reaction);
    float conflict=1.f/(1.f+front/2.f);
    float3 prefix=zero();
    trans=1.f;
    for(int j=list.x;j<list.y;++j){
        int k=ids[j],i=k%n;
        const auto &p=pr[k];
        const auto &v=g[i];
        float a=opacity(p,v.alpha,x,y);
        if(a<1.f/255.f)continue;
        float r=a/(1.f-a),b=radial_response(p,x,y);
        float grad=0.f,diag=0.f;
        if(d>0.f && opt.weight>0.f){
            auto w=categories((p.depth-d)*invsigma);
            float tau=-log1pf(-a);
            grad=opt.weight*(w.front*conflict-w.hit*supported)*r;
            // Diagonal sensitivity estimate, not a guarantee on the nonlinear loss.
            diag=opt.weight*((w.front*conflict+w.hit*supported)*r/(1.f-a)
                  +supported*(1.f+supported)*w.hit*hit*r*r/tau);
        }
        Optical *o=out+i;
        if(j<end){
            float mass=trans*a;
            float3 dc=(v.rgb*trans+prefix-color)*r;
            grad+=opt.photo*dot(dc,error);
            diag+=opt.photo*dot(dc,dc)/fmaxf(mass,1.e-8f);
            atomicAdd(&o->rgb.x,mass*error.x);
            atomicAdd(&o->rgb.y,mass*error.y);
            atomicAdd(&o->rgb.z,mass*error.z);
            atomicAdd(&o->rgb.w,mass);
            prefix=prefix+v.rgb*mass;
            trans*=1.f-a;
        }
        atomicAdd(&o->gradient.x,grad);
        atomicAdd(&o->gradient.y,grad*b);
        atomicAdd(&o->metric.x,diag);
        atomicAdd(&o->metric.y,diag*b);
        atomicAdd(&o->metric.z,diag*b*b);
    }
}

__global__ void change_optics(Gaussian *field,const Gaussian *prior,
                              const Optical *stats,int n,Visibility opt){
    int i=blockIdx.x*BLOCK+threadIdx.x;
    if(i>=n)return;
    auto &q=field[i];
    const auto &ref=prior[i];
    const auto &o=stats[i];
    float3 delta=local_step(o,opt.mask,opt.rate);
    q.alpha=clamp(q.alpha*expf(delta.x),.001f,.98f);
    q.width=ref.width*clamp(q.width/ref.width*expf(delta.y),.28f,2.5f);
    float3 grad=v3(o.rgb.x,o.rgb.y,o.rgb.z)+(q.rgb-ref.rgb)*.025f;
    float3 c=q.rgb-grad/(o.rgb.w+.025f);
    q.rgb=v3(clamp(c.x,0.f,1.f),clamp(c.y,0.f,1.f),clamp(c.z,0.f,1.f));
}

inline void visibility_fit(Buffer<Gaussian>& field,const Cam *poses,const RGB *pixels,
                           const uint16_t *depth,int frames,KMat K,Visibility opt){
    if(opt.steps==0)return;
    int n=int(field.count);
    Buffer<Gaussian> prior(n);
    Buffer<Optical> stats(n);
    CUDA(cudaMemcpy(prior.ptr,field.ptr,n*sizeof(Gaussian),cudaMemcpyDeviceToDevice));
    visit_views(field,poses,frames,K,opt.steps,[&](int){stats.zero();},
        [&](Projected *p,int *ids,int2 *ranges,int start,int m){
            visibility_evidence<<<m*AREA,TILE*TILE>>>(field.ptr,p,ids,ranges,
                     pixels+start*PIXELS,depth+start*PIXELS,stats.ptr,n,opt);
        },[&](int){
            change_optics<<<blocks(n),BLOCK>>>(field.ptr,prior.ptr,stats.ptr,n,opt);
        });
}
} // namespace sg
