#pragma once
#include "colour.cuh"

namespace sg {
// Eliminate a shared ray color on a subset of observed surface contributions.
// Mode 0 uses all visible contributors, 1 selects the measured depth band,
// and 2 also protects high-frequency image neighborhoods.
struct Consensus {
    int steps=0, mode=2;
    float strength=1.f;
};

__device__ inline float eligibility(float d,float z,int mode){
    if(!mode)return 1.f;
    if(d==0.f)return 0.f;
    float sigma=fminf(.20f,.035f+.012f*d*d);
    return expf(-.5f*square((z-d)/sigma));
}

__global__ void color_equations(const Gaussian *fields,const Projected *model,const int *ids,
                                 const int2 *ranges,const RGB *truth,const uint16_t *depths,
                                 float4 *updates,int n,Consensus arg){
    int cell=blockIdx.x;
    int x=cell%COLS*TILE+threadIdx.x%TILE;
    int y=cell%AREA/COLS*TILE+threadIdx.x/TILE;
    int address=(cell/AREA)*PIXELS+y*W+x;
    int2 interval=ranges[cell];
    float3 color=zero(),mu=zero();
    float d=depth(depths[address]);
    float trans=1.f,normalizer=0.f;
    int last=interval.x;
    float3 observed=convert(truth[address]);
    float lambda=arg.strength;
    if(arg.mode==2 && x>0 && x<W-1 && y>0 && y<H-1){
        float3 du=convert(truth[address+1])-convert(truth[address-1]);
        float3 dv=convert(truth[address+W])-convert(truth[address-W]);
        lambda/=1.f+32.f*(dot(du,du)+dot(dv,dv));
    }
    for(int j=interval.x;j<interval.y;j++){
        int k=ids[j];
        const auto &g=fields[k%n];
        float a=opacity(model[k],g.alpha,x,y);
        if(a<1.f/255.f)continue;
        float next=trans*(1.f-a);
        if(next<.0001f)break;
        float w=trans*a;
        float v=w*eligibility(d,model[k].depth,arg.mode);
        color=color+g.rgb*w;
        mu=mu+g.rgb*v;normalizer+=v;
        trans=next;last=j+1;
    }
    float3 error=color+v3(.05f,.05f,.05f)*trans-observed;
    mu=mu/fmaxf(normalizer,1.e-20f);
    trans=1.f;
    for(int j=interval.x;j<last;j++){
        int k=ids[j],i=k%n;
        float a=opacity(model[k],fields[i].alpha,x,y);
        if(a<1.f/255.f)continue;
        float w=trans*a,v=w*eligibility(d,model[k].depth,arg.mode);
        float3 gradient=error*w+(fields[i].rgb-mu)*(lambda*v);
        float major=w+fmaxf(0.f,lambda-1.f)*v;
        float4 *q=updates+i;
        atomicAdd(&q->x,gradient.x);atomicAdd(&q->y,gradient.y);
        atomicAdd(&q->z,gradient.z);atomicAdd(&q->w,major);
        trans*=1.f-a;
    }
}

inline void consensus(Buffer<Gaussian> &field,const Cam *poses,const RGB *images,
                      const uint16_t *depths,int frames,KMat K,Consensus arg){
    if(!arg.steps)return;
    int n=int(field.count);
    Buffer<float3> initial(n);
    Buffer<float4> changes(n);
    get_prior<<<blocks(n),BLOCK>>>(field.ptr,initial.ptr,n);
    visit_views(field,poses,frames,K,arg.steps,[&](int){changes.zero();},
        [&](Projected *p,int *ids,int2 *ranges,int start,int m){
            color_equations<<<m*AREA,TILE*TILE>>>(field.ptr,p,ids,ranges,images+start*PIXELS,
                                                  depths+start*PIXELS,changes.ptr,n,arg);
        },[&](int){
            apply_colour<<<blocks(n),BLOCK>>>(field.ptr,initial.ptr,changes.ptr,n);
        });
}
} // namespace sg
