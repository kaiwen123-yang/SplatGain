#pragma once
#include "types.cuh"
#include <cub/cub.cuh>
#include <climits>

namespace sg {
constexpr int TILE=8, COLS=W/TILE, ROWS=H/TILE, AREA=COLS*ROWS, VIEWS=6;
static_assert(W%TILE==0&&H%TILE==0);
// A 640 x 480 view has 4,800 tiles. Sorting the original 12 region bits
// aliases the last ones with the first ones, even in a one-image batch.
constexpr int KEY_BITS=(VIEWS*AREA<=4096)?44:48;
static_assert(VIEWS*AREA<=(1<<(KEY_BITS-32)));
struct Projected {
    float x,y,depth,A,B,C;
    int4 cells;
};

// For two equal tangent scales the covariance is s^2 (I - .96 nn^T).
// Evaluate its 2 x 2 projection directly. Integer coordinates refer to pixel centres.
template<int Divisor=VARIANCE_DIVISOR>
__global__ void footprint(const Gaussian *field,const Cam *poses,Projected *projected,
                          int *count,KMat K,int n,int total) {
    static_assert(Divisor==16||Divisor==4||Divisor==1,"unknown pixel variance");
    int k=blockIdx.x*BLOCK+threadIdx.x;
    if(k>=total)return;
    const Gaussian &g=field[k%n];
    const Cam &cam=poses[k/n];
    count[k]=0;
    if(g.alpha<1.f/255.f)return;
    float3 p=inverse_rotate(cam,g.p-cam.t);
    if(!(p.z>.05f))return;
    float u=p.x/p.z,v=p.y/p.z;
    float x=K.fx*u+K.cx,y=K.fy*v+K.cy;
    float sx=K.fx*g.width/p.z,sy=K.fy*g.width/p.z;
    // Clamp perspective derivatives far outside the image, keeping the true footprint centre.
    float ex=.15f*W, ey=.15f*H;
    u=clamp(u,(-ex-K.cx-.5f)/K.fx,(W+ex-K.cx-.5f)/K.fx);
    v=clamp(v,(-ey-K.cy-.5f)/K.fy,(H+ey-K.cy-.5f)/K.fy);
    float3 a=inverse_rotate(cam,g.n);
    float q=a.x-u*a.z,r=a.y-v*a.z;
    float xx=sx*sx*(1.f+u*u-.96f*q*q)+.09f/Divisor;
    float yy=sy*sy*(1.f+v*v-.96f*r*r)+.09f/Divisor;
    float xy=sx*sy*(u*v-.96f*q*r);
    float det=xx*yy-xy*xy;
    if(!(det>1.e-12f&&xx>0.f&&yy>0.f))return;
    float radius=sqrtf(fmaxf(0.f,2.f*logf(g.alpha*255.f)));
    float rx=radius*sqrtf(xx),ry=radius*sqrtf(yy);
    if(x+rx<0.f||y+ry<0.f||x-rx>=W||y-ry>=H)return;
    int l=max(0,int(floorf((x-rx)/TILE))),u0=max(0,int(floorf((y-ry)/TILE)));
    int h=min(COLS,int(floorf((x+rx)/TILE))+1),v0=min(ROWS,int(floorf((y+ry)/TILE))+1);
    if(h<=l||v0<=u0)return;
    count[k]=(h-l)*(v0-u0);
    projected[k]={x,y,p.z,yy/det,-xy/det,xx/det,make_int4(l,u0,h,v0)};
}

__global__ void enumerate(const Projected *model,const int *cumulative,uint64_t *keys,
                          int *indices,int n,int total){
    int k=blockIdx.x*BLOCK+threadIdx.x;
    if(k>=total||cumulative[k]==cumulative[k+1])return;
    const Projected &p=model[k];
    int j=cumulative[k];
    for(int y=p.cells.y;y<p.cells.w;y++)for(int x=p.cells.x;x<p.cells.z;x++){
        int region=(k/n)*AREA+y*COLS+x;
        keys[j]=(uint64_t(region)<<32)|__float_as_uint(p.depth);
        indices[j]=k;
        j++;
    }
}

__global__ void segments(const uint64_t *keys,int count,int2 *ranges) {
    int k=blockIdx.x*BLOCK+threadIdx.x;
    if(k>=count)return;
    int i=int(keys[k]>>32);
    if(k==0||int(keys[k-1]>>32)!=i)ranges[i].x=k;
    if(k==count-1||int(keys[k+1]>>32)!=i)ranges[i].y=k+1;
}

__device__ inline float opacity(const Projected &p,float peak,int x,int y){
    float dx=x-p.x,dy=y-p.y;
    float rho=.5f*(p.A*dx*dx+p.C*dy*dy)+p.B*dx*dy;
    if(rho<0.f||rho>5.55f)return 0.f;
    return fminf(.999f,peak*expf(-rho));
}

// Fixed geometry. Repeat the same visibility traversal to accumulate both
// the three residual gradients and the scalar diagonal upper bound.
__global__ void accumulate(const Gaussian *fields,const Projected *model,const int *ids,
                    const int2 *ranges,const RGB *truth,float4 *updates,int n){
    int cell=blockIdx.x;
    int x=(cell%COLS)*TILE+threadIdx.x%TILE;
    int y=(cell%AREA/COLS)*TILE+threadIdx.x/TILE;
    int address=(cell/AREA)*PIXELS+y*W+x;
    int2 interval=ranges[cell];
    float3 estimate=zero();
    float trans=1.f;
    int last=interval.x;
    for(int j=interval.x;j<interval.y;j++){
        int k=ids[j],index=k%n;
        float a=opacity(model[k],fields[index].alpha,x,y);
        if(a<1.f/255.f)continue;
        float next=trans*(1.f-a);
        if(next<.0001f)break;
        estimate=estimate+fields[index].rgb*(a*trans);
        trans=next;
        last=j+1;
    }
    float3 err=estimate+v3(.05f,.05f,.05f)*trans-convert(truth[address]);
    trans=1.f;
    for(int j=interval.x;j<last;j++){
        int k=ids[j],index=k%n;
        float a=opacity(model[k],fields[index].alpha,x,y);
        if(a<1.f/255.f)continue;
        float weight=a*trans;
        float4 *u=updates+index;
        atomicAdd(&u->x,weight*err.x);
        atomicAdd(&u->y,weight*err.y);
        atomicAdd(&u->z,weight*err.z);
        atomicAdd(&u->w,weight);
        trans*=1.f-a;
    }
}

__global__ void apply_colour(Gaussian *g,const float3 *prior,const float4 *updates,int n) {
    int j=blockIdx.x*BLOCK+threadIdx.x;
    if(j>=n)return;
    float4 q=updates[j];
    float3 old=g[j].rgb;
    float3 gradient=v3(q.x,q.y,q.z)+(old-prior[j])*.025f;
    float3 c=old-gradient/(q.w+.025f);
    g[j].rgb=v3(clamp(c.x,0.f,1.f),clamp(c.y,0.f,1.f),clamp(c.z,0.f,1.f));
}

__global__ void get_prior(const Gaussian *g,float3 *p,int n){
    int j=blockIdx.x*BLOCK+threadIdx.x;
    if(j<n)p[j]=g[j].rgb;
}

// Reuse the exact projection, clipping, radix ordering and binning for all ray objectives.
template<int Divisor=VARIANCE_DIVISOR,class Begin,class Consumer,class End>
inline void visit_views(Buffer<Gaussian> &field,const Cam *poses,int frames,KMat K,int steps,
                        Begin begin,Consumer consume,End finish){
    int n=static_cast<int>(field.count);
    // At most n * batch * AREA intersections, including worst-case huge projected splats.
    ensure(n>0 && int64_t(n)*AREA<=INT_MAX,"field too large for the tile index");
    int batch=std::min({VIEWS,frames,INT_MAX/(n*AREA)});
    ensure(batch>=1,"field too large for the tile index");
    Buffer<Projected> proj(n*batch);
    Buffer<int> counts(n*batch+1),offsets(n*batch+1);
    Buffer<int2> ranges(AREA*batch);
    Buffer<uint64_t> key,ordered;
    Buffer<int> index,sorted;
    size_t scan_bytes=0;
    CUDA(cub::DeviceScan::ExclusiveSum(nullptr,scan_bytes,counts.ptr,offsets.ptr,n*batch+1));
    Buffer<unsigned char> scan(scan_bytes),workspace;

    for(int it=0;it<steps;it++){
        begin(it);
        for(int start=0;start<frames;start+=batch){
            int m=std::min(batch,frames-start);
            int points=n*m;
            footprint<Divisor><<<blocks(points),BLOCK>>>(field.ptr,poses+start,proj.ptr,counts.ptr,K,n,points);
            CUDA(cudaMemset(counts.ptr+points,0,sizeof(int)));
            CUDA(cub::DeviceScan::ExclusiveSum(scan.ptr,scan_bytes,counts.ptr,offsets.ptr,points+1));
            int sz=0;
            CUDA(cudaMemcpy(&sz,offsets.ptr+points,sizeof(int),cudaMemcpyDeviceToHost));
            ensure(sz>=0&&sz<=90000000,"unexpected tile count");
            if(!sz)continue;
            if(size_t(sz)>key.count){
                size_t reserve=size_t(sz)+size_t(sz)/4+1024;
                key.reset(reserve);ordered.reset(reserve);index.reset(reserve);sorted.reset(reserve);
            }
            enumerate<<<blocks(points),BLOCK>>>(proj.ptr,offsets.ptr,key.ptr,index.ptr,n,points);
            size_t bytes=0;
            CUDA(cub::DeviceRadixSort::SortPairs(nullptr,bytes,key.ptr,ordered.ptr,index.ptr,sorted.ptr,sz,0,KEY_BITS));
            if(bytes>workspace.count)workspace.reset(bytes);
            CUDA(cub::DeviceRadixSort::SortPairs(workspace.ptr,bytes,key.ptr,ordered.ptr,index.ptr,sorted.ptr,sz,0,KEY_BITS));
            ranges.zero();
            segments<<<blocks(sz),BLOCK>>>(ordered.ptr,sz,ranges.ptr);
            consume(proj.ptr,sorted.ptr,ranges.ptr,start,m);
            CUDA(cudaGetLastError());
        }
        finish(it);
        CUDA(cudaGetLastError());
    }
}

inline void tint(Buffer<Gaussian> &field,const Cam *poses,const RGB *pixels,
                 int frames,KMat K,int steps){
    if(steps==0)return;
    int n=static_cast<int>(field.count);
    Buffer<float3> prior(n);
    Buffer<float4> update(n);
    get_prior<<<blocks(n),BLOCK>>>(field.ptr,prior.ptr,n);
    visit_views(field,poses,frames,K,steps,[&](int){update.zero();},
        [&](Projected *p,int *ids,int2 *ranges,int start,int m){
            accumulate<<<m*AREA,TILE*TILE>>>(field.ptr,p,ids,ranges,pixels+start*PIXELS,update.ptr,n);
        },[&](int){
            apply_colour<<<blocks(n),BLOCK>>>(field.ptr,prior.ptr,update.ptr,n);
        });
}
} // namespace sg
