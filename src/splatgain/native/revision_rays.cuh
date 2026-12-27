#pragma once
// Device path for the same 3 paired witnesses and 9 states as the CPU ray table.
// Contributions are grouped by (target pixel, witness pair, source tile) before
// taking a distributional expectation. The cancellation is done in log space.
#include "revision_schur.cuh"
#include <cfloat>

namespace sg::revision {
constexpr int KEY_BITS=16;
static_assert(GROUPS*256<(1<<KEY_BITS));

__device__ inline float measure(const uint16_t *z,int x,int y){
    return (x<0||y<0||x>=W||y>=H)?0.f:depth(z[y*W+x]);
}
__device__ inline bool is_front(float a,float b){
    return a>0.f&&b>0.f&&double(b)-a>.1000001;
}
__global__ void probes(const uint16_t *z,uint8_t *weights){
    int t=blockIdx.x/GROUPS,cell=blockIdx.x%GROUPS,k=threadIdx.x;
    auto plane=z+t*PIXELS;
    __shared__ float pick[2][128];
    __shared__ int best[2][128];
    int i=tile_pixel(cell,k),x=i%W,y=i/W;
    bool regular=false,front=false,flank=false;
    float high=0.f,low=0.f;
    if(k<100){
        float d=plane[i]>=1500&&plane[i]<=40000?depth(plane[i]):0.f;
        if(d>0.f){
            regular=((x+2*t+y/10)%5==2&&(y+t+x/10)%5==2);
            for(int r=1;r<=2;r++)for(int axis=0;axis<4;axis++){
                int u=axis==1?0:(axis==3?-r:r),v=axis==0?0:r;
                float a=measure(plane,x-u,y-v),b=measure(plane,x+u,y+v);
                front|=is_front(d,a)&&is_front(d,b);
                flank|=(is_front(a,d)&&is_front(a,measure(plane,x-2*u,y-2*v)))||
                       (is_front(b,d)&&is_front(b,measure(plane,x+2*u,y+2*v)));
                if(r==1&&axis<=1){
                    if(a>0.f){high=fmaxf(high,a-d);low=fmaxf(low,d-a);}
                    if(b>0.f){high=fmaxf(high,b-d);low=fmaxf(low,d-b);}
                }
            }
            flank=flank&&!front;
        }
    }
    pick[0][k]=front||high>.1000001f?(front?3.f:0.f)+fminf(high,2.f):0.f;
    pick[1][k]=flank||low>.1000001f?(flank?3.f:0.f)+fminf(low,2.f):0.f;
    best[0][k]=best[1][k]=k;
    __syncthreads();
    for(int jump=64;jump;jump>>=1){
        if(k<jump)for(int which=0;which<2;which++){
            auto a=pick[which];auto b=best[which];
            if(a[k+jump]>a[k]||(a[k+jump]==a[k]&&b[k+jump]<b[k])){
                a[k]=a[k+jump];b[k]=b[k+jump];
            }
        }
        __syncthreads();
    }
    if(k<100){
        bool keep=regular;
        for(int j=0;j<2;j++)keep|=best[j][0]==k&&pick[j][0]>0.f;
        weights[t*PIXELS+i]=keep?(front?4:(flank?2:1)):0;
    }
}

template<bool Emit>
__global__ void collect_hits(const Gaussian *g,const Projected *projection,const int *items,const int2 *ranges,
                             const int *owner,const int8_t *subset,const uint16_t *sensor,const uint8_t *selected,
                             int frames,int n,int *size,const int *offsets,uint64_t *key,float2 *contribution){
    int cell=blockIdx.x;
    int x=cell%COLS*TILE+threadIdx.x%TILE;
    int y=cell%AREA/COLS*TILE+threadIdx.x/TILE;
    int q=cell/AREA,at=q*PIXELS+y*W+x;
    if(!selected[at]){
        if(!Emit)size[at]=0;
        return;
    }
    double d=depth(sensor[at]);
    double band=fmin(.1,.025+.008*d*d);
    int len=0;
    for(int j=ranges[cell].x;j<ranges[cell].y;++j){
        int k=items[j],i=k%n;
        const auto& p=projection[k];
        if(p.depth>d+band)break;
        int label=owner[i];
        int choice=subset[q*frames+label/SLOTS];
        if(choice<0)continue;
        float a=opacity(p,g[i].alpha,x,y);
        if(a<1.f/255.f)continue;
        if(Emit){
            int address=offsets[at]+len;
            key[address]=(uint64_t(3*at+choice)<<KEY_BITS)|uint64_t(label/2);
            contribution[address]=make_float2(a,float((p.depth<d-band?0:6)+((label&1)?3:0)));
        }
        len++;
    }
    if(!Emit)size[at]=len;
}

// Consume every splat of one tile once. Never replace E[AB] within a tile by E[A]E[B].
struct Survival {
    float front[9],through[9];
    float4 logarithms;
    int tile;
};
__device__ inline float safe_log(float x){return logf(fmaxf(FLT_MIN,x));}
__device__ inline Survival gather(const uint64_t *key,const float2 *hit,const float *posterior,
                                  int& at,int end){
    uint64_t first=key[at];
    int tag=int(first&((1<<KEY_BITS)-1));
    float tau[12]={};
    do{
        float2 q=hit[at++];
        int b=int(q.y);
        for(int j=0;j<3;j++){
            float rate=b%6==0?(j==0?1.f:(j==1?.55f:.1f)):(j==0?0.f:(j==1?.25f:1.f));
            float a=fminf(.999f,q.x*rate);
            if(a>=1.f/255.f)tau[b+j]-=log1pf(-a);
        }
    }while(at<end&&key[at]==first);
    Survival s;
    s.tile=tag;
    float a=0.f,b=0.f;
    #pragma unroll
    for(int j=0;j<9;j++){
        float t=tau[j/3]+tau[3+j%3];
        s.front[j]=expf(-t);
        s.through[j]=expf(-t-(tau[6+j/3]+tau[9+j%3]));
        a+=posterior[9*tag+j]*s.front[j];
        b+=posterior[9*tag+j]*s.through[j];
    }
    s.logarithms=make_float4(safe_log(a),safe_log(b),safe_log(s.front[0]),safe_log(s.through[0]));
    return s;
}

__global__ void substitute(const uint64_t *key,const float2 *hit,int size,const uint8_t *probe,
                           const float *posterior,float *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=size)return;
    int ray=int(key[i]>>KEY_BITS);
    if(i>0&&int(key[i-1]>>KEY_BITS)==ray)return;
    int end=i+1;
    while(end<size&&int(key[end]>>KEY_BITS)==ray)end++;
    float4 total=make_float4(0.f,0.f,0.f,0.f);
    int j=i;
    while(j<end){
        auto s=gather(key,hit,posterior,j,end).logarithms;
        total.x+=s.x;total.y+=s.y;total.z+=s.z;total.w+=s.w;
    }
    j=i;
    float w=float(probe[ray/3]);
    while(j<end){
        Survival s=gather(key,hit,posterior,j,end);
        auto u=s.logarithms;
        float a=w*expf(fminf(0.f,total.x-u.x)),b=w*expf(fminf(0.f,total.y-u.y));
        float c=w*expf(fminf(0.f,total.z-u.z)),d=w*expf(fminf(0.f,total.w-u.w));
        float *dest=out+37*s.tile;
        for(int k=1;k<9;k++){
            float f=s.front[k]-s.front[0],t=s.through[k]-s.through[0];
            atomicAdd(dest+k,a*f);atomicAdd(dest+9+k,b*t);
            atomicAdd(dest+18+k,c*f);atomicAdd(dest+27+k,d*t);
        }
        atomicAdd(dest+36,w);
    }
}

__global__ void add_exchange(const float *input,float *message,float *price,int n,bool response,bool silence){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const float* x=input+i*37;
    float *m=message+66*i;
    float scale=1.f/(x[36]+8.f);
    for(int k=0;k<18;k++){
        float fixed=x[18+k]*scale,actual=x[k]*scale;
        m[29+k]=silence?0.f:asinhf(8.f*fixed);
        m[47+k]=(response&&!silence)?asinhf(16.f*(actual-fixed)):0.f;
        if(k<9)price[9*i+k]=(x[k]-x[k+9])*scale;
    }
    m[65]=silence?0.f:log1pf(x[36]);
}

inline std::vector<int8_t> neighbours(const RGBD &data){
    int n=int(data.cam.size());
    ensure(n>=7&&n<=256,"the paired witness model expects at least seven sources");
    std::vector<int8_t> lut(n*n,-1);
    for(int i=0;i<n;i++){
        std::vector<std::pair<double,int>> ranking;
        const auto& a=data.cam[i];
        for(int j=0;j<n;j++)if(j!=i){
            const auto& b=data.cam[j];
            double x=double(a.t.x)-b.t.x,y=double(a.t.y)-b.t.y,z=double(a.t.z)-b.t.z;
            double cost=std::sqrt(x*x+y*y+z*z)+1.5*(1.-double(a.a[2])*b.a[2]
                      -double(a.a[5])*b.a[5]-double(a.a[8])*b.a[8]);
            ranking.emplace_back(cost,j);
        }
        std::sort(ranking.begin(),ranking.end());
        for(int j=0;j<6;j++)lut[i*n+ranking[j].second]=int8_t(j%3);
    }
    return lut;
}

inline int64_t optical_message(const Catalogue& cat,const RGBD& data,const Board& b,const Metadata &meta,
                               float *messages,float *price,bool mute){
    int n=cat.frames,count=int(cat.field.size());
    auto lookup=neighbours(data);
    Buffer<int8_t> subset(lookup.size());subset.put(lookup.data());
    Buffer<Cam> poses(n);poses.put(data.cam.data());
    Buffer<int> tags(count);tags.put(cat.owner.data());
    Buffer<uint16_t> depth(data.depth.size());depth.put(data.depth.data());
    Buffer<uint8_t> selected(data.depth.size());
    probes<<<n*GROUPS,128>>>(depth.ptr,selected.ptr);
    CUDA(cudaGetLastError());
    auto raw=cat.field;
    for(int i=cat.old;i<count;i++)raw[i].alpha=.8f;
    Buffer<Gaussian> scene(count);scene.put(raw.data());
    Buffer<int> size(VIEWS*PIXELS+1),offset(VIEWS*PIXELS+1);
    size_t bytes=0;
    CUDA(cub::DeviceScan::ExclusiveSum(nullptr,bytes,size.ptr,offset.ptr,size.count));
    Buffer<unsigned char> scan(bytes),temp;
    Buffer<uint64_t> key,sorted;
    Buffer<float2> hits,ordered;
    Buffer<float> accum(37*b.tiles);accum.zero();
    int64_t total=0;
    visit_views(scene,poses.ptr,n,cat.K,1,[](int){},[&](Projected *p,int *ids,int2 *interval,int first,int howmany){
        int nt=howmany*PIXELS;
        auto views=subset.ptr+first*n;
        auto samples=selected.ptr+first*PIXELS;
        auto sensor=depth.ptr+first*PIXELS;
        collect_hits<false><<<howmany*AREA,TILE*TILE>>>(scene.ptr,p,ids,interval,tags.ptr,views,sensor,samples,
                                    n,count,size.ptr,nullptr,nullptr,nullptr);
        CUDA(cudaMemset(size.ptr+nt,0,sizeof(int)));
        CUDA(cub::DeviceScan::ExclusiveSum(scan.ptr,bytes,size.ptr,offset.ptr,nt+1));
        int nnz=0;
        CUDA(cudaMemcpy(&nnz,offset.ptr+nt,sizeof(int),cudaMemcpyDeviceToHost));
        ensure(nnz>=0&&nnz<=45000000,"invalid optical incidence count");
        total+=nnz;
        if(!nnz)return;
        if(size_t(nnz)>key.count){
            size_t slots=nnz+nnz/4+1024;
            key.reset(slots);sorted.reset(slots);hits.reset(slots);ordered.reset(slots);
        }
        collect_hits<true><<<howmany*AREA,TILE*TILE>>>(scene.ptr,p,ids,interval,tags.ptr,views,sensor,samples,
                                    n,count,size.ptr,offset.ptr,key.ptr,hits.ptr);
        CUDA(cudaGetLastError());
        size_t required=0;
        CUDA(cub::DeviceRadixSort::SortPairs(nullptr,required,key.ptr,sorted.ptr,hits.ptr,ordered.ptr,nnz,0,36));
        if(required>temp.count)temp.reset(required);
        CUDA(cub::DeviceRadixSort::SortPairs(temp.ptr,required,key.ptr,sorted.ptr,hits.ptr,ordered.ptr,nnz,0,36));
        substitute<<<blocks(nnz),BLOCK>>>(sorted.ptr,ordered.ptr,nnz,samples,b.prob.ptr,accum.ptr);
    },[](int){});
    ensure(total>0,"no optical references");
    add_exchange<<<blocks(b.tiles),BLOCK>>>(accum.ptr,messages,price,b.tiles,meta.kind!=4&&meta.kind!=1,
                                          mute||meta.kind==3);
    CUDA(cudaGetLastError());
    return total;
}
} // namespace sg::revision
