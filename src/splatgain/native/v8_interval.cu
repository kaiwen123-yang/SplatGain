// Measured effects of opacity proposals and interval checks on their joint action.
// No target image from a scoring camera is available to the writer.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int side=16, threads=side*side;

struct Stack {
    const float2 *centre;
    const float3 *conic;
    const float *z,*opacity;
    const int *offset,*order;
    int points,count;
};

struct Targets {
    const float *base,*extra,*alpha_base,*alpha_extra,*truth;
    const int *half;
    int layer;
};

struct Item {
    float2 uv;
    float3 q;
    float z,opacity;
    int id;
};

__device__ inline Item load(Stack s,int index,int camera){
    int ix=s.order[index],id=ix-camera*s.points;
    return Item{s.centre[ix],s.conic[ix],s.z[ix],s.opacity[id],id};
}

__device__ inline float weight(Item g,int x,int y){
    float u=(x+.5f)-g.uv.x,v=(y+.5f)-g.uv.y;
    float energy=.5f*(g.q.x*u*u+g.q.z*v*v)+g.q.y*u*v;
    return energy>=0.f ? __expf(-energy) : 0.f;
}

__device__ inline float local_alpha(float opacity,float density){
    float a=fminf(.999f,opacity*density);
    return a<1.f/255.f?0.f:a;
}

__device__ inline float score(float z,float d){
    if(z<=0.f)return -.45f;
    float x=z-d;
    return 1.f/(1.f+x*x/(.056f*.056f))+.45f/(1.f+x*x/(.15f*.15f))-.14f*(x<-.10f);
}

__device__ inline float opacity_level(int a,int b,int k){
    return float((a*(4-k)+b*k+2)/4)/255.f;
}

// The source map is quantized. The two trial edits alter the central opacity
// and preserve its colour, shape and position.
__device__ inline int proposed(int code,int k){
    return k==0?(code*9+10)/20:min(255,(code*29+10)/20);
}

__global__ void sensitivity(Stack stack,Targets t,int w,int h,float *ledger){
    const int k=threadIdx.x,camera=blockIdx.z;
    const int x=blockIdx.x*side+k%side,y=blockIdx.y*side+k/side;
    const int id=(camera*h+y)*w+x;
    const int tile=(camera*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    const int last=tile+1==gridDim.x*gridDim.y*gridDim.z?stack.count:stack.offset[tile+1];
    const float d=x<w&&y<h?t.truth[id]:0.f;
    bool active=d>=.3f&&d<=8.f;
    float a=0.f,M=0.f,fallback=0.f,prior=0.f;
    if(active){
        float az=t.alpha_extra[id],aa=t.alpha_base[id];
        active=t.layer||az<.5f;
        a=t.layer?az:aa;
        M=a*(t.layer?t.extra[id]:t.base[id]);
        fallback=t.layer&&aa>=.5f?t.base[id]:0.f;
        prior=score(a>=.5f?M/a:fallback,d);
    }
    float trans=1.f,prefix=0.f;
    __shared__ Item atoms[threads];
    for(int start=stack.offset[tile];start<last;start+=threads){
        if(!__syncthreads_count(active))return;
        if(start+k<last)atoms[k]=load(stack,start+k,camera);
        __syncthreads();
        int stop=min(threads,last-start);
        for(int j=0;active&&j<stop;++j){
            Item g=atoms[j];
            float density=weight(g,x,y);
            float opacity=local_alpha(g.opacity,density);
            if(!opacity)continue;
            float next=trans*(1.f-opacity);
            if(next<=1.e-4f){active=false;break;}
            int code=__float2int_rn(g.opacity*255.f);
            float *out=ledger+g.id*8+4*t.half[camera];
            #pragma unroll
            for(int l=0;l<2;l++){
                float after=local_alpha(proposed(code,l)/255.f,density);
                if(after==opacity)continue;
                float change=(after-opacity)/(1.f-opacity);
                float new_a=a+(1.f-a)*change;
                float new_M=M+(prefix+trans*g.z-M)*change;
                float delta=score(new_a>=.5f?new_M/new_a:fallback,d)-prior;
                if(delta!=0.f)atomicAdd(out+2*l+(delta<0.f),fabsf(delta));
            }
            prefix+=trans*opacity*g.z;
            trans=next;
        }
    }
}

struct Limits {
    float amin=0.f,amax=0.f,low=0.f,high=0.f;
    __device__ void add(float a,float b,float z){
        float lo=fminf(a,b),hi=fmaxf(a,b);
        amin+=lo*(1.f-amin);
        amax+=hi*(1.f-amax);
        // Lower bound at d-.10, upper bound at d+.10. Each recurrence chooses its own endpoint.
        float l=z+.10f-low,u=z-.10f-high;
        low+=(l<0.f?hi:lo)*l;
        high+=(u>0.f?hi:lo)*u;
    }
    __device__ bool accepted(bool covered)const{
        return covered?(amin>=.5f && low>=0.f && high<=0.f):amax<.5f;
    }
};

__global__ void constrain(Stack stack,Targets t,int w,int h,const int *proposal,int *limit){
    const int k=threadIdx.x,camera=blockIdx.z;
    const int x=blockIdx.x*side+k%side,y=blockIdx.y*side+k/side;
    const int id=(camera*h+y)*w+x;
    const int tile=(camera*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    const int first=stack.offset[tile];
    const int last=tile+1==gridDim.x*gridDim.y*gridDim.z?stack.count:stack.offset[tile+1];
    const float d=x<w&&y<h?t.truth[id]:0.f;
    bool protect=d>=.3f&&d<=8.f,covered=false;
    if(protect){
        bool front=t.alpha_extra[id]>=.5f;
        float z=front?t.extra[id]:(t.alpha_base[id]>=.5f?t.base[id]:0.f);
        protect=(t.layer||!front)&&z>0.f&&fabsf(z-d)<=.1f;
        covered=t.layer?front:true;
    }
    if(!__syncthreads_count(protect))return;
    Limits ranges[3];
    __shared__ Item atoms[threads];
    for(int start=last-1;start>=first;start-=threads){
        __syncthreads();
        if(start-k>=first)atoms[k]=load(stack,start-k,camera);
        __syncthreads();
        const int n=min(threads,start-first+1);
        for(int j=0;protect&&j<n;++j){
            Item g=atoms[j];
            float density=weight(g,x,y);
            int a=__float2int_rn(g.opacity*255.f), b=proposal[g.id];
            if(fmaxf(a,b)*density<.99999f)continue;
            float before=local_alpha(g.opacity,density);
            #pragma unroll
            for(int l=0;l<3;l++){
                float end=local_alpha(opacity_level(a,b,1<<l),density);
                ranges[l].add(before,end,g.z-d);
            }
        }
    }
    int chosen=0;
    #pragma unroll
    for(int l=0;l<3;l++)if(ranges[l].accepted(covered))chosen=1<<l;
    bool restrict_here=protect&&chosen<4;
    if(!__syncthreads_count(restrict_here))return;
    for(int start=first;start<last;start+=threads){
        __syncthreads();
        if(start+k<last)atoms[k]=load(stack,start+k,camera);
        __syncthreads();
        const int n=min(threads,last-start);
        for(int j=0;restrict_here&&j<n;++j){
            Item g=atoms[j];
            int a=__float2int_rn(g.opacity*255.f), b=proposal[g.id];
            if(a==b)continue;
            float density=weight(g,x,y);
            if(local_alpha(g.opacity,density)!=local_alpha(b/255.f,density))
                atomicMin(limit+g.id,chosen);
        }
    }
}
} // namespace

extern "C" int intervention(cudaStream_t stream,int operation,int layer,int views,int width,int height,
                    int n,int count,const float2 *uv,const float3 *conic,const float *z,
                    const float *opacity,const int *begin,const int *order,const float *base,
                    const float *extra,const float *a0,const float *a1,const float *d,const int *half,
                    float *ledger,const int *proposal,int *limit){
    if(operation<0||operation>1||layer<0||layer>1||views<=0||views>1024||width<=0||height<=0||
       n<=0||count<0||int64_t(views)*width*height>=INT32_MAX||int64_t(views)*n>=INT32_MAX||
       int64_t(n)*8>=INT32_MAX)return -1;
    if(!count)return 0;
    const Stack p{uv,conic,z,opacity,begin,order,n,count};
    const Targets t{base,extra,a0,a1,d,half,layer};
    const dim3 grid((width+15)/16,(height+15)/16,views);
    if(operation==0)sensitivity<<<grid,threads,0,stream>>>(p,t,width,height,ledger);
    else constrain<<<grid,threads,0,stream>>>(p,t,width,height,proposal,limit);
    return int(cudaGetLastError());
}
