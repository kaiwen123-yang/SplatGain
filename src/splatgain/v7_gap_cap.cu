// Per-gap shared upper limits on newly deposited pre-gap absorption.
// The active 8-bit field is the projection envelope. Acceptances only decrease its new peaks.
#include <cuda_runtime.h>
#include <cmath>
__device__ inline float kernel(int i,float x,float y,const float* mean,const float* conic){
    float u=x-mean[2*i],v=y-mean[2*i+1];
    float d=.5f*(conic[3*i]*u*u+conic[3*i+2]*v*v)+conic[3*i+1]*u*v;
    return (d>=0.f&&d<=5.55f)?expf(-d):0.f;
}
__device__ inline float tau(float k,int peak){
    float a=k*(peak/255.f);
    return a<1.f/255.f?0.f:-log1pf(-fminf(.999f,a));
}

__global__ void budget(int B,int H,int W,int N,int old,int tile,int count,const int* starts,const int* ids,
    const float* mean,const float* conic,const float* depth,const unsigned char* peaks,const float* planes,
    int* output,int* stats){
    int x=blockIdx.x*tile+threadIdx.x,y=blockIdx.y*tile+threadIdx.y,b=blockIdx.z;
    if(x>=W||y>=H)return;
    const float* q=planes+5*((b*H+y)*W+x);
    if(!(q[0]>.20f))return;
    int cell=(b*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    int beg=starts[cell],end=cell+1<gridDim.x*gridDim.y*B?starts[cell+1]:count;
    float total=0.f;
    for(int a=beg;a<end;++a){
        int j=ids[a],index=j-b*N;
        if(depth[j]>=q[0]){end=a;break;}
        if(index<old)continue;
        total+=tau(kernel(j,x+.5f,y+.5f,mean,conic),peaks[index]);
    }
    if(total<=0.f)return;
    #pragma unroll
    for(int p=0;p<4;++p)if(q[p+1]>=0.f&&total>q[p+1])atomicAdd(stats+p,1);
    for(int a=beg;a<end;++a){
        int j=ids[a],i=j-b*N;
        if(i<old)continue;
        float k=kernel(j,x+.5f,y+.5f,mean,conic);
        int source=peaks[i];
        float mass=tau(k,source);
        if(mass==0.f)continue;
        #pragma unroll
        for(int p=0;p<4;++p){
            float cap=q[p+1];
            if(cap<0.f||total<=cap)continue;
            float share=mass*(cap/total);
            // Floor to the admissible side. Account for threshold and saturation directly.
            int allowed=min(source,max(0,__float2int_rd(-expm1f(-share)*255.f/k)));
            if(tau(k,allowed)>share&&allowed>0)--allowed;
            if(allowed<source&&tau(k,allowed+1)<=share)++allowed;
            atomicMin(output+p*N+i,allowed);
        }
    }
}

extern "C" int gap_cap(int B,int H,int W,int N,int old,int tile,int count,
 const int* starts,const int* ids,const float* mean,const float* conic,const float* depth,
 const unsigned char* peaks,const float* planes,int* output,int* stats,cudaStream_t stream){
    dim3 grid((W+tile-1)/tile,(H+tile-1)/tile,B);
    budget<<<grid,dim3(tile,tile),0,stream>>>(B,H,W,N,old,tile,count,starts,ids,mean,conic,
                                               depth,peaks,planes,output,stats);
    return int(cudaGetLastError());
}
