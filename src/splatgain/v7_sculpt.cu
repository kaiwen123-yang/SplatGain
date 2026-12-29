// One joint local model for shape, centre and opacity. Includes all pre-contour
// components even on rays where a compositor would terminate early.
#include <cuda_runtime.h>
#include <cmath>

__device__ inline float local_alpha(int key,float x,float y,const float* mean,
                                   const float* conic,const float* opacity,float& u,float& v) {
    u=x-mean[2*key];v=y-mean[2*key+1];
    float d=.5f*(u*u*conic[3*key]+v*v*conic[3*key+2])+u*v*conic[3*key+1];
    if(!(d>=0.f&&d<5.55f))return 0.f;
    float a=opacity[key]*expf(-d);
    return a<1.f/255.f?0.f:fminf(a,.999f);
}

__global__ void moments_kernel(int B,int H,int W,int N,int tile,int last,
  const int* starts,const int* ids,const float* mean,const float* C,const float* depth,
  const float* opacity,const float* slope,const float* data,float* out){
    int x=blockIdx.x*tile+threadIdx.x,y=blockIdx.y*tile+threadIdx.y,b=blockIdx.z;
    if(y>=H||x>=W)return;
    const float *sample=data+3*((b*H+y)*W+x);
    float cut=sample[0],target=sample[1],weight=sample[2];
    if(!(weight>0.f&&cut>0.f))return;
    int t=(b*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    int beg=starts[t],end=t+1<B*gridDim.x*gridDim.y?starts[t+1]:last;
    float tau=0.f;
    for(int j=beg;j<end;++j){
        int k=ids[j];
        if(depth[k]>=cut){end=j;break;}
        float u,v;
        float a=local_alpha(k,x+.5f,y+.5f,mean,C,opacity,u,v);
        if(a>0.f)tau-=log1pf(-a);
    }
    if(tau<1.e-6f)return;
    // Zero target marks an anchor with no requested adjustment.
    float ratio=target==0.f?1.f:(target<1.f?fminf(1.f,target/tau):fmaxf(1.f,fminf(4.f,target/tau)));
    for(int j=beg;j<end;++j){
        int k=ids[j];
        float u,v;
        float a=local_alpha(k,x+.5f,y+.5f,mean,C,opacity,u,v);
        if(a==0.f)continue;
        float desired=ratio==1.f?0.f:logf(fmaxf(-expm1f(log1pf(-a)*ratio),1.e-8f)/a);
        float basis[7]={1.f};
        #pragma unroll
        for(int r=0;r<3;++r){
            const float* col=slope+9*k+3*r;
            float g=u*col[0]+v*col[1];
            basis[1+r]=g;
            basis[4+r]=g*g;
        }
        float *row=out+(k%N)*38;
        float w=weight*a;
        int q=0;
        #pragma unroll
        for(int r=0;r<7;++r){
            #pragma unroll
            for(int s=0;s<=r;++s)atomicAdd(row+q++,w*basis[r]*basis[s]);
            if(desired!=0.f)atomicAdd(row+28+r,w*basis[r]*desired);
        }
        atomicAdd(row+35+(target==0.f?2:(target<1.f?0:1)),w);
    }
}

extern "C" int sculpt(int B,int H,int W,int N,int tile,int last,
   const int* starts,const int* ids,const float* mean,const float* conic,const float* depth,
   const float* opacity,const float* slope,const float* data,float* out,cudaStream_t stream){
    dim3 grid((W+tile-1)/tile,(H+tile-1)/tile,B);
    moments_kernel<<<grid,dim3(tile,tile),0,stream>>>(B,H,W,N,tile,last,starts,ids,mean,conic,depth,
                                                   opacity,slope,data,out);
    return int(cudaGetLastError());
}
