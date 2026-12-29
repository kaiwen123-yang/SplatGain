// Accumulate the contribution of every splat *before* a hypothesized gap.
// Even a hidden contributor can close the gap once an earlier splat is changed.
#include <cuda_runtime.h>
#include <cmath>

__global__ void support_kernel(int B,int h,int w,int n,int tile,int last,const int *offsets,const int *ids,
      const float *mean,const float *conic,const float *z,const float *opacity,const float *planes,float *out){
    int x=blockIdx.x*tile+threadIdx.x,y=blockIdx.y*tile+threadIdx.y,f=blockIdx.z;
    if(y>=h||x>=w)return;
    const float* plane=planes+((f*h+y)*w+x)*7;
    if(!(plane[6]>.01f))return;
    int i=(f*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    int end=i+1<B*gridDim.x*gridDim.y?offsets[i+1]:last;
    for(int j=offsets[i];j<end;j++){
        int key=ids[j];
        float d=z[key];
        if(d>=plane[6])break;
        float u=x+.5f-mean[2*key],v=y+.5f-mean[2*key+1];
        float rho=.5f*(u*u*conic[3*key]+v*v*conic[3*key+2])+u*v*conic[3*key+1];
        if(rho<0.f||rho>5.55f)continue;
        float a=expf(-rho)*opacity[key];
        if(a<1.f/255.f)continue;
        float hit=-log1pf(-fminf(.999f,a));
        float *q=out+(f*n+key%n)*6;
        #pragma unroll
        for(int c=0;c<6;c++)if(d<plane[c])atomicAdd(q+c,hit);
    }
}

extern "C" int contour(int B,int h,int w,int n,int tile,int last,const int *offsets,const int *ids,
      const float *mean,const float *conic,const float *z,const float *opacity,const float *planes,float *out,
      cudaStream_t stream){
    dim3 grid((w+tile-1)/tile,(h+tile-1)/tile,B);
    support_kernel<<<grid,dim3(tile,tile),0,stream>>>(B,h,w,n,tile,last,offsets,ids,mean,conic,z,opacity,planes,out);
    return int(cudaGetLastError());
}
