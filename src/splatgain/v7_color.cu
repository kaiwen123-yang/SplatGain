// Visibility-weighted least-squares diagonal majorant, without an autograd tape.
#include <cuda_runtime.h>
__global__ void collect(int B,int W,int H,int tile,int count,int N,
    const int *offsets,const int *ids,const float *uv,const float *conic,
    const float *op,const float *target,const unsigned char *image,
    const float *base,const float *est,const float *alpha,float *dst) {
    int b=blockIdx.z,x=blockIdx.x*tile+threadIdx.x,y=blockIdx.y*tile+threadIdx.y;
    if(x>=W||y>=H)return;
    int p=(b*H+y)*W+x;
    float d=target[p];
    if(!(d>=.30f&&d<=8.f))return;
    int tileid=(b*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    int begin=offsets[tileid],end=(tileid+1<gridDim.x*gridDim.y*B)?offsets[tileid+1]:count;
    float penalty=0.f,c[3],a=alpha[p];
    #pragma unroll
    for(int t=0;t<3;t++){
        c[t]=image[3*p+t]/255.f-est[4*p+t];
        penalty+=c[t]*c[t];
    }
    float e=(est[4*p+3]-d)/.05f,h=(base[4*p+3]-d)/.07f;
    float w=1.f/((1.f+e*e)*(1.f+penalty/.03f));
    float old=2.f/(1.f+h*h);
    float term[4];
    #pragma unroll
    for(int t=0;t<3;++t)term[t]=c[t]*w+(base[4*p+t]-est[4*p+t])*old;
    term[3]=(w+old)*a;
    float T=1.f;
    for(int k=begin;k<end;++k){
        int j=ids[k];
        float u=uv[2*j]-x-.5f,v=uv[2*j+1]-y-.5f;
        float z=.5f*(conic[3*j]*u*u+conic[3*j+2]*v*v)+conic[3*j+1]*u*v;
        if(z<0.f||z>5.55f)continue;
        float f=fminf(.999f,op[j]*__expf(-z));
        if(f<1.f/255.f)continue;
        if(T*(1-f)<=1.e-4f)break;
        int i=j-b*N;
        #pragma unroll
        for(int t=0;t<4;t++)atomicAdd(dst+4*i+t,T*f*term[t]);
        T*=1-f;
    }
}
extern "C" int accumulate_rgb(int B,int W,int H,int tile,int count,int N,
    const int *offsets,const int *ids,const float *uv,const float *conic,
    const float *op,const float *target,const unsigned char *image,
    const float *base,const float *est,const float *alpha,float *dst,cudaStream_t stream) {
    dim3 grid((W+tile-1)/tile,(H+tile-1)/tile,B);
    collect<<<grid,dim3(tile,tile),0,stream>>>(B,W,H,tile,count,N,offsets,ids,uv,conic,op,target,image,base,est,alpha,dst);
    return (int)cudaGetLastError();
}
