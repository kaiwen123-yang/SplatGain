// Conditional ray attenuation projected onto a nonnegative affine function of Gaussian energy.
// Keep three blocks separate for measured pass-through, foreground and ordinary sensor evidence.
#include <cuda_runtime.h>
__global__ void normal(int B,int H,int W,int N,int t,int n,const int* offsets,const int* flat,
                       const float* means,const float* co,const float* z,const float* op,
                       const float* cut,const float* ratio,const float* weights,const float* d,
                       float* out) {
    int b=blockIdx.z, x=blockIdx.x*t+threadIdx.x,y=blockIdx.y*t+threadIdx.y;
    if(x>=W||y>=H)return;
    int p=(b*H+y)*W+x;
    float depth=d[p];
    bool keep=weights[p]<0.f,open=weights[p]>0.f;
    if(!keep&&!open&&depth<.3f)return;
    int tile=(b*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    int beg=offsets[tile],end=tile+1<B*gridDim.x*gridDim.y?offsets[tile+1]:n;
    for(int j=beg;j<end;++j){
        int i=flat[j];
        bool bounded=(keep||open)&&z[i]<cut[p];
        if(!bounded&&(!(depth>=.30f&&depth<=8.f)||fabsf(z[i]-depth)>.045f))continue;
        float u=means[2*i]-x-.5f,v=means[2*i+1]-y-.5f;
        float e=.5f*(co[3*i]*u*u+co[3*i+2]*v*v)+co[3*i+1]*u*v;
        if(e<0.f||e>5.55f)continue;
        float a=fminf(.999f,op[i]*__expf(-e));
        if(a<1.f/255.f)continue;
        float w=bounded?fabsf(weights[p]):1.f;
        // The contribution of very opaque interior atoms is capped smoothly.
        w*=a;
        int offset=bounded?(open?0:5):8;
        float* dst=out+11*(i-b*N)+offset;
        atomicAdd(dst,w);
        atomicAdd(dst+1,w*e);
        atomicAdd(dst+2,w*e*e);
        if(offset==0){
            float desired=-expm1f(ratio[p]*log1pf(-a));
            float log_change=fmaxf(0.f,logf(a/fmaxf(1.e-7f,desired)));
            atomicAdd(dst+3,w*log_change);
            atomicAdd(dst+4,w*e*log_change);
        }
    }
}

extern "C" int moments(int B,int H,int W,int N,int t,int n,
                       const int* offsets,const int* flat,const float* means,const float* co,
                       const float* z,const float* op,const float* cut,const float* ratio,
                       const float* weights,const float* d,float* out,cudaStream_t stream){
    dim3 blocks((W+t-1)/t,(H+t-1)/t,B);
    normal<<<blocks,dim3(t,t),0,stream>>>(B,H,W,N,t,n,offsets,flat,means,co,z,op,cut,ratio,weights,d,out);
    return (int)cudaGetLastError();
}
