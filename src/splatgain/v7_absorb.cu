// Inequalities on log transmittance. Differentiate every pre-split contribution,
// including those that RGB compositing would terminate before visiting.
#include <cuda_runtime.h>

__device__ inline float optical(int i,float x,float y,const float *mu,const float *co,
                                const float *op,float &u,float &v) {
    u=mu[2*i]-x;
    v=mu[2*i+1]-y;
    float d=.5f*(co[3*i]*u*u+co[3*i+2]*v*v)+co[3*i+1]*u*v;
    if(d<0.f||d>5.55f)return 0.f;
    float a=op[i]*__expf(-d);
    return a<1.f/255.f?0.f:a;
}

__global__ void optical_kernel(int B,int H,int W,int tile,int n,
    const int *offsets,const int *ids,const float* mu,const float* co,const float* depth,
    const float* op,const float* limit,const float* requested,const float* weight,
    float* loss,float* du,float* dc,float* da) {
    int b=blockIdx.z,y=blockIdx.y*tile+threadIdx.y,x=blockIdx.x*tile+threadIdx.x;
    if(x>=W||y>=H)return;
    int j=(b*H+y)*W+x;
    float w=weight[j];
    if(!(w>0.f))return;
    int t=(b*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    int beg=offsets[t],end=t+1<gridDim.x*gridDim.y*B?offsets[t+1]:n;
    float tau=0.f,px=x+.5f,py=y+.5f;
    float maxz=limit[j];
    for(int l=beg;l<end;l++){
        int i=ids[l];
        if(depth[i]>=maxz)continue;
        float u,v;
        float a=optical(i,px,py,mu,co,op,u,v);
        if(a>0.f)tau-=log1pf(-fminf(a,.999f));
    }
    float r=tau-requested[j];
    if(requested[j]<1.f ? r<=0.f : r>=0.f)return;
    float q=sqrtf(r*r+.16f);
    loss[j]=w*(q-.4f);
    float dL=w*r/q;
    for(int l=beg;l<end;l++){
        int i=ids[l];
        if(depth[i]>=maxz)continue;
        float u,v;
        float a=optical(i,px,py,mu,co,op,u,v);
        if(a<=0.f||a>=.999f)continue;
        float d=dL*(a/(1.f-a));
        atomicAdd(da+i,d/op[i]);
        atomicAdd(du+2*i,-d*(co[3*i]*u+co[3*i+1]*v));
        atomicAdd(du+2*i+1,-d*(co[3*i+1]*u+co[3*i+2]*v));
        atomicAdd(dc+3*i,-.5f*d*u*u);
        atomicAdd(dc+3*i+1,-d*u*v);
        atomicAdd(dc+3*i+2,-.5f*d*v*v);
    }
}

extern "C" int optical_depth(int B,int H,int W,int tile,int count,const int *offsets,const int *ids,
    const float* mu,const float* co,const float* z,const float* op,const float* limit,const float* request,
    const float* weight,float* loss,float* du,float* dc,float* da,cudaStream_t stream){
    dim3 blocks((W+tile-1)/tile,(H+tile-1)/tile,B);
    optical_kernel<<<blocks,dim3(tile,tile),0,stream>>>(B,H,W,tile,count,offsets,ids,mu,co,z,op,limit,request,
                                                        weight,loss,du,dc,da);
    return (int)cudaGetLastError();
}
