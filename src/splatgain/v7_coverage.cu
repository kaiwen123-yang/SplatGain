// Critical coverage is a property of the delivered field, even when the
// corresponding writing ray has no depth. No missing depth is interpreted as free space.
#include <cuda_runtime.h>

__global__ void reuse(int B,int W,int H,int tile,int count,int N,const int *offsets,
    const int *ids,const float *mu,const float *co,const float *depth,const float *op,
    const float *img,const float *alpha,const float *target,float *out){
    int x=blockIdx.x*tile+threadIdx.x,y=blockIdx.y*tile+threadIdx.y,b=blockIdx.z;
    if(x>=W||y>=H)return;
    int p=(b*H+y)*W+x;
    float A=alpha[p];
    if(A<.02f||A>.985f)return;
    float mean=img[4*p+3];
    int k=(b*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    int start=offsets[k],end=k+1<B*gridDim.x*gridDim.y?offsets[k+1]:count;
    float d=target[p];
    bool known=d>=.30f&&d<=8.f;
    float critical=fmaxf(0.f,1-fabsf(A-.5f)*6.f);
    float T=1.f;
    for(int l=start;l<end;++l){
        int j=ids[l],i=j-b*N;
        float dx=mu[2*j]-x-.5f,dy=mu[2*j+1]-y-.5f;
        float cost=.5f*(co[3*j]*dx*dx+co[3*j+2]*dy*dy)+co[3*j+1]*dx*dy;
        if(cost<0.f||cost>5.55f)continue;
        float a=fminf(.999f,op[j]*__expf(-cost));
        if(a<1.f/255.f)continue;
        float z=depth[j];
        // dA/d log opacity with a foreground/background eligibility check.
        float weight=a*(1.f-A)/(1.f-a);
        float w=T*a;
        float val=weight*critical;
        float *row=out+8*i;
        atomicAdd(row,weight);
        atomicAdd(row+1,w);
        if(val>0.f){
            atomicAdd(row+2,val);
            if(!known)atomicAdd(row+3,val);
            if(z>=mean-.04f)atomicAdd(row+4,val);
            if(known&&z<d-.1f)atomicAdd(row+5,val);
            if(A>=.50f)atomicAdd(row+6,val);
            if(known&&fabsf(d-z)<=.10f)atomicAdd(row+7,val);
        }
        T*=1.f-a;
    }
}

extern "C" int coverage(int B,int W,int H,int tile,int count,int N,const int *offsets,
    const int *ids,const float *mu,const float *co,const float *depth,const float *op,
    const float *img,const float *alpha,const float *target,float *out,cudaStream_t stream){
    dim3 grid((W+tile-1)/tile,(H+tile-1)/tile,B);
    reuse<<<grid,dim3(tile,tile),0,stream>>>(B,W,H,tile,count,N,offsets,ids,mu,co,depth,op,img,alpha,target,out);
    return (int)cudaGetLastError();
}
