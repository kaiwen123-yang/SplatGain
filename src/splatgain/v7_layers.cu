// Order-conditioned first-hit likelihood for writing rays. The forward pass
// computes an exact first derivative in two sweeps of each fixed tile list.
#include <cuda_runtime.h>

__device__ inline float peak(int j,const float *mu,const float *co,const float *op,
                             float x,float y,float &dx,float &dy) {
    dx=mu[2*j]-x;
    dy=mu[2*j+1]-y;
    float cost=.5f*(co[3*j]*dx*dx+co[3*j+2]*dy*dy)+co[3*j+1]*dx*dy;
    if(cost<0.f||cost>5.55f)return 0.f;
    float a=op[j]*__expf(-cost);
    return a<1.f/255.f?0.f:fminf(.999f,a);
}

__device__ inline float spectral(const float *v,const float *obs){
    float a=v[0]-obs[0],b=v[1]-obs[1],c=v[2]-obs[2];
    return 1.f/(1.f+(a*a+b*b+c*c)/.03f);
}

__global__ void layers(int batch,int width,int height,int tile,int count,int N,
    const int *starts,const int *ids,const float *mu,const float *co,
    const float *z,const float *op,const float *rgb,const float *truth,
    const float *color,const float *weight,float coupling,float sharp,float *cost,
    float *du,float *dc,float *dz,float *da,float *drgb){
    int b=blockIdx.z,x=blockIdx.x*tile+threadIdx.x,y=blockIdx.y*tile+threadIdx.y;
    if(x>=width||y>=height)return;
    int pix=(b*height+y)*width+x;
    float mult=weight[pix];
    if(mult<=0.f)return;
    int block=(b*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    int lo=starts[block],hi=block+1==batch*gridDim.y*gridDim.x?count:starts[block+1];
    const float *target=color+pix*3;
    float d=truth[pix];
    bool valid=(d>=.3f&&d<=8.f);
    float tau=fminf(.065f,.012f+.004f*d*d), rate=1.f/(tau*tau);
    float T=1.f,P=0.f,m=0.f,s=0.f,o=0.f,dx,dy;
    for(int k=lo;k<hi;++k){
        int j=ids[k];
        float a=peak(j,mu,co,op,x+.5f,y+.5f,dx,dy);
        if(a==0.f)continue;
        float next=T*(1-a);
        if(next<=1.e-4f){hi=k;break;}
        float w=T*a,u=z[j]-d;
        if(T==1.f)o=z[j];
        float H=1.f/(1.f+u*u*rate),c=spectral(rgb+(j-b*N)*3,target);
        float score=valid?H*(1-coupling+coupling*c):c;
        P+=w*score;
        m+=w*(z[j]-o);s+=w*(z[j]-o)*(z[j]-o);
        T=next;
    }
    float A=fmaxf(1-T,1.e-6f),inv=1.f/(.08f+P);
    float mean=m/A,variance=fmaxf(0.f,s/A-mean*mean);
    float scale=.0064f;
    float divisor=scale+variance;
    float dv=sharp*scale/(divisor*divisor);
    cost[pix]=mult*(-logf(.08f+P)+sharp*variance/divisor);
    // The centred variance term sums to zero after weighting.
    float tail=-P*inv;
    T=1.f;
    for(int k=lo;k<hi;++k){
        int j=ids[k],i=j-b*N;
        float a=peak(j,mu,co,op,x+.5f,y+.5f,dx,dy);
        if(a==0.f)continue;
        float w=T*a, delta=z[j]-d, zbar=z[j]-o-mean;
        float H=1.f/(1.f+delta*delta*rate),c=spectral(rgb+3*i,target);
        float v=valid?H*(1-coupling+coupling*c):c;
        float slope=-v*inv+dv*(zbar*zbar-variance)/A;
        tail-=w*slope;
        float dlog=mult*a*(T*slope-tail/(1.f-a));
        if(a<.999f){
            atomicAdd(da+j,dlog/op[j]);
            atomicAdd(du+2*j,-dlog*(co[3*j]*dx+co[3*j+1]*dy));
            atomicAdd(du+2*j+1,-dlog*(co[3*j+1]*dx+co[3*j+2]*dy));
            atomicAdd(dc+3*j,-.5f*dlog*dx*dx);
            atomicAdd(dc+3*j+1,-dlog*dx*dy);
            atomicAdd(dc+3*j+2,-.5f*dlog*dy*dy);
        }
        float deriv=valid?2.f*delta*rate*H*v*inv:0.f;
        atomicAdd(dz+j,mult*w*(deriv+2.f*dv*zbar/A));
        float coeff=mult*w*inv*(valid?H*coupling:1.f)*c*c*(2.f/.03f);
        #pragma unroll
        for(int channel=0;channel<3;++channel)
            atomicAdd(drgb+3*i+channel,coeff*(rgb[3*i+channel]-target[channel]));
        T*=1.f-a;
    }
}

extern "C" int likelihood(int B,int W,int H,int tile,int count,int N,
   const int *starts,const int *ids,const float *mu,const float *co,
   const float *z,const float *op,const float *rgb,const float *truth,
   const float *color,const float *weight,float coupling,float sharp,float *cost,
   float *du,float *dc,float *dz,float *da,float *drgb,cudaStream_t stream){
    dim3 grid((W+tile-1)/tile,(H+tile-1)/tile,B);
    layers<<<grid,dim3(tile,tile),0,stream>>>(B,W,H,tile,count,N,starts,ids,mu,co,z,op,
                           rgb,truth,color,weight,coupling,sharp,cost,du,dc,dz,da,drgb);
    return (int)cudaGetLastError();
}
