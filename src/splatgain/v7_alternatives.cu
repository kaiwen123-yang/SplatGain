// Ordered per-site visibility under the current field, hypothetical attenuation
// of contradicted foreground, and one oriented birth evaluated at its centre.
#include <cuda_runtime.h>

struct Ray{
    float T,Z,C[3];
    bool stop;
    __device__ void add(float opacity,float depth,const float* color){
        if(stop)return;
        if(T*(1.f-opacity)<=1.e-4f){stop=true;return;}
        float weight=opacity*T;
        Z+=weight*depth;
        #pragma unroll
        for(int i=0;i<3;++i)C[i]+=weight*color[i];
        T*=1.f-opacity;
    }
    __device__ void summarize(float* dest,const float* rgb,float d)const{
        float e=Z/fmaxf(1.f-T,1.e-7f)-d;
        dest[0]=1.f-T;
        dest[1]=fmaxf(-1.f,fminf(1.f,e*5.f));
        float photo=0;
        #pragma unroll
        for(int k=0;k<3;++k)photo+=fabsf(C[k]+T*.05f-rgb[k])/3.f;
        dest[2]=photo;
        dest[3]=fminf(.25f,fabsf(e))+.15f*T;
    }
};

__global__ void programs(int B,int W,int H,int tile,int N,int sites,int count,
 const int* offsets,const int* flat,const float* mu,const float* co,const float* z,
 const float* field,const long long* px,const float* truth,const float* rgb,float* out){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    if(tid>=B*sites)return;
    int b=tid/sites,x=px[tid]%W,y=px[tid]/W;
    int nw=(W+tile-1)/tile,nh=(H+tile-1)/tile;
    int k=(b*nh+y/tile)*nw+x/tile;
    int last=k+1<B*nw*nh?offsets[k+1]:count;
    float d=truth[tid],front=1.f,hit=1.f,back=1.f;
    const float* color=rgb+tid*3;
    Ray base{1.f,0.f,{0.f,0.f,0.f},false},old=base,birth=base;
    bool wrote=false;
    float top=0.f,closest=0.f;
    float tau=fminf(.06f,.014f+.004f*d*d);
    for(int step=offsets[k];step<last;++step){
        int j=flat[step],i=j-b*N;
        float dx=mu[2*j]-x-.5f,dy=mu[2*j+1]-y-.5f;
        float loss=.5f*(co[3*j]*dx*dx+co[3*j+2]*dy*dy)+co[3*j+1]*dx*dy;
        if(loss<0.f||loss>5.55f)continue;
        float a=fminf(.999f,field[14*i+10]*__expf(-loss));
        if(a<1.f/255.f)continue;
        if(!wrote&&z[j]>=d){
            birth.add(.78f,d,color);
            wrote=true;
        }
        bool near=z[j]<d-tau;
        if(near)front*=1.f-a;
        else if(z[j]>d+tau)back*=1.f-a;
        else hit*=1.f-a;
        if(a*base.T>top){
            top=a*base.T;
            closest=z[j]-d;
        }
        base.add(a,z[j],field+14*i+11);
        old.add(near?a*.18f:a,z[j],field+14*i+11);
        birth.add(a,z[j],field+14*i+11);
    }
    if(!wrote)birth.add(.78f,d,color);
    float* dest=out+tid*20;
    base.summarize(dest,color,d);
    old.summarize(dest+4,color,d);
    birth.summarize(dest+8,color,d);
    dest[12]=1.f-front;
    dest[13]=1.f-hit;
    dest[14]=1.f-back;
    dest[15]=front*(1.f-hit);
    dest[16]=top;
    dest[17]=fmaxf(-1.f,fminf(1.f,closest*5.f));
    dest[18]=(dest[3]-dest[7])*5.f;
    dest[19]=(dest[3]-dest[11])*5.f;
}
extern "C" int alternatives(int B,int W,int H,int tile,int N,int sites,int count,
 const int* offsets,const int* flat,const float* mu,const float* co,const float* z,
 const float* field,const long long* px,const float* truth,const float* rgb,float* out,cudaStream_t stream){
    programs<<<(B*sites+127)/128,128,0,stream>>>(B,W,H,tile,N,sites,count,offsets,flat,mu,co,z,
                                                 field,px,truth,rgb,out);
    return (int)cudaGetLastError();
}
