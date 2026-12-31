// Harvest signed support around a Gaussian in its own tangent coordinates.
// Each thread owns one primitive. No pixel sharing, writes or query images.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {
__device__ inline float dot3(const float *p, float3 v){
    return p[0]*v.x+p[1]*v.y+p[2]*v.z;
}

__device__ inline float3 rotate(const float *p,float3 u){
    return make_float3(dot3(p,u),dot3(p+4,u),dot3(p+8,u));
}

__device__ inline float sample(const uint16_t *frame,int w,int h,float x,float y){
    if(!(x>=0.f&&x<=w-1.f&&y>=0.f&&y<=h-1.f))return 0.f;
    int k=int(y+.5f)*w+int(x+.5f);
    int z=frame[k];
    return z>=1500&&z<=40000?z*.0002f:0.f;
}

__global__ void gather(int n,int count,int w,int h,const float* fields,const float *poses,
                       const uint16_t* depth,const float* K,float* data){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    const float *p=fields+14*i;
    float3 X=make_float3(p[0],p[1],p[2]);
    const float r=p[3],x=p[4],y=p[5],z=p[6];
    float3 U=make_float3(1.f-2.f*(y*y+z*z),2.f*(x*y+r*z),2.f*(x*z-r*y));
    float3 V=make_float3(2.f*(x*y-r*z),1.f-2.f*(x*x+z*z),2.f*(y*z+r*x));
    float3 N=make_float3(2.f*(x*z+r*y),2.f*(y*z-r*x),1.f-2.f*(x*x+y*y));
    constexpr float f=.7071067811865475f;
    const float ax[4]={1.f,0.f,f,f},ay[4]={0.f,1.f,f,-f};
    float conflict[4]={},trials[4]={},rhs=0.f,precision=0.f,fit=0.f,skipped=0.f;
    for(int j=0;j<n;++j){
        const float *T=poses+12*j;
        const uint16_t *d=depth+j*w*h;
        float3 h0=rotate(T,X);
        h0.x+=T[3];h0.y+=T[7];h0.z+=T[11];
        if(!(h0.z>.20f&&h0.z<=8.2f))continue;
        float ux=h0.x/h0.z,uy=h0.y/h0.z;
        float tx=ux*K[0]+K[2],ty=uy*K[1]+K[3];
        float m=sample(d,w,h,tx,ty);
        if(!(m>0.f))continue;
        float e=m-h0.z;
        float radius=fminf(.125f,.020f+.006f*h0.z*h0.z);
        if(fabsf(e)>1.75f*radius){
            skipped+=1.f;
            continue;
        }
        float3 normal=rotate(T,N);
        // A single surface is expected at the sampled pixel, not at the exact subpixel projection.
        float dn=(normal.x*(floorf(tx+.5f)-K[2])/K[0]
                 +normal.y*(floorf(ty+.5f)-K[3])/K[1]+normal.z);
        float cos2=dn*dn/(1.f+ux*ux+uy*uy);
        float wgt=cos2/(1.f+(e/radius)*(e/radius));
        float residual=dn*m-(normal.x*h0.x+normal.y*h0.y+normal.z*h0.z);
        precision+=wgt;
        rhs+=wgt*residual;
        fit+=1.f;
        float3 u=rotate(T,U),v=rotate(T,V);
        // A positive gap at the projected endpoint is measured free space.
        // Foreground occlusion and missing depth have no vote.
        #pragma unroll
        for(int k=0;k<4;k++){
            float a=1.65f*p[7]*ax[k],b=1.65f*p[8]*ay[k];
            float dx=a*u.x+b*v.x,dy=a*u.y+b*v.y,dz=a*u.z+b*v.z;
            #pragma unroll
            for(int side=-1;side<=1;side+=2){
                float q=h0.z+side*dz;
                if(q<=.2f)continue;
                float read=sample(d,w,h,(h0.x+side*dx)*K[0]/q+K[2],
                                   (h0.y+side*dy)*K[1]/q+K[3]);
                float clearance=read-q;
                float eps=fmaxf(.055f,1.75f*radius);
                if(read<=0.f||clearance < -eps)continue;
                trials[k]+=1.f;
                conflict[k]+=(clearance>eps);
            }
        }
    }
    float *out=data+12*i;
    out[0]=rhs;out[1]=precision;out[2]=fit;out[3]=skipped;
    for(int k=0;k<4;k++){
        out[4+k]=trials[k];out[8+k]=conflict[k];
    }
}
}

extern "C" int tangent_evidence(void *stream,int n,int count,int w,int h,const float *fields,
        const float *poses,const uint16_t *depth,const float *K,float *data){
    if(n<1||count<1||count>2000000||w<4||h<4||w>4096||h>4096||
       static_cast<int64_t>(n)*w*h>600000000||!fields||!poses||!depth||!K||!data)return -1;
    gather<<<(count+127)/128,128,0,static_cast<cudaStream_t>(stream)>>>(n,count,w,h,fields,poses,depth,K,data);
    return int(cudaGetLastError());
}
