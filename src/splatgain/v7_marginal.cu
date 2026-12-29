// Per-ray single-edit counterfactuals under fixed projection and depth order.
// Old rows change only peak opacity. Birth rows start at zero. No target mask.
#include <cuda_runtime.h>

__device__ inline float opacity(int i,const float* uv,const float* co,float x,float y){
    float u=uv[2*i]-x,v=uv[2*i+1]-y;
    float e=.5f*(co[3*i]*u*u+co[3*i+2]*v*v)+co[3*i+1]*u*v;
    return e>=0.f&&e<=5.55f?__expf(-e):0.f;
}
__device__ inline float peak(float a){
    return a>=1.f/255.f?fminf(.999f,a):0.f;
}
__device__ inline float ramp(float x,float start,float width){
    return fminf(1.f,fmaxf(0.f,(x-start)/width));
}
__device__ inline void addpair(float *p,float v){
    if(v>1.e-7f)atomicAdd(p,v);
    if(v< -1.e-7f)atomicAdd(p+1,-v);
}
__device__ inline float quality(float x,float a){
    return (1.f-ramp(fabsf(x),.06f,.08f))*ramp(a,.45f,.1f);
}

__global__ void marg(int B,int W,int H,int tile,int count,int N,int old,int first_frame,
  const int *offsets,const int *flat,const float *uv,const float *co,const float *depth,
  const float *field,const float *trial,const int *owner,const float *d,const unsigned char *rgb,
  float *out,int rate){
    int b=blockIdx.z, x=blockIdx.x*tile+threadIdx.x, y=blockIdx.y*tile+threadIdx.y;
    if(x>=W||y>=H)return;
    if(rate>1&&((x+3*y+first_frame+b)%rate)!=0)return;
    int pix=(b*H+y)*W+x;
    float truth=d[pix];
    if(!(truth>=.30f&&truth<=8.f))return;
    int k=(b*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    int begin=offsets[k],end=k+1<gridDim.x*gridDim.y*B?offsets[k+1]:count;
    float total=0.f,T=1.f,xp=x+.5f,yp=y+.5f;
    float c[3]={0.f,0.f,0.f};
    // No early stop: the formula needs the baseline suffix even behind saturated occluders.
    for(int l=begin;l<end;++l){
        int j=flat[l],i=j-b*N;
        if(i>=old)continue;
        const float *p=field+14*i;
        float a=peak(p[10]*opacity(j,uv,co,xp,yp));
        if(a==0.f)continue;
        total+=T*a*depth[j];
        #pragma unroll
        for(int u=0;u<3;++u)c[u]+=T*a*p[11+u];
        T*=1.f-a;
    }
    float a0=1.f-T,err=total/fmaxf(1.e-7f,a0)-truth;
    float bg=.05f*T,color=0.f;
    #pragma unroll
    for(int u=0;u<3;++u){
        c[u]+=bg;
        color+=fabsf(c[u]-rgb[3*pix+u]/255.f);
    }
    float prefix=1.f,z0=0.f,r[3]={0.f,0.f,0.f};
    for(int l=begin;l<end;++l){
        int j=flat[l],i=j-b*N;
        const float *p=field+14*i;
        float kernel=opacity(j,uv,co,xp,yp);
        float a=i<old?peak(p[10]*kernel):0.f;
        float t=peak(trial[i]*kernel);
        float dz=depth[j];
        float dmass=prefix*(t-a);
        if((a!=t)&&owner[i]!=first_frame+b){
            float* dest=out+18*i;
            if(fabsf(dmass)>1.e-7f){
                // ΔA=(t-a)T_final/(1-a), after insertion into the baseline.
                float f=(t-a)/(1.f-a);
                float a1=fminf(1.f,fmaxf(0.f,a0+f*T));
                float z1=total+f*(prefix*dz-(total-z0));
                float e=z1/fmaxf(1.e-7f,a1)-truth;
                float diff=quality(e,a1)-quality(err,a0);
                addpair(dest,diff);
                addpair(dest+2,ramp(a1,.40f,.25f)-ramp(a0,.40f,.25f));
                float cost=fminf(.5f,fabsf(err))*.5f+fminf(.1f,fabsf(err));
                float next=fminf(.5f,fabsf(e))*.5f+fminf(.1f,fabsf(e));
                addpair(dest+4,cost-next);
                bool good0=a0>=.5f&&fabsf(err)<=.1f,good1=a1>=.5f&&fabsf(e)<=.1f;
                addpair(dest+6,(int)good1-(int)good0);
                addpair(dest+8,(int)(a1>=.5f)-(int)(a0>=.5f));
                addpair(dest+10,(int)(a0>=.5f&&err<-.1f)-(int)(a1>=.5f&&e<-.1f));
                float now=0.f;
                #pragma unroll
                for(int u=0;u<3;++u){
                    float value=c[u]+f*(prefix*p[11+u]-(c[u]-r[u]));
                    now+=fabsf(value-rgb[3*pix+u]/255.f);
                }
                addpair(dest+12,(color-now)/3.f);
                if(fabsf(dz-truth)<=.055f)atomicAdd(dest+14,fabsf(dmass));
                if(dz<truth-.10f)atomicAdd(dest+15,fabsf(dmass));
                atomicAdd(dest+16,fabsf(dmass));
                if(a0<.5f)atomicAdd(dest+17,fabsf(dmass));
            }
        }
        if(a>0.f){
            z0+=prefix*a*dz;
            #pragma unroll
            for(int u=0;u<3;++u)r[u]+=prefix*a*p[11+u];
            prefix*=1.f-a;
        }
        if(prefix<1.e-7f)break;
    }
}

extern "C" int marginal(int B,int W,int H,int tile,int count,int N,int old,int first_frame,
   const int* offsets,const int* flat,const float* uv,const float* co,const float* z,
   const float *field,const float *trial,const int *owner,const float* truth,const unsigned char* rgb,
   float *out,int rate,cudaStream_t stream){
    dim3 blocks((W+tile-1)/tile,(H+tile-1)/tile,B);
    marg<<<blocks,dim3(tile,tile),0,stream>>>(B,W,H,tile,count,N,old,first_frame,offsets,flat,uv,co,z,
                                                 field,trial,owner,truth,rgb,out,rate);
    return (int)cudaGetLastError();
}
