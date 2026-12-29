#pragma once
// Two optical rows per site, eight shared splat columns per tile, six common camera columns.
#include "types.cuh"
#include <math_constants.h>
namespace sg::aperture {
constexpr int T=64,G=32,N=G*T,ROW=37,ATTR=57,CUES=59,OBS=8,MSG=28;
struct Equation {
    float c[2][15],f[2],den,role[4],layer[3],old_damp;
};
struct Local {
    float inv[8][8],t[8][6],d[8],H[6][7];
};
struct Camera {
    float v[6],cov[6][6];
};
__device__ inline float sig(float a){return 1.f/(1.f+expf(-a));}

template<int M>
__device__ inline void normalized(const float *src,float *dst){
    float m=src[0],sum=0.f;
    for(int i=1;i<M;++i)m=fmaxf(src[i],m);
    for(int i=0;i<M;++i){dst[i]=expf(src[i]-m);sum+=dst[i];}
    for(int i=0;i<M;++i)dst[i]/=sum;
}
__global__ void equations_k(const float* input,const float* state,Equation* dest){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N)return;
    Equation &q=dest[i];
    const float* b=input+i*ROW;
    const float* s=state+i*20;
    normalized<3>(s,q.layer);
    normalized<4>(s+3,q.role);
    float z=b[0],a=b[1],near=b[2],far=b[3];
    bool valid=b[4]>.5f&&near>.25f;
    float first=near>.25f?q.layer[0]:0.f;
    float back=near>.25f&&far>near+.1f?q.layer[1]:0.f;
    float mix=back/(first+back+.0001f);
    q.old_damp=s[11];
    q.den=.35f+7.f*sig(s[12])*(1.f-.75f*q.role[3]);
    for(int k=0;k<2;k++){
        float w=valid?(.2f+1.8f*sig(s[9+k]))*(k?2.f:8.f):0.f;
        float target=k?(first+back)*fmaxf(0.f,.85f-a)+.08f*tanhf(s[8])
                     :first*(near-z)+back*(far-z)+.035f*tanhf(s[7]);
        for(int j=0;j<6;j++)q.c[k][j]=w*clamp(b[5+k*6+j],-.6f,.6f);
        for(int j=0;j<8;j++)q.c[k][6+j]=w*clamp(b[17+k*8+j],-1.5f,1.5f);
        q.c[k][14]=w*clamp(target,-1.f,1.f);
        q.f[k]=w*((1.f-mix)*clamp(b[33+k*2],-1.5f,1.5f)+mix*clamp(b[34+k*2],-1.5f,1.5f));
        q.den+=q.f[k]*q.f[k];
    }
}

template<int Size>
__device__ inline void invert(float (&v)[Size][Size*2+1]){
    int i=threadIdx.x/(2*Size),j=threadIdx.x%(2*Size);
    for(int k=0;k<Size;k++){
        float val=i<Size?v[i][j]:0.f;
        float diag=v[k][k];
        float mul=i<Size?v[i][k]/diag:0.f;
        float pivot=v[k][j];
        __syncthreads();
        if(i<Size)v[i][j]=i==k?val/diag:val-pivot*mul;
        __syncthreads();
    }
}

__global__ void patch_k(const Equation *data,Local* dst){
    __shared__ float parts[T][33],h[15][15],v[8][17];
    int p=blockIdx.x,t=threadIdx.x;
    const Equation *d=data+p*T;
    if(t<T){
        for(int i=0;i<15;i++){
            float u=d[t].c[0][i],z=d[t].c[1][i];
            parts[t][i]=u;
            parts[t][15+i]=z;
        }
        parts[t][30]=d[t].f[0];
        parts[t][31]=d[t].f[1];
        parts[t][32]=1.f/d[t].den;
    }
    __syncthreads();
    int i=t/15,j=t%15;
    if(i<15){
        float sum=0.f;
        #pragma unroll 4
        for(int a=0;a<T;a++){
            float z=parts[a][j],w=parts[a][15+j];
            float u=parts[a][30],b=parts[a][31];
            float dot=(u*z+b*w)*parts[a][32];
            sum+=parts[a][i]*(z-u*dot)+parts[a][15+i]*(w-b*dot);
        }
        if(i==j&&i>=6&&i<14){
            float e=0.f,w=0.f;
            for(int k=0;k<T;k++){e+=d[k].old_damp;w+=d[k].role[2];}
            sum+=.55f+12.f*sig(e/T)*(1.f-.75f*w/T);
        }
        h[i][j]=sum;
    }
    __syncthreads();
    if(t<64){
        v[t/8][t%8]=h[6+t/8][6+t%8];
        v[t/8][t%8+8]=(t/8==t%8);
    }
    __syncthreads();
    invert<8>(v);
    Local &o=dst[p];
    if(t<64)o.inv[t/8][t%8]=v[t/8][8+t%8];
    if(t<56){
        int row=t/7,c=t%7;
        float r=0.f;
        for(int k=0;k<8;k++)r+=v[row][8+k]*h[6+k][c==6?14:c];
        if(c==6)o.d[row]=r;
        else o.t[row][c]=r;
    }
    __syncthreads();
    if(t<42){
        int row=t/7,c=t%7;
        float r=h[row][c==6?14:c];
        for(int k=0;k<8;k++)r-=h[6+k][row]*(c==6?o.d[k]:o.t[k][c]);
        o.H[row][c]=r;
    }
}

__global__ void camera_k(const Local* src,const float* state,Camera* out){
    __shared__ float t[128][7],v[6][13],rhs[6];
    int k=threadIdx.x;
    for(int j=0;j<7;j++){
        float x=0.f;
        for(int i=k;i<N;i+=128)x+=state[i*20+13+j];
        t[k][j]=x;
    }
    __syncthreads();
    for(int i=64;i;i/=2){
        if(k<i)for(int j=0;j<7;j++)t[k][j]+=t[k+i][j];
        __syncthreads();
    }
    if(k<42){
        int i=k/7,j=k%7;
        float x=0.f;
        for(int p=0;p<G;p++)x+=src[p].H[i][j];
        float lambda=6.f+90.f*sig(t[0][0]/N);
        if(j==6)rhs[i]=x+lambda*1.5f*tanhf(t[0][i+1]/N);
        else{v[i][j]=x+(i==j?lambda:0.f);v[i][6+j]=float(i==j);}
    }
    __syncthreads();
    invert<6>(v);
    if(k<36)out->cov[k/6][k%6]=v[k/6][6+k%6];
    if(k<6){
        float value=0.f;
        for(int j=0;j<6;j++)value+=v[k][j+6]*rhs[j];
        out->v[k]=value;
    }
}

__global__ void rays_k(const Equation* data,const Local* blocks,const Camera* cp,
                 float* message,float* old,float* birth,bool deleted){
    int i=blockIdx.x*T+threadIdx.x;
    const Local &p=blocks[blockIdx.x];
    const Equation &a=data[i];
    const Camera &cam=*cp;
    __shared__ float o[8];
    int t=threadIdx.x;
    if(t<8){
        float r=p.d[t];
        for(int k=0;k<6;k++)r-=p.t[t][k]*cam.v[k];
        old[blockIdx.x*8+t]=o[t]=r;
    }
    __syncthreads();
    float *m=message+MSG*i;
    float gap[2],E[2][6],M[2][2];
    for(int j=0;j<2;j++){
        float x=0.f,y=0.f;
        for(int k=0;k<6;k++){
            float v=a.c[j][k];x+=v*cam.v[k];
            for(int h=0;h<8;h++)v-=a.c[j][6+h]*p.t[h][k];
            E[j][k]=v;
        }
        for(int k=0;k<8;k++)y+=a.c[j][6+k]*o[k];
        m[j]=x;m[2+j]=y;m[18+j]=a.c[j][14];
        gap[j]=a.c[j][14]-x-y;
        for(int k=0;k<2;k++)M[j][k]=float(j==k)-a.f[j]*a.f[k]/a.den;
    }
    float u=(a.f[0]*gap[0]+a.f[1]*gap[1])/a.den;
    m[20]=birth[i]=u;
    for(int j=0;j<2;j++){
        m[4+j]=a.f[j]*u;m[6+j]=gap[j]-m[4+j];m[8+j]=gap[j];
        m[10+j]=m[j];m[12+j]=m[2+j];m[14+j]=gap[j];m[16+j]=0.f;
    }
    if(deleted){
        float C[2][2]={};
        #pragma unroll
        for(int j=0;j<2;j++){
            #pragma unroll
            for(int l=0;l<6;l++){
                float d=0.f;
                for(int k=0;k<6;k++)d+=E[j][k]*cam.cov[k][l];
                C[j][0]+=d*E[0][l];
                C[j][1]+=d*E[1][l];
            }
            #pragma unroll
            for(int l=0;l<8;l++){
                float d=0.f;
                for(int k=0;k<8;k++)d+=a.c[j][6+k]*p.inv[k][l];
                C[j][0]+=d*a.c[0][6+l];
                C[j][1]+=d*a.c[1][6+l];
            }
        }
        float L[2][2];
        for(int j=0;j<2;j++)for(int k=0;k<2;k++)
             L[j][k]=C[j][0]*M[0][k]+C[j][1]*M[1][k];
        float det=fmaxf(1.e-8f,(1.f-L[0][0])*(1.f-L[1][1])-L[0][1]*L[1][0]);
        float r[2]={((1.f-L[1][1])*gap[0]+L[0][1]*gap[1])/det,
                    ((1.f-L[0][0])*gap[1]+L[1][0]*gap[0])/det};
        float y0=M[0][0]*r[0]+M[0][1]*r[1],y1=M[1][0]*r[0]+M[1][1]*r[1];
        float delta[6]={};
        for(int j=0;j<6;j++)for(int k=0;k<6;k++)
            delta[j]+=cam.cov[j][k]*(E[0][k]*y0+E[1][k]*y1);
        for(int j=0;j<2;j++){
            for(int k=0;k<6;k++)m[10+j]-=a.c[j][k]*delta[k];
            m[12+j]=m[18+j]-r[j]-m[10+j];
            m[14+j]=r[j];m[16+j]=L[j][j];
        }
    }
    for(int j=0;j<4;j++)m[21+j]=a.role[j];
    for(int j=0;j<3;j++)m[25+j]=a.layer[j];
    for(int j=0;j<MSG;j++)m[j]=asinhf(m[j]);
}

struct Solve {
    Buffer<Equation> rows{N};
    Buffer<Local> locals{G};
    Buffer<Camera> cam{1};
    Buffer<float> message{N*MSG},old{G*8},birth{N};
    void operator()(const float* optics,const float* raw,bool deleted=true){
        equations_k<<<N/128,128>>>(optics,raw,rows.ptr);
        patch_k<<<G,256>>>(rows.ptr,locals.ptr);
        camera_k<<<1,128>>>(locals.ptr,raw,cam.ptr);
        rays_k<<<G,T>>>(rows.ptr,locals.ptr,cam.ptr,message.ptr,old.ptr,birth.ptr,deleted);
        CUDA(cudaGetLastError());
    }
};
} // namespace sg::aperture
