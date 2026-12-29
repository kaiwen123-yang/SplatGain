// An opacity coordinate step conditioned on all other primitives.
// Evaluate colour at every exposed pixel, even if the depth sensor did not return.
#include "v7_barrier.cu"
__global__ void derivative(int B,int H,int W,int N,int old,int tile,int length,int start,
    const int* offsets,const int* ids,const float* uv,const float* co,const float* z,const float* basis,
    const float* alpha,const int* owners,const unsigned char* rgb,const float* depth,
    const float* front,const float* rear,const float* gate,float* dst) {
    int b=blockIdx.z,x=blockIdx.x*tile+threadIdx.x,y=blockIdx.y*tile+threadIdx.y;
    if(x>=W||y>=H)return;
    int t=(b*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    int p=(b*H+y)*W+x;
    float xp=x+.5f,yp=y+.5f,T=1.f,sum=0.f,colour[3]={0.f,0.f,0.f};
    int lo=offsets[t],hi=t+1<B*gridDim.y*gridDim.x?offsets[t+1]:length;
    bool active=false;
    for(int l=lo;l<hi;++l){
        int j=ids[l],i=j-b*N;
        float k=footprint(j,xp,yp,uv,co);
        if(k<1.f/255.f)continue;
        active|=i>=old;
        float v=fminf(.999f,k*alpha[i]);
        if(v<1.f/255.f)continue;
        #pragma unroll
        for(int a=0;a<3;a++)colour[a]+=T*v*basis[14*i+11+a];
        sum+=T*v*z[j];
        T*=1.f-v;
    }
    if(!active)return;
    float residual[3];
    #pragma unroll
    for(int a=0;a<3;a++){
        colour[a]+=.05f*T;
        residual[a]=rgb[3*p+a]/255.f-colour[a];
    }
    float prefix=1.f,moment=0.f,before[3]={0.f,0.f,0.f};
    float truth=depth[p],back=rear[p],w=gate[p],A=1.f-T;
    for(int l=lo;l<hi;l++){
        int j=ids[l],i=j-b*N;
        float k=footprint(j,xp,yp,uv,co);
        if(k<1.f/255.f)continue;
        float v=fminf(.999f,k*alpha[i]);
        if(v<1.f/255.f)v=0.f;
        const float* c=basis+14*i+11;
        if(i>=old&&owners[i-old]!=start+b){
            float f=k/(1.f-v);
            float hh=0.f,rr=0.f;
            #pragma unroll
            for(int a=0;a<3;++a){
                float derivative=f*(prefix*c[a]-(colour[a]-before[a]));
                rr+=derivative*residual[a];
                hh+=derivative*derivative;
            }
            float hz=f*(prefix*z[j]-(sum-moment));
            float ha=f*T;
            float wt=prefix*k;
            if(wt>1.e-6f){
                float* out=dst+12*(i-old);
                atomicAdd(out,rr/3.f);
                atomicAdd(out+1,hh/3.f);
                atomicAdd(out+2,wt);
                atomicAdd(out+3,wt*wt);
                if(truth>=.3f&&truth<=8.){
                    float grad=hz-ha*truth;
                    float interval=truth*A-sum;
                    float s=1.f/(1.f+100.f*interval*interval);
                    atomicAdd(out+4,grad*interval*s);
                    atomicAdd(out+5,grad*grad*s);
                    if(fabsf(z[j]-truth)<.04f)atomicAdd(out+6,wt);
                    if(truth-z[j]>.1f)atomicAdd(out+7,wt);
                }
                if(w>0.f&&back>front[p]+.1f&&back>z[j]+.1f){
                    atomicAdd(out+8,w*wt*wt);
                    atomicAdd(out+9,w*wt);
                }
                if(A<.60f)atomicAdd(out+10,wt);
                if(rr<0.f)atomicAdd(out+11,-rr/3.f);
            }
        }
        if(v>0.f){
            #pragma unroll
            for(int a=0;a<3;a++)before[a]+=prefix*v*c[a];
            moment+=prefix*v*z[j];
            prefix*=1.f-v;
            if(prefix<1.e-7f)break;
        }
    }
}

extern "C" int refine_birth(int B,int H,int W,int N,int old,int tile,int length,int start,
    const int* offsets,const int* ids,const float* uv,const float* co,const float* z,
    const float* basis,const float* alpha,const int* owner,const unsigned char* rgb,const float* depth,
    const float* front,const float* rear,const float* gate,float* dst,cudaStream_t stream){
    derivative<<<dim3((W+tile-1)/tile,(H+tile-1)/tile,B),dim3(tile,tile),0,stream>>>(
        B,H,W,N,old,tile,length,start,offsets,ids,uv,co,z,basis,alpha,owner,rgb,depth,front,rear,gate,dst);
    return (int)cudaGetLastError();
}
