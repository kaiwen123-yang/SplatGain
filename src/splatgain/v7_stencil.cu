// Projected rank-one precision increments. All cameras contribute to the same atom.
#include <cuda_runtime.h>
#include <cmath>

__global__ void collect(int B,int H,int W,int N,int tile,int n,
        const int* off,const int* flat,const float* uv,const float* conic,
        const float* z,const float* op,const float* slope,
        const float* level,const float* fraction,const float* votes,const float* depth,
        const float* total,float penalty,float guard,float boost,float* sums) {
    const int b=blockIdx.z,x=blockIdx.x*tile+threadIdx.x,y=blockIdx.y*tile+threadIdx.y;
    if(x>=W||y>=H)return;
    int tap=(b*H+y)*W+x;
    float action=votes[tap],d=depth[tap],A=total[tap];
    bool measured=d>=.3f&&d<=8.f;
    if(!measured && action==0.f && !(A>=.5f&&guard>0.f))return;
    int k=(b*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    int first=off[k],last=k+1==B*gridDim.x*gridDim.y?n:off[k+1];
    float trans=1.f;
    for(int j=first;j<last;j++){
        const int i=flat[j];
        float u=x+.5f-uv[2*i],v=y+.5f-uv[2*i+1];
        float e=.5f*(conic[3*i]*u*u+conic[3*i+2]*v*v)+conic[3*i+1]*u*v;
        if(e<0.f||e>5.55f)continue;
        float a=fminf(.999f,op[i]*expf(-e));
        if(a<1.f/255.f)continue;
        float visibility=trans;
        trans*=(1.f-a);
        // A real rear target may require peeling several opaque atoms.
        bool targeted=(action!=0.f)&&z[i]<level[tap];
        bool peel=targeted&&action>0.f;
        bool measured_here=measured&&fabsf(d-z[i])<.05f;
        float target=0.f,weight=0.f;
        if(peel){
            float desired=-expm1f(fraction[tap]*log1pf(-a));
            target=fminf(7.f,boost*fmaxf(0.f,logf(a/fmaxf(1.e-7f,desired))));
            weight=action;
        }else if(targeted){
            weight=-.55f*action;
        }else if(measured_here){
            weight=penalty*(.3f+.7f*visibility);
        }
        // A single-site sensitivity term, not a joint coverage guarantee.
        if(A>=.5f && A<.9999f && guard>0.f){
            float leftover=1.f-(1.f-A)/(1.f-a);
            if(leftover<.56f)weight+=guard*visibility;
        }
        if(weight<=0.f)continue;
        float w=a*weight;
        // A coverage term penalises any reduction, so it adds no right-hand side.
        float rhs=peel?a*action*target:0.f;
        for(int p=0;p<3;++p){
            const float* project=slope+9*i+3*p;
            float m=project[0]*u+project[1]*v;
            m=fminf(3.4f,fmaxf(-3.4f,m));
            float* q=sums+24*i+8*p;
            float m2=m*m;
            atomicAdd(q,w);
            atomicAdd(q+1,w*m);
            atomicAdd(q+2,w*m2);
            atomicAdd(q+3,w*m2*m);
            atomicAdd(q+4,w*m2*m2);
            if(rhs!=0.f){
                atomicAdd(q+5,rhs);
                atomicAdd(q+6,rhs*m);
                atomicAdd(q+7,rhs*m2);
            }
        }
    }
}

__global__ void integrate(int B,int N,int L,const float* grid,const float* slopes,const float* source,float* out){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=N*3*L)return;
    int i=j/L;
    float lam=grid[j%L];
    float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f;
    for(int b=0;b<B;++b){
        int k=b*N*3+i;
        const float* q=source+8*k;
        if(q[0]<=0.f)continue;
        float d=lam/(1.f+2.f*lam*slopes[3*k+2]);
        float f=d*d;
        a0+=2.f*d*q[7]-f*q[4];
        a1+=4.f*d*q[6]-4.f*f*q[3];
        a2+=2.f*d*q[5]-6.f*f*q[2];
        a3-=4.f*f*q[1];
        a4-=f*q[0];
    }
    out[5*j]+=a0; out[5*j+1]+=a1; out[5*j+2]+=a2; out[5*j+3]+=a3; out[5*j+4]+=a4;
}

extern "C" int stencil(int B,int H,int W,int N,int tile,int n,int L,
        const int* off,const int* flat,const float* uv,const float* conic,
        const float* z,const float* op,const float* slope,const float* level,
        const float* fraction,const float* votes,const float* depth,const float* total,
        const float* grid,float* sums,float* out,float penalty,float guard,float boost,cudaStream_t stream){
    dim3 blocks((W+tile-1)/tile,(H+tile-1)/tile,B);
    collect<<<blocks,dim3(tile,tile),0,stream>>>(B,H,W,N,tile,n,off,flat,uv,conic,z,op,
          slope,level,fraction,votes,depth,total,penalty,guard,boost,sums);
    int err=(int)cudaGetLastError();
    if(err)return err;
    integrate<<<(N*3*L+127)/128,128,0,stream>>>(B,N,L,grid,slope,sums,out);
    return (int)cudaGetLastError();
}
