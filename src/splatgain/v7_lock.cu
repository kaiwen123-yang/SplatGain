// Diagnose the rare difference between a full recurrence and the emitted renderer.
// Each failed ray returns the union of all atoms whose endpoint amplitudes differ.
#include "v7_barrier.cu"

struct Composite {
    float T,z,partial,acc;
    bool end;
    __device__ void add(float a,float depth){
        z+=T*a*depth;
        if(T*(1.f-a)<=1.e-4f)end=true;
        if(!end){partial+=T*a*depth;acc+=T*a;}
        T*=1.f-a;
    }
    __device__ bool valid(float d,float epsilon){
        return T<=.5f&&fabsf(z/(1.f-T)-d)<=epsilon;
    }
    __device__ bool stopped(float d,float epsilon){
        return acc>=.5f&&fabsf(partial/acc-d)<=epsilon;
    }
};

__global__ void mark(int B,int H,int W,int N,int tile,int count,
                      const int* offsets,const int* ids,const float* uv,const float* co,const float* z,
                      const unsigned char* initial,const unsigned char* target,
                      const float* d,const float* tolerance,int* locked,int* statistics) {
    int b=blockIdx.z,x=blockIdx.x*tile+threadIdx.x,y=blockIdx.y*tile+threadIdx.y;
    if(x>=W||y>=H)return;
    int p=(b*H+y)*W+x;
    float eps=tolerance[p];
    if(eps<=0.f)return;
    int j=(b*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    int begin=offsets[j],end=j+1<B*gridDim.x*gridDim.y?offsets[j+1]:count;
    Composite orig={1.f,0.f,0.f,0.f,false},after={1.f,0.f,0.f,0.f,false};
    int changes=0;
    for(int h=begin;h<end;h++){
        int m=ids[h],i=m-b*N;
        float power=footprint(m,x+.5f,y+.5f,uv,co);
        float a=effect(power,initial[i]),t=effect(power,target[i]);
        orig.add(a,z[m]);
        after.add(t,z[m]);
        if(a!=t){
            atomicExch(locked+i,1);
            changes++;
        }
    }
    float truth=d[p];
    atomicAdd(statistics,1);
    if(!orig.valid(truth,eps))atomicAdd(statistics+1,1);
    else if(after.valid(truth,eps))atomicAdd(statistics+2,1);
    else atomicAdd(statistics+3,1);
    if(orig.stopped(truth,eps)&&!after.stopped(truth,eps))atomicAdd(statistics+4,1);
    if(!changes)atomicAdd(statistics+5,1);
}

extern "C" int lock_changes(int B,int H,int W,int N,int tile,int length,
                            const int* off,const int* ids,const float* uv,const float* co,const float* z,
                            const unsigned char* initial,const unsigned char* target,const float* d,
                            const float* tolerance,int* locked,int* statistics,cudaStream_t stream) {
    dim3 grid((W+tile-1)/tile,(H+tile-1)/tile,B);
    mark<<<grid,dim3(tile,tile),0,stream>>>(B,H,W,N,tile,length,off,ids,uv,co,z,initial,target,d,tolerance,
                                              locked,statistics);
    return (int)cudaGetLastError();
}
