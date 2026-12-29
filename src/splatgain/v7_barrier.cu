// Conditional feasibility for every mixture of the admitted opacity edits.
// All operations are on one fixed, sorted tile list of a decoded SGX basis.
#include <cuda_runtime.h>

struct Range { float empty,low,high; };

__device__ inline float effect(float kernel,int alpha) {
    float value=kernel*(alpha/255.f);
    return value<1.f/255.f?0.f:fminf(.999f,value);
}
__device__ inline float footprint(int j,float x,float y,const float* uv,const float* conic) {
    float u=uv[2*j]-x,v=uv[2*j+1]-y;
    float e=.5f*(conic[3*j]*u*u+conic[3*j+2]*v*v)+conic[3*j+1]*u*v;
    return e<0.f||e>5.55f?0.f:__expf(-e);
}

__device__ inline void update(Range& p,float a,float b,float z,float lower,float upper) {
    p.empty*=1.f-fminf(a,b);
    float l=z-lower-p.low, u=z-upper-p.high;
    p.low+=fminf(l*a,l*b);
    p.high+=fmaxf(u*a,u*b);
}

struct Ray {
    int begin,end,offset;
    float x,y;
    const int* ids;
    const float *uv,*co,*z;
    const unsigned char *start,*target;
};

__device__ inline Range evaluate(const Ray& ray,int step,float center,float band) {
    Range state={1.f,0.f,0.f};
    for(int l=ray.end-1;l>=ray.begin;--l) {
        int j=ray.ids[l],i=j-ray.offset;
        float k=footprint(j,ray.x,ray.y,ray.uv,ray.co);
        if(k<1.f/255.f)continue;
        int x=ray.start[i], y=x+((int(ray.target[i])-x)*step)/256;
        float a=effect(k,x), b=effect(k,y);
        update(state,a,b,ray.z[j],center-band,center+band);
    }
    return state;
}

__device__ inline bool safe(Range state,bool test) {
    return state.empty<=.5f&&(!test||(state.low>=0.f&&state.high<=0.f));
}

__global__ void restrict_kernel(int B,int H,int W,int N,int tile,int length,int mode,
                  const int* off,const int* ids,const float* uv,const float* co,const float* z,
                  const unsigned char* before,const unsigned char* after,const float* reference,
                  int* permit,int* stats) {
    int b=blockIdx.z,x=blockIdx.x*tile+threadIdx.x,y=blockIdx.y*tile+threadIdx.y;
    if(x>=W||y>=H)return;
    int t=(b*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    int p=(b*H+y)*W+x;
    float truth=reference[p];
    bool known=truth>=.3f&&truth<=8.f;
    if(!known&&mode==3)return;
    Ray ray={off[t],t+1<B*gridDim.y*gridDim.x?off[t+1]:length,b*N,x+.5f,y+.5f,ids,uv,co,z,before,after};
    // Compose the unedited field; skip rays that cannot be affected.
    bool touched=false;
    float trans=1.f,sum=0.f;
    for(int l=ray.begin;l<ray.end;++l) {
        int j=ids[l],i=j-ray.offset;
        float k=footprint(j,ray.x,ray.y,uv,co);
        if(k<1.f/255.f)continue;
        float a=effect(k,before[i]),c=effect(k,after[i]);
        if(a!=c)touched=true;
        sum+=trans*a*z[j];
        trans*=1.f-a;
    }
    if(!touched||trans>.5f)return;
    float error=fabsf(sum/(1.f-trans)-truth);
    bool test=(mode==1||mode==2)&&known&&error<=.10f;
    float eps=mode==2&&error<=.02f?.02f:.10f;
    Range all=evaluate(ray,256,truth,eps);
    // The counters are diagnostics; returned per-atom bounds are the only state changes.
    atomicAdd(stats,1);
    if(test)atomicAdd(stats+1,1);
    if(safe(all,test))return;
    bool geometry=test&&(all.low<0.f||all.high>0.f);
    if(all.empty>.5f)atomicAdd(stats+2,1);
    if(geometry)atomicAdd(stats+3,1);
    int a=0,c=256;
    for(int j=0;j<8;++j) {
        int m=(a+c)>>1;
        if(safe(evaluate(ray,m,truth,eps),test))a=m;
        else c=m;
    }
    for(int l=ray.begin;l<ray.end;++l) {
        int j=ids[l],i=j-ray.offset;
        if(before[i]==after[i]||(!geometry&&before[i]<after[i]))continue;
        float k=footprint(j,ray.x,ray.y,uv,co);
        if(k<1.f/255.f||effect(k,before[i])==effect(k,after[i]))continue;
        atomicMin(permit+i,a);
    }
}

extern "C" int barrier(int B,int H,int W,int N,int tile,int length,int mode,
                  const int* off,const int* ids,const float* uv,const float* co,const float* z,
                  const unsigned char* before,const unsigned char* after,const float* reference,
                  int* permit,int* stats,cudaStream_t stream) {
    dim3 grid((W+tile-1)/tile,(H+tile-1)/tile,B);
    restrict_kernel<<<grid,dim3(tile,tile),0,stream>>>(B,H,W,N,tile,length,mode,off,ids,uv,co,z,
                                                      before,after,reference,permit,stats);
    return (int)cudaGetLastError();
}
