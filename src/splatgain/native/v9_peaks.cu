// Point-wise support before alpha composition. The input index array belongs to gsplat.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {
struct Site {
    float2 mean;
    float3 Q;
    float z;
    float peak;
    int id;
};

__global__ void separate(int w,int h,int n,int length,const float *g,
                         const float2 *uv,const float3 *Q,const float *z,
                         const int *start,const int *ids,float *dst){
    const int v=blockIdx.z, tid=threadIdx.x;
    const int x=blockIdx.x*16+(tid%16), y=blockIdx.y*16+(tid/16);
    const int tile=(v*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    const int end=tile+1==gridDim.z*gridDim.y*gridDim.x ? length : start[tile+1];
    const bool inside=x<w && y<h;
    __shared__ Site sites[256];
    float hi=0.f,lo=0.f,d=0.f,next=0.f,T=1.f,first=0.f;
    int number=0,id=-1;
    for(int base=start[tile];base<end;base+=256){
        if(base+tid<end){
            int k=ids[base+tid], j=k-v*n;
            sites[tid]=Site{uv[k],Q[k],z[k],g[14*j+10],j};
        }
        __syncthreads();
        if(inside){
            const int count=min(end-base,256);
            for(int j=0;j<count;++j){
                Site s=sites[j];
                float a=x+.5f-s.mean.x,b=y+.5f-s.mean.y;
                float power=.5f*(s.Q.x*a*a+s.Q.z*b*b)+s.Q.y*a*b;
                float alpha=fminf(.999f,s.peak*__expf(-power));
                if(power<0.f || alpha<1.f/255.f)continue;
                ++number;
                T*=1.f-alpha;
                if(first==0.f && alpha>=.5f)first=s.z;
                if(alpha>hi){
                    lo=hi;next=d;
                    hi=alpha;d=s.z;id=s.id;
                }else if(alpha>lo){
                    lo=alpha;next=s.z;
                }
            }
        }
        __syncthreads();
    }
    if(!inside)return;
    float *p=dst+((v*h+y)*w+x)*8;
    p[0]=hi;p[1]=lo;p[2]=d;p[3]=next;
    p[4]=1.f-T;p[5]=float(number);p[6]=first;p[7]=float(id);
}
}

extern "C" int peak_support(cudaStream_t stream,int v,int w,int h,int n,int length,
                             const float *g,const float2 *uv,const float3 *Q,
                             const float *z,const int *start,const int *ids,float *dst){
    if(v<1||v>1024||w<1||h<1||n<1||n>=(1<<24)||length<0||
       int64_t(v)*w*h*8>=INT32_MAX||int64_t(v)*n>=INT32_MAX)return -1;
    dim3 shape((w+15)/16,(h+15)/16,v);
    separate<<<shape,256,0,stream>>>(w,h,n,length,g,uv,Q,z,start,ids,dst);
    return int(cudaGetLastError());
}
