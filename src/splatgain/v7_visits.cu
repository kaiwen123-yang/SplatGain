// One support/conflict record per atom and per independent time partition.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

__global__ void project_visits(int count,int n,int h,int w,const float* cloud,const float* views,
        const float* K,const float* data,const uint8_t* rgb,const int* labels,float* votes) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=count) return;
    float a[2][12]={};
    const float* g=cloud+14*i;
    for(int t=0;t<n;++t){
        const float* p=views+t*16;
        float z=p[8]*g[0]+p[9]*g[1]+p[10]*g[2]+p[11];
        if(!(z>.15f && z<8.2f)) continue;
        float u=K[0]*(p[0]*g[0]+p[1]*g[1]+p[2]*g[2]+p[3])/z+K[2];
        float v=K[1]*(p[4]*g[0]+p[5]*g[1]+p[6]*g[2]+p[7])/z+K[3];
        if(!(u>=1.f&&v>=1.f&&u<w-2.f&&v<h-2.f)) continue;
        int x=__float2int_rn(u), y=__float2int_rn(v);
        int pos=(t*h+y)*w+x;
        float* f=a[labels[t]];
        f[0]+=1.f;
        float eps=fminf(.065f,.014f+.005f*z*z);
        float center=data[pos];
        float d=center-z;
        bool ok=center>=.3f && center<=8.f;
        f[1]+=float(ok);
        bool own=ok&&fabsf(d)<=eps;
        f[2]+=float(own);
        f[3]+=float(ok&&d>.10f);
        f[4]+=float(ok&&d<-.10f);
        bool clear=true, close=false, old=false;
        float color=1.f;
        float mind=100.f;
        for(int j=-1;j<=1;++j)for(int k=-1;k<=1;++k){
            int ix=pos+j*w+k;
            float m=data[ix];
            bool good=m>=.30f && m<=8.f;
            clear=clear&&(good&&m>z+.10f);
            if(!good) continue;
            mind=fminf(mind,fabsf(m-z));
            old=old||(fabsf(m-z)<.10f);
            if(fabsf(m-z)>eps) continue;
            close=true;
            float delta=0.f;
            for(int r=0;r<3;++r)delta+=fabsf(rgb[3*ix+r]/255.f-g[11+r]);
            color=fminf(color,delta/3.f);
        }
        f[5]+=float(clear);
        f[6]+=float(close);
        f[7]+=float(close&&color<.08f);
        f[8]+=float(old);
        f[9]+=float(ok&&d>.10f&&!old);
        f[10]+=close?color:0.f;
        f[11]+=old?mind:0.f;
    }
    for(int j=0;j<24;++j)votes[24*i+j]=a[j/12][j%12];
}

extern "C" int project_visits_cuda(int count,int n,int h,int w,const float* cloud,
    const float* views,const float* K,const float* data,const uint8_t* rgb,const int* labels,
    float* votes,cudaStream_t stream) {
    project_visits<<<(count+127)/128,128,0,stream>>>(count,n,h,w,cloud,views,K,data,rgb,labels,votes);
    return int(cudaGetLastError());
}
