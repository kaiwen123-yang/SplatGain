// Test a *common* integer translation of a measured centre and its two neighbours.
// This kernel is used exclusively by the evaluator, never to generate labels for writing.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {
__device__ inline bool measured(double x){return x>=.30 && x<=8.;}

__global__ void minimum(const int2 *pixels,const double *expected,const double *depth,
                        int points,int cameras,int w,int h,int distance,uint8_t *out){
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=points*cameras)return;
    int view=id/points;
    const int2 *p=pixels+3*id;
    const double *q=expected+3*id;
    const double *frame=depth+view*w*h;
    const int2 a=p[0],b=p[1],c=p[2];
    const bool separate=(a.x!=b.x||a.y!=b.y)&&(a.x!=c.x||a.y!=c.y)&&(b.x!=c.x||b.y!=c.y);
    const bool centre=measured(q[1]);
    const bool all=centre&&measured(q[0])&&measured(q[2])&&separate;
    int best=99,whole=99,precise=99,strict=99;
    for(int dy=-4;dy<=4;++dy){
        for(int dx=-4;dx<=4;++dx){
            const int r=max(abs(dx),abs(dy));
            if(!centre||r>=strict)continue;
            const int move=dx+distance;
            const int x=b.x+move,y=b.y+dy;
            if(x<0||x>=w||y<0||y>=h)continue;
            const double z=frame[y*w+x];
            if(!measured(z)||fabs(z-q[1])>.10)continue;
            best=min(best,r);
            if(fabs(z-q[1])<=.02)precise=min(precise,r);
            if(!all)continue;
            const int l=a.x+move,t=a.y+dy,u=c.x+move,v=c.y+dy;
            if(l<0||l>=w||u<0||u>=w||t<0||t>=h||v<0||v>=h)continue;
            const double left=frame[t*w+l],right=frame[v*w+u];
            if(!measured(left)||!measured(right)||left-z<=.1000001||right-z<=.1000001)continue;
            const double err=fmax(fabs(z-q[1]),fmax(fabs(left-q[0]),fabs(right-q[2])));
            if(err<=.10)whole=min(whole,r);
            if(err<=.02)strict=min(strict,r);
        }
    }
    out[4*id]=uint8_t(best);
    out[4*id+1]=uint8_t(whole);
    out[4*id+2]=uint8_t(precise);
    out[4*id+3]=uint8_t(strict);
}
}

extern "C" int profile_shift(void *stream,const int2 *pixels,const double *expected,
        const double *depth,int points,int cameras,int w,int h,int distance,uint8_t *out){
    if(!pixels||!expected||!depth||!out||points<1||cameras<1||cameras>32||w<4||h<4||
       w>4096||h>4096||distance<0||distance>64||int64_t(points)*cameras>100000000)return -1;
    minimum<<<(points*cameras+127)/128,128,0,static_cast<cudaStream_t>(stream)>>>(
        pixels,expected,depth,points,cameras,w,h,distance,out);
    return int(cudaGetLastError());
}
