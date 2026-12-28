// Accumulate independent depth support and directional opacity pressure.
// Inputs are one camera, unpacked gsplat tile lists, xyz,wxyz,s,alpha,rgb rows.
#include <cuda_runtime.h>
#include <cmath>

__device__ inline float density(int i, const float* g, const float* uv,
                                const float* co, float x, float y, float& u, float& v){
    float a=uv[2*i]-x, b=uv[2*i+1]-y;
    u=co[3*i]*a+co[3*i+1]*b;
    v=co[3*i+1]*a+co[3*i+2]*b;
    float t=0.5f*(a*u+b*v);
    if(t<0.f || t>5.55f) return 0.f;
    float alpha=fminf(.999f,g[14*i+10]*__expf(-t));
    return alpha<1.f/255.f?0.f:alpha;
}

__global__ void accumulate(int h,int w,int tile,int count,const int* ends,
    const int* ids,const float* g,const float* uv,const float* co,const float* z,
    const float* depth,const float* cam,float* sums){
    int x=blockIdx.x*tile+threadIdx.x, y=blockIdx.y*tile+threadIdx.y;
    if(x>=w||y>=h) return;
    float d=depth[y*w+x];
    if(!(d>=.3f&&d<=10.f)) return;
    int idx=blockIdx.y*gridDim.x+blockIdx.x;
    int first=ends[idx],last=(idx+1==gridDim.x*gridDim.y)?count:ends[idx+1];
    float blocked=1.f,back=1.f;
    // Recover even the hidden support at the measured depth. No early stop at opaque foreground.
    for(int k=first;k<last;++k){
        int i=ids[k];
        if(z[i]>d+.10f) break;
        float u,v,a=density(i,g,uv,co,x+.5f,y+.5f,u,v);
        if(z[i]<d-.10f) blocked*=1.f-a;
        else back*=1.f-a;
    }
    for(int k=first;k<last;++k){
        int i=ids[k];
        float dist=z[i];
        if(dist>d+.10f) break;
        float u,v,a=density(i,g,uv,co,x+.5f,y+.5f,u,v);
        if(a==0.f) continue;
        const bool near=dist<d-.10f;
        float* row=sums+10*i;
        atomicAdd(row+(near?1:0),a);
        // Conditional behind-layer coverage prevents mistaking a void for a recoverable ray.
        float score=near?a*(1.f-back)*(1.f-blocked):a;
        if(near) atomicAdd(row+2,score);
        if(score==0.f) continue;
        const float* q=g+14*i+3;
        float t=q[0],p=q[1],r=q[2],s=q[3];
        float R[9]={1-2*(r*r+s*s),2*(p*r-t*s),2*(p*s+t*r),
                    2*(p*r+t*s),1-2*(p*p+s*s),2*(r*s-t*p),
                    2*(p*s-t*r),2*(r*s+t*p),1-2*(p*p+r*r)};
        float a0=cam[9]*u/dist, a1=cam[10]*v/dist;
        // Use the same perspective clamp as the projected covariance.
        float dx=uv[2*i]-cam[11],dy=uv[2*i+1]-cam[12];
        dx=fminf(w-cam[11]+.15f*w,fmaxf(-cam[11]-.15f*w,dx));
        dy=fminf(h-cam[12]+.15f*h,fmaxf(-cam[12]-.15f*h,dy));
        float a2=-(dx*u+dy*v)/dist;
        float vec[3];
        #pragma unroll
        for(int m=0;m<3;++m) vec[m]=a0*cam[m]+a1*cam[3+m]+a2*cam[6+m];
        #pragma unroll
        for(int j=0;j<3;++j){
            float h=q[4+j]*(vec[0]*R[j]+vec[1]*R[j+3]+vec[2]*R[j+6]);
            atomicAdd(row+(near?6:3)+j,score*h*h);
        }
        if(!near) atomicAdd(row+9,a*blocked);
    }
}

extern "C" int credit(int h,int w,int tile,int count,const int* begin,const int* ids,
    const float* g,const float* uv,const float* co,const float* z,const float* depth,
    const float* cam,float* out,cudaStream_t stream){
    dim3 block(tile,tile),grid((w+tile-1)/tile,(h+tile-1)/tile);
    accumulate<<<grid,block,0,stream>>>(h,w,tile,count,begin,ids,g,uv,co,z,depth,cam,out);
    return (int)cudaGetLastError();
}
