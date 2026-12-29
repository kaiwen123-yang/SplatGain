// Replay the actual depth-sorted projections at selected writing pixels only.
#include <cuda_runtime.h>
__global__ void measure(int W,int H,int tile,int B,int sites,int N,int size,
    const int *offsets,const int *ids,const float *uv,const float *co,
    const float *depth,const float *alpha,const long long *pixels,float *out) {
    int iy=blockIdx.x*blockDim.x+threadIdx.x;
    if(iy>=B*sites)return;
    int b=iy/sites, x=pixels[iy]%W, y=pixels[iy]/W;
    int nt=(W+tile-1)/tile, mt=(H+tile-1)/tile;
    int k=b*nt*mt+(y/tile)*nt+x/tile;
    int start=offsets[k], end=k+1<nt*mt*B?offsets[k+1]:size;
    float T=1.f, z=0.f,z2=0.f,m1=0.f,m2=0.f,a1=0.f,dist=0.f,med=0.f;
    int i1=0,i2=0;
    for(int j=start;j<end;++j) {
        int i=ids[j];
        float u=uv[2*i]-x-.5f,v=uv[2*i+1]-y-.5f;
        float cost=.5f*(co[3*i]*u*u+co[3*i+2]*v*v)+co[3*i+1]*u*v;
        if(cost<0.f||cost>5.55f)continue;
        float a=fminf(.999f,alpha[i%N]*__expf(-cost));
        if(a<1.f/255.f)continue;
        float next=T*(1-a);
        if(next<=1.e-4f)break;
        float w=T*a;
        z+=w*depth[i];z2+=w*depth[i]*depth[i];
        if(T>=.5f&&next<.5f)med=depth[i];
        if(w>m1) {
            m2=m1;i2=i1;
            m1=w;i1=i%N;a1=depth[i];dist=sqrtf(u*u+v*v);
        } else if(w>m2){m2=w;i2=i%N;}
        T=next;
    }
    float w=fmaxf(1.e-8f,1-T);
    float *a=out+iy*10;
    a[0]=1-T;a[1]=z/w;a[2]=sqrtf(fmaxf(0,z2/w-a[1]*a[1]));
    a[3]=i1;a[4]=m1;a[5]=a1;a[6]=dist;a[7]=i2;a[8]=m2;a[9]=med;
}

extern "C" int inspect_sites(int W,int H,int tile,int B,int sites,int N,int size,
    const int *offsets,const int *ids,const float *uv,const float *co,
    const float *depth,const float *alpha,const long long *pixels,float *out,cudaStream_t stream) {
    measure<<<(B*sites+127)/128,128,0,stream>>>(W,H,tile,B,sites,N,size,
       offsets,ids,uv,co,depth,alpha,pixels,out);
    return (int)cudaGetLastError();
}
