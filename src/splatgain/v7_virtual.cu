// Virtual cameras have no measured image. Fill their rays only from real write depth.
#include <cuda_runtime.h>
#include <cmath>

constexpr int LIMIT=16;
using Key=unsigned long long;

__global__ void scatter_pixels(int H,int W,int M,const int* adjacent,const float* matrices,
 const float* K,const float* depth, Key* visits){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=H*W)return;
    int batch=blockIdx.z,slot=blockIdx.y;
    int i=batch*M+slot,f=adjacent[i];
    float z=depth[f*H*W+k];
    if(!(z>=.3f&&z<=8.f))return;
    const float* T=matrices+12*i;
    float u=((k%W)-K[2])/K[0],v=((k/W)-K[3])/K[1];
    float a=z*(u*T[0]+v*T[3]+T[6])+T[9];
    float b=z*(u*T[1]+v*T[4]+T[7])+T[10];
    float c=z*(u*T[2]+v*T[5]+T[8])+T[11];
    if(!(c>=.30f&&c<=8.f))return;
    int x=__float2int_rn(K[0]*a/c+K[2]),y=__float2int_rn(K[1]*b/c+K[3]);
    if(x<0||x>=W||y<0||y>=H)return;
    Key value=(Key(__float2uint_rn(c*100000.f))<<32)|Key(k);
    atomicMin(visits+(i*H+y)*W+x,value);
}

__global__ void consensus(int count,int M,const int* adjacent,const int* left,const float* eyes,
  const unsigned char* colors,const Key* visits,float* result){
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=count)return;
    int start=blockIdx.y*M;
    int n=0,frames[LIMIT],pixels[LIMIT];
    float d[LIMIT];
    for(int j=0;j<M;++j){
        Key key=visits[(start+j)*count+p];
        if(key==~Key(0))continue;
        float z=int(key>>32)*1.e-5f;
        int i=n++;
        while(i&&z<d[i-1]){
            frames[i]=frames[i-1];pixels[i]=pixels[i-1];d[i]=d[i-1];--i;
        }
        d[i]=z;frames[i]=adjacent[start+j];pixels[i]=int(key&0xffffffffull);
    }
    if(!n)return;
    float* y=result+(blockIdx.y*count+p)*16;
    y[0]=d[0]; y[1]=float(n);
    int near=0;
    for(int j=0;j<n;++j){
        float t=fminf(.055f,.011f+.004f*d[j]*d[j]);
        int end=j+1;
        while(end<n&&d[end]-d[j]<=t)++end;
        if(end-j<2)continue;
        float z=d[(end+j-1)/2];
        if(end-j>=3&&y[4]==0.f)y[4]=z;
        if(near){
            if(z>y[2]+.1f&&y[5]==0.f){y[5]=z;y[6]=float(end-j);}
            continue;
        }
        near=end-j;
        y[2]=z;y[3]=float(near);y[7]=float(j);
        int l=0,r=0;
        float baseline=0.f,mean[3]={};
        for(int i=j;i<end;++i){
            int f=frames[i];
            if(f<=left[blockIdx.y])++l;else ++r;
            for(int c=0;c<3;++c)mean[c]+=float(colors[3*(f*count+pixels[i])+c])/(255.f*near);
            for(int k=j;k<i;++k){
                float b=0.f;
                for(int axis=0;axis<3;++axis){
                    float delta=eyes[3*f+axis]-eyes[3*frames[k]+axis];
                    b+=delta*delta;
                }
                baseline=fmaxf(baseline,b);
            }
        }
        float score=0.f;
        for(int i=j;i<end;++i)for(int c=0;c<3;++c)
            score+=fabsf(colors[3*(frames[i]*count+pixels[i])+c]/255.f-mean[c]);
        y[8]=float(l);y[9]=float(r);y[10]=sqrtf(baseline)/z;
        y[11]=score/(3*near);
        y[12]=d[end-1]-d[j];
        for(int c=0;c<3;++c)y[13+c]=mean[c];
    }
}

extern "C" int virtual_views(int B,int H,int W,int M,const int* adjacent,const float* T,
    const float* K,const float* depth,const unsigned char* colors,const int* left,
    const float* eyes,Key* visits,float* out,cudaStream_t stream){
    if(M<2||M>LIMIT||B<=0)return -1;
    int blocks=(H*W+127)/128;
    scatter_pixels<<<dim3(blocks,M,B),128,0,stream>>>(H,W,M,adjacent,T,K,depth,visits);
    int status=int(cudaGetLastError());
    if(status)return status;
    consensus<<<dim3(blocks,B),128,0,stream>>>(H*W,M,adjacent,left,eyes,colors,visits,out);
    return int(cudaGetLastError());
}
