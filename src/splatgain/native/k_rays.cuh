#pragma once
#include "k_observation.cuh"

namespace sg::aperture {
struct Image {
    float3 color;
    float z,opacity;
    int used;
};
struct RayLocal {
    float alpha,weight,dz,da;
};

__global__ void draw_k(const Gaussian *g,const Projected* pr,const int *ids,
                       const int2* ranges,int n,Image *image){
    int cell=blockIdx.x;
    int x=cell%COLS*TILE+threadIdx.x%TILE;
    int y=cell%AREA/COLS*TILE+threadIdx.x/TILE;
    int address=(cell/AREA)*PIXELS+y*W+x;
    int2 interval=ranges[cell];
    float3 rgb=zero();
    float z=0.f,tr=1.f;
    int count=0;
    for(int q=interval.x;q<interval.y;q++){
        int id=ids[q];
        const Gaussian &v=g[id%n];
        float a=opacity(pr[id],v.alpha,x,y);
        if(a<1.f/255.f)continue;
        float next=tr*(1.f-a);
        if(next<=1.e-4f)break;
        float w=a*tr;
        rgb=rgb+v.rgb*w;z+=pr[id].depth*w;tr=next;
        count++;
    }
    image[address]={rgb+v3(.05f,.05f,.05f)*tr,z/fmaxf(1.e-8f,1.f-tr),1.f-tr,count};
}
__device__ inline RayLocal effect(const Gaussian& v,const Projected& p,int x,int y,
                            float &tr,float &seen,const Image& result){
    float a=opacity(p,v.alpha,x,y);
    if(a<1.f/255.f||tr<=1.e-4f)return {};
    float next=tr*(1.f-a);
    if(next<=1.e-4f){tr=0.f;return {};}
    float w=a*tr;
    seen+=w*p.depth;
    float z=result.z*result.opacity;
    float inv=1.f/(1.f-a);
    float scale=fmaxf(.05f,result.opacity);
    float absorb=(a<.999f)?a:0.f;
    float da=absorb*(1.f-result.opacity)*inv;
    float dz=(absorb*(tr*p.depth-(z-seen)*inv)-da*z/scale)/scale;
    tr=next;
    return {a,w,dz,da};
}
__device__ inline void derivative(float* v,KMat K,int idx,const Image* im){
    int x=idx%W,y=idx/W;
    float u=(x-K.cx)/K.fx,w=(y-K.cy)/K.fy;
    float z=clamp(im[idx].z,.25f,8.f);
    float a[6]={-1.f/z,0.f,u/z,u*w,-1.f-u*u,w};
    float b[6]={0.f,-1.f/z,w/z,1.f+w*w,-u*w,-u};
    float c[6]={0.f,0.f,-1.f,-z*w,z*u,0.f};
    int du=x>0&&x<W-1?1:0,dv=y>0&&y<H-1?W:0;
    float gx=.5f*(im[idx+du].z-im[idx-du].z);
    float gy=.5f*(im[idx+dv].z-im[idx-dv].z);
    float ox=.5f*(im[idx+du].opacity-im[idx-du].opacity);
    float oy=.5f*(im[idx+dv].opacity-im[idx-dv].opacity);
    for(int i=0;i<6;i++){
        float factor=i<3?.01f:.005f;
        v[i]=factor*(c[i]-K.fx*a[i]*gx-K.fy*b[i]*gy);
        v[6+i]=factor*(-K.fx*a[i]*ox-K.fy*b[i]*oy);
    }
}

__global__ void patch_columns(const Gaussian *field,const Projected* pr,const int *ids,
                const int2* ranges,int n,const Point* points,const Image* image,KMat K,
                float *rows,float* observations,int *address){
    int t=threadIdx.x;
    int pos=blockIdx.x*T+t,idx=points[pos].id,x=idx%W,y=idx/W;
    int cell=(y/TILE)*COLS+x/TILE;
    int2 interval=ranges[cell];
    Image current=image[idx];
    float tr=1.f,seen=0.f;
    // Sum the actual footprint over the 64 rays before selecting the eight old columns.
    __shared__ float terms[2][128],best[8];
    __shared__ int which[8];
    if(t<8){best[t]=-1.f;which[t]=-1;}
    __syncthreads();
    for(int chunk=interval.x;chunk<interval.y;chunk+=128){
        int end=min(interval.y-chunk,128);
        for(int j=0;j<end;j++){
            int id=ids[chunk+j];
            auto r=effect(field[id%n],pr[id],x,y,tr,seen,current);
            float score=r.weight+.25f*fabsf(r.dz);
            #pragma unroll
            for(int level=16;level>0;level/=2)score+=__shfl_down_sync(0xffffffff,score,level);
            if(t%32==0)terms[t/32][j]=score;
        }
        __syncthreads();
        if(!t)for(int j=0;j<end;j++){
            float score=terms[0][j]+terms[1][j];
            if(score<=0.f||score<=best[7])continue;
            int k=7;
            while(k>0&&best[k-1]<score){
                best[k]=best[k-1];which[k]=which[k-1];--k;
            }
            best[k]=score;which[k]=chunk+j;
        }
        __syncthreads();
    }
    if(t<8)address[blockIdx.x*8+t]=which[t]>=0?ids[which[t]]%n:-1;
    float *row=rows+pos*ROW;
    row[0]=current.z;row[1]=current.opacity;row[2]=points[pos].p[2];row[3]=points[pos].p[5];row[4]=1.f;
    derivative(row+5,K,idx,image);
    for(int i=17;i<ROW;i++)row[i]=0.f;
    tr=1.f;seen=0.f;
    float arrival[2]={1.f,1.f},accum[2]={};
    for(int j=interval.x;j<interval.y&&tr>1.e-4f;j++){
        int k=ids[j];
        auto r=effect(field[k%n],pr[k],x,y,tr,seen,current);
        if(r.weight==0.f)continue;
        for(int h=0;h<2;h++)if(pr[k].depth<row[2+h]){
            arrival[h]-=r.weight;accum[h]+=r.weight*pr[k].depth;
        }
        for(int i=0;i<8;i++)if(j==which[i]){row[17+i]=r.dz;row[25+i]=r.da;}
    }
    float alive=1.f-current.opacity;
    for(int j=0;j<2;j++){
        float z=row[2+j],moment=current.opacity*current.z;
        if(z>.25f){
            row[33+j*2]=(z*arrival[j]-(moment-accum[j])
              -alive*moment/fmaxf(current.opacity,.05f))/fmaxf(current.opacity,.08f);
            row[34+j*2]=alive;
        }
    }
    float *v=observations+pos*ATTR;
    for(int i=0;i<16;i++)v[i]=points[pos].p[i];
    v[16]=current.color.x;v[17]=current.color.y;v[18]=current.color.z;
    v[19]=current.z;v[20]=current.opacity;
    for(int i=5;i<ROW;i++)v[i+16]=5.f*row[i];
    v[53]=row[4];
    v[54]=(row[2]-row[0])*10.f;
    v[55]=(row[3]-row[0])*10.f;
    v[56]=(row[3]-row[2])*10.f;
    for(int i=0;i<ATTR;i++)v[i]=asinhf(v[i]);
}
} // namespace sg::aperture
