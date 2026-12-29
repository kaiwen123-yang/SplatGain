// Evaluate the same candidate foreground point against each camera's local rear explanation.
// The background colour behind X in view i need not be the colour at the projection of Y.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>

__global__ void evidence(int H,int W,int count,int neighbours,const int *adj,const float *poses,
     const float *K,const float *depth,const unsigned char *colors,const __half *obs,
     const float *layers,float *output){
    int q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=count)return;
    int v=q/(H*W),p=q%(H*W);
    const float *r=layers+16*q;
    float z=r[2],back=r[5];
    // Projection validated [0.30, 8] before converting to the 10 micrometre key.
    // Multiplication by 1e-5f can round a stored 30000 just below 0.30.
    if(!(z>0.f))return;
    float *o=output+q*16;
    float x=((p%W)-K[2])/K[0],y=((p/W)-K[3])/K[1];
    float support=0.f,variance=0.f,valid=0.f,pass=0.f,stable=0.f;
    float bg=0.f,mean[3]={},square[3]={},color[3]={};
    int strong=0,deep=0,front=0,cover=0,agree=0;
    for(int j=0;j<neighbours;j++){
        int idx=v*neighbours+j;
        const float *m=poses+12*idx;
        int face=adj[idx];
        float a=x*m[0]+y*m[3]+m[6];
        float b=x*m[1]+y*m[4]+m[7];
        float c=x*m[2]+y*m[5]+m[8];
        for(int l=0;l<2;l++){
            float d=l?back:z;
            if(!(d>0.f))continue;
            float expected=d*c+m[11];
            if(expected<=.30f)continue;
            int u=__float2int_rn((d*a+m[9])*K[0]/expected+K[2]);
            int t=__float2int_rn((d*b+m[10])*K[1]/expected+K[3]);
            if(u<1||u>=W-1||t<1||t>=H-1)continue;
            int loc=(face*H+t)*W+u;
            float observed=depth[loc];
            const unsigned char *rgb=colors+loc*3;
            bool known=(observed>=.30f&&observed<=8.f);
            float err=observed-expected;
            if(l){
                if(known&&fabsf(err)<.065f){
                    for(int k=0;k<3;k++)color[k]+=float(rgb[k])/255.f;
                    bg+=1.f;
                }
                continue;
            }
            if(known&&err<-.065f)continue;
            valid+=1.f;
            if(known&&err>.1f)deep++;
            if(known&&fabsf(err)<.045f)front++;
            float deviation=0.f;
            for(int k=0;k<3;k++){
                float a=rgb[k]/255.f;
                mean[k]+=a;square[k]+=a*a;
                deviation+=fabsf(a-r[13+k]);
            }
            if(deviation<.09f)stable+=1.f;
            const __half *s=obs+loc*14;
            if(__half2float(s[8])>.5f&&fabsf(__half2float(s[0])-expected)<.065f){
                float p0=__half2float(s[10]),db=__half2float(s[5]);
                float diff=__half2float(s[7])-db;
                pass+=p0;
                if(p0>.53f&&diff>.04f)strong++;
                if(p0<.13f&&db>.09f)cover++;
                if(db<.045f&&diff>.065f)agree++;
                support+=1.f;
            }
        }
    }
    for(int k=0;k<3;k++){
        float c=mean[k]/fmaxf(valid,1.f);
        variance+=sqrtf(fmaxf(0.f,square[k]/fmaxf(valid,1.f)-c*c))/3.f;
        o[13+k]=color[k]/fmaxf(bg,1.f);
        o[10+k]=r[13+k];
    }
    o[0]=z;o[1]=back;o[2]=valid;o[3]=support;
    o[4]=pass/(support+.15f);o[5]=variance;o[6]=stable/fmaxf(valid,1.f);
    o[7]=float(strong)+.5f*agree+.65f*deep;
    o[8]=float(cover)+.12f*front;
    o[9]=bg;
}
extern "C" int halo(int H,int W,int count,int views,const int* ids,const float* m,
    const float* cal,const float* depth,const unsigned char* colors,const __half* obs,
    const float* levels,float* result,cudaStream_t stream){
    evidence<<<(count+127)/128,128,0,stream>>>(H,W,count,views,ids,m,cal,depth,colors,obs,levels,result);
    return int(cudaGetLastError());
}
