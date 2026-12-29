// Estimate depth on selected native RGB rays. No use of reference depth or masks.
#include <cuda_runtime.h>
constexpr int LEVELS=160;
constexpr int RANK=4;
constexpr float MIN_INV=1.f/4.f;
constexpr float MAX_INV=1.f/.20f;
constexpr float GAP=(MAX_INV-MIN_INV)/(LEVELS-1);

__device__ inline int luma(const unsigned char* c,int i){
    return (76*c[3*i]+150*c[3*i+1]+30*c[3*i+2]+128)>>8;
}
__global__ void census(int H,int W,int M,const unsigned char* rgb,int* out){
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    int x=p%W,y=(p/W)%H;
    if(p>=M||x<3||x>=W-3||y<3||y>=H-3)return;
    int lo=0,hi=0,level=luma(rgb,p);
    int mn=level,mx=level;
    #pragma unroll
    for(int t=0;t<3;t++){
        int step=t+1;
        #pragma unroll
        for(int j=0;j<8;j++){
            int u=(j==0||j==3||j==5?-1:j==2||j==4||j==7?1:0);
            int v=(j<3?-1:j==3||j==4?0:1);
            int q=luma(rgb,p+step*(u+v*W));
            lo=(lo<<1)|(q<level-5);
            hi=(hi<<1)|(q>level+5);
            mn=min(mn,q);mx=max(mx,q);
        }
    }
    out[3*p]=lo;out[3*p+1]=hi;out[3*p+2]=mx-mn;
}

__device__ inline float error(int p,int q,const int* desc,const unsigned char* image,int stride,float fx,float fy){
    int t=q+int(fx>.5f)+stride*int(fy>.5f);
    float h=__popc(desc[3*p]^desc[3*t])+__popc(desc[3*p+1]^desc[3*t+1]);
    float delta=0.f;
    #pragma unroll
    for(int i=0;i<3;i++){
        float a=image[3*q+i],b=image[3*(q+1)+i],c=image[3*(q+stride)+i],d=image[3*(q+stride+1)+i];
        float low=a+fx*(b-a),high=c+fx*(d-c);
        delta+=fabsf(image[3*p+i]-(low+fy*(high-low)));
    }
    float texture=fminf(1.f,desc[3*p+2]/45.f);
    return .42f*fminf(1.f,delta/170.f)+.52f*texture*fminf(1.f,h/20.f)
           +.06f*fminf(1.f,abs(desc[3*p+2]-desc[3*t+2])/80.f);
}

__global__ void sweep(int H,int W,int n,int neighbours,const int* ids,const int* near,const float* T,
                      const float* K,const float* rays,const int* desc,const unsigned char* rgb,float* out){
    int index=blockIdx.x;
    if(index>=n)return;
    int h=threadIdx.x;
    const int N=H*W;
    int p=ids[index],f=p/N;
    float rx=rays[3*(p%N)],ry=rays[3*(p%N)+1];
    float rho=MIN_INV+GAP*h;
    float top[RANK]={1.f,1.f,1.f,1.f};
    float total=0.f;
    int valid=0;
    for(int j=0;j<neighbours;j++){
        int k=f*neighbours+j;
        const float* M=T+k*12;
        float X=(rx*M[0]+ry*M[3]+M[6])+rho*M[9];
        float Y=(rx*M[1]+ry*M[4]+M[7])+rho*M[10];
        float Z=(rx*M[2]+ry*M[5]+M[8])+rho*M[11];
        if(Z<.18f)continue;
        float x=K[0]*X/Z+K[2],y=K[1]*Y/Z+K[3];
        if(x<3.f||y<3.f||x>=W-4.f||y>=H-4.f)continue;
        int u=int(x),v=int(y);
        float err=error(p,near[k]*N+v*W+u,desc,rgb,W,x-u,y-v);
        total+=fminf(.50f,err);
        ++valid;
        #pragma unroll
        for(int r=0;r<RANK;++r){
            float v=top[r];
            top[r]=fminf(v,err);
            err=fmaxf(v,err);
        }
    }
    __shared__ float cost[LEVELS];
    __shared__ int count[LEVELS];
    cost[h]=valid<RANK?1.5f:.175f*(top[0]+top[1]+top[2]+top[3])+.30f*total/valid;
    count[h]=valid;
    __syncthreads();
    if(h!=0)return;
    int win=0;
    for(int j=1;j<LEVELS;++j)if(cost[j]<cost[win])win=j;
    float prev=cost[max(win-1,0)],next=cost[min(win+1,LEVELS-1)];
    float best=cost[win];
    float shift=fminf(.5f,fmaxf(-.5f,.5f*(prev-next)/fmaxf(1.e-6f,prev+next-2.f*best)));
    float d1=1.f/(MIN_INV+(win+shift)*GAP);
    float competitor=1.5f;
    for(int j=0;j<LEVELS;j++)
        if(fabsf(1.f/(MIN_INV+j*GAP)-d1)>.055f&&abs(j-win)>3)competitor=fminf(competitor,cost[j]);
    out+=6*index;
    out[0]=d1;out[1]=best;out[2]=competitor;out[3]=desc[3*p+2]/255.f;
    out[4]=float(count[win]);out[5]=prev+next-2.f*best;
}

extern "C" int stereo(int M,int H,int W,int n,int neighbours,const int* ids,const int* near,
                      const float* transform,const float* K,const float* rays,const unsigned char* rgb,
                      int* descriptors,float* out,cudaStream_t stream){
    census<<<(M*H*W+255)/256,256,0,stream>>>(H,W,M*H*W,rgb,descriptors);
    sweep<<<n,LEVELS,0,stream>>>(H,W,n,neighbours,ids,near,transform,K,rays,descriptors,rgb,out);
    return (int)cudaGetLastError();
}
