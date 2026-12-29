// Two candidate layers per destination and source. The 64-bit key is
// lexicographic in measured axial distance and source pixel index.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
typedef unsigned long long Key;
constexpr int SLOTS=14;
constexpr Key EMPTY=~Key(0);

__global__ void assign(int H,int W,int start,int slots,const int* near,
                       const float* transform,const float* rays,const float* depth,const float* guess,
                       const float* K,Key* records) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    int N=H*W;
    if(k>=N)return;
    int i=blockIdx.z,a=blockIdx.y,s=(start+i)*slots+a;
    int j=near[s];
    float z=depth[j*N+k];
    if(!(z>=.3f&&z<=8.f))return;
    const float* M=transform+s*12;
    float rx=rays[3*k],ry=rays[3*k+1];
    float X=(rx*M[0]+ry*M[3]+M[6])*z+M[9];
    float Y=(rx*M[1]+ry*M[4]+M[7])*z+M[10];
    float Z=(rx*M[2]+ry*M[5]+M[8])*z+M[11];
    if(!(Z>.2f&&Z<8.f))return;
    int x=__float2int_rn(K[0]*X/Z+K[2]);
    int y=__float2int_rn(K[1]*Y/Z+K[3]);
    if(x<0||x>=W||y<0||y>=H)return;
    int id=y*W+x;
    float surface=guess[i*N+id];
    if(surface<.3f)return;
    int layer=Z>surface+.10f?1:0;
    if(!layer&&fabsf(Z-surface)>=fminf(.06f,.013f+.005f*Z*Z))return;
    Key packed=(Key(__float2uint_rn(Z*100000.f))<<32)|Key(k);
    atomicMin(records+((i*2+layer)*slots+a)*N+id,packed);
}

__device__ inline int median(int* values,int n) {
    for(int i=1;i<n;++i) {
        int v=values[i],j=i;
        while(j&&values[j-1]>v){values[j]=values[j-1];--j;}
        values[j]=v;
    }
    return values[(n-1)>>1];
}

__global__ void statistic(int N,int start,int slots,const int* near,
                          const unsigned char* rgb,const Key* records,float* out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=N)return;
    int i=blockIdx.z,l=blockIdx.y;
    const Key* packed=records+(i*2+l)*slots*N+k;
    int vals[SLOTS],n=0;
    for(int j=0;j<slots;j++){
        Key p=packed[j*N];
        if(p!=EMPTY)vals[n++]=int(p>>32);
    }
    if(n==0)return;
    int z=median(vals,n);
    float d=z/100000.f;
    float tol=fminf(.06f,.015f+.006f*d*d);
    int ids[SLOTS],alive=0;
    for(int j=0;j<slots;j++) {
        Key p=packed[j*N];
        if(p==EMPTY||fabsf(int(p>>32)/100000.f-d)>=tol)continue;
        ids[alive++]=near[(start+i)*slots+j]*N+int(p&0xffffffffull);
    }
    if(!alive)return;
    float *result=out+((i*N+k)*2+l)*6;
    result[0]=d;
    int color[3];
    #pragma unroll
    for(int c=0;c<3;c++) {
        for(int j=0;j<alive;j++)vals[j]=int(rgb[3*ids[j]+c]);
        color[c]=median(vals,alive);
        result[1+c]=color[c]/255.f;
    }
    for(int j=0;j<alive;j++) {
        const unsigned char *q=rgb+3*ids[j];
        vals[j]=abs(int(q[0])-color[0])+abs(int(q[1])-color[1])+abs(int(q[2])-color[2]);
    }
    result[4]=median(vals,alive)/(3.f*255.f);
    result[5]=float(alive);
}

extern "C" int two_layers(int B,int H,int W,int start,int slots,
                       const int* near,const float* transform,const float* rays,const float* depth,
                       const unsigned char* rgb,const float* guess,const float* K,
                       Key* entries,float* out,cudaStream_t stream){
    if(slots<1||slots>SLOTS)return -1;
    int blocks=(H*W+127)/128;
    assign<<<dim3(blocks,slots,B),128,0,stream>>>(H,W,start,slots,near,transform,rays,depth,guess,K,entries);
    statistic<<<dim3(blocks,2,B),128,0,stream>>>(H*W,start,slots,near,rgb,entries,out);
    return (int)cudaGetLastError();
}

__device__ inline float sample(const unsigned char* rgb,int id){
    return (.25f*rgb[3*id]+.55f*rgb[3*id+1]+.20f*rgb[3*id+2])/255.f;
}
__device__ inline float channelpatch(int n,int x,int y,int H,int W,const unsigned char* data,float* values){
    const int u[13]={0,-1,1,0,0,2,2,-2,-2,-3,3,0,0};
    const int v[13]={0,0,0,1,-1,2,-2,2,-2,0,0,3,-3};
    float mean=0.f;
    #pragma unroll
    for(int k=0;k<13;k++){
        int px=min(W-1,max(0,x+u[k])),py=min(H-1,max(0,y+v[k]));
        values[k]=sample(data,(n*H+py)*W+px);
        mean+=values[k];
    }
    mean/=13.f;
    float variance=0.f;
    #pragma unroll
    for(int k=0;k<13;k++){
        values[k]-=mean;
        variance+=values[k]*values[k];
    }
    return sqrtf(variance/13.f);
}

template<class Storage>
__global__ void ncc(int n,int H,int W,int slots,const int* near,const float* T,const float* rays,
                    const float* depth,const unsigned char* rgb,const Storage* obs,const float* K,Storage* out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=H*W)return;
    int f=blockIdx.y,idx=f*H*W+k;
    const Storage* row=obs+idx*14;
    if(float(row[9])<=.5f)return;
    float a[13],b[13];
    float deviation=channelpatch(f,k%W,k/W,H,W,rgb,a);
    const float* R=T+16*f;
    float rx=rays[3*k],ry=rays[3*k+1],z=row[0];
    float px=R[3]+z*(R[0]*rx+R[1]*ry+R[2]);
    float py=R[7]+z*(R[4]*rx+R[5]*ry+R[6]);
    float pz=R[11]+z*(R[8]*rx+R[9]*ry+R[10]);
    float acc[8]={0.f,0.f,0.f,0.f,0.f,0.f,deviation,0.f};
    for(int a0=0;a0<slots;a0++){
        int i=near[f*slots+a0];
        const float* Q=T+16*i;
        float u=R[3]-Q[3],v=R[7]-Q[7],w=R[11]-Q[11];
        if(u*u+v*v+w*w<=.006f*.006f)continue;
        float X=px-Q[3],Y=py-Q[7],Z=pz-Q[11];
        float d=Q[2]*X+Q[6]*Y+Q[10]*Z;
        if(d<=.15f)continue;
        int x=__float2int_rn((Q[0]*X+Q[4]*Y+Q[8]*Z)*K[0]/d+K[2]);
        int y=__float2int_rn((Q[1]*X+Q[5]*Y+Q[9]*Z)*K[1]/d+K[3]);
        if(x<3||y<3||x>=W-3||y>=H-3)continue;
        int j=(i*H+y)*W+x;
        float e=depth[j],tol=fminf(.06f,.012f+.005f*d*d);
        if(float(obs[14*j+9])>.5f&&fabsf(d-float(obs[14*j]))<tol){
            acc[4]+=float(obs[14*j+10])>.58f;
            acc[5]+=float(obs[14*j+10])<.19f;
        }
        if(!(e>=.30f&&e<=8.f))continue;
        acc[1]+=e-d>.10f;
        if(fabsf(e-d)>=tol)continue;
        acc[0]+=1.f;
        float mag=channelpatch(i,x,y,H,W,rgb,b);
        float product=0.f;
        #pragma unroll
        for(int t=0;t<13;t++)product+=a[t]*b[t];
        float aligned=product/13.f/(.0001f+deviation*mag);
        float diff=0.f;
        for(int t=0;t<3;t++)diff+=abs(int(rgb[3*idx+t])-int(rgb[3*j+t]));
        diff/=765.f;
        acc[2]+=(diff<.075f&&aligned>.57f&&deviation>.027f&&mag>.025f);
        acc[3]+=diff<.038f;
        acc[7]+=aligned;
    }
    acc[7]/=fmaxf(1.f,acc[0]);
    for(int i=0;i<8;i++)out[8*idx+i]=acc[i];
}

extern "C" int follow_color(int n,int H,int W,int slots,const int* near,const float* T,const float* rays,
                    const float* depth,const unsigned char* rgb,const float* obs,const float* K,
                    float* out,cudaStream_t stream) {
    ncc<<<dim3((H*W+127)/128,n),128,0,stream>>>(n,H,W,slots,near,T,rays,depth,rgb,obs,K,out);
    return (int)cudaGetLastError();
}

extern "C" int follow_half(int n,int H,int W,int slots,const int* near,const float* T,const float* rays,
                    const float* depth,const unsigned char* rgb,const half* obs,const float* K,
                    half* out,cudaStream_t stream) {
    ncc<<<dim3((H*W+127)/128,n),128,0,stream>>>(n,H,W,slots,near,T,rays,depth,rgb,obs,K,out);
    return (int)cudaGetLastError();
}
