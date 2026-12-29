// Sparse per-section optical objective. No query images or trained camera parameters are accepted.
#include <cuda_runtime.h>
#include <cmath>

__global__ void extract(int H,int W,int N,int B,int tile,int last,int size,int cap,
                       const int* offsets,const int* flat,const float* means,const float* conic,
                       const float* z,const float* opacity,const int* positions,int* lengths,float* data) {
    int ray=blockIdx.x*blockDim.x+threadIdx.x;
    if(ray>=size)return;
    int p=positions[ray],camera=p/(W*H),x=p%W,y=p/W%H;
    int nw=(W+tile-1)/tile,nh=(H+tile-1)/tile;
    int index=(camera*nh+y/tile)*nw+x/tile;
    int stop=(index+1<B*nw*nh)?offsets[index+1]:last;
    int n=0;
    for(int j=offsets[index];j<stop;++j){
        int t=flat[j];
        float a=x+.5f-means[2*t],b=y+.5f-means[2*t+1];
        float e=.5f*(a*a*conic[3*t]+b*b*conic[3*t+2])+a*b*conic[3*t+1];
        if(e<0.f||e>5.55f)continue;
        float m=opacity[t%N]*expf(-e);
        if(m<1.f/255.f)continue;
        if(n<cap){
            float* row=data+3*(ray*cap+n);
            row[0]=float(t%N);row[1]=m;row[2]=z[t];
        }
        ++n;
    }
    lengths[ray]=n;
}

__global__ void rows(int count,int cap,const float* events,const int* sizes,
        const float* truth,const float* weight,const float* state,float* gradient,float* losses) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    float z[3],Z[3],A[3],pull[3],loss=0.f;
    float w=fabsf(weight[i]);
    for(int s=0;s<3;++s){
        int q=i*3+s;
        if(sizes[q]>cap)return;
        float trans=1.f,moment=0.f;
        for(int l=0;l<sizes[q];++l){
            const float* term=events+3*(q*cap+l);
            float a=fminf(.999f,state[int(term[0])]*term[1]);
            moment+=a*trans*term[2];
            trans*=1.f-a;
        }
        A[s]=1.f-trans; Z[s]=moment;
        z[s]=moment/fmaxf(.08f,A[s]);
        float e=z[s]-truth[q];
        float abs_e=fabsf(e),robust=fmaxf(0.f,abs_e-.055f);
        float hole=fmaxf(0.f,.56f-A[s]);
        float x=fminf(.3f,robust);
        float y=fminf(.4f,abs_e);
        loss+=x*(robust-.5f*x)+.022f*y*(abs_e-.5f*y)+.75f*hole*hole;
        pull[s]=copysignf(x+.022f*y,e);
    }
    if(weight[i]>0.f){
        for(int s=0;s<3;s+=2){
            float v=fmaxf(0.f,.115f+z[1]-z[s]);
            float t=fminf(v,.24f);
            loss+=.6f*t*(v-.5f*t);
            pull[1]+=.6f*t;
            pull[s]-=.6f*t;
        }
    }
    losses[i]=w*loss;
    for(int s=0;s<3;++s){
        int q=i*3+s;
        float prefix=1.f,seen=0.f;
        for(int l=0;l<sizes[q];++l){
            const float* term=events+3*(q*cap+l);
            int j=int(term[0]);
            float m=state[j]*term[1];
            float a=fminf(.999f,m);
            seen+=a*prefix*term[2];
            if(m<.999f){
                float coverage=(1.f-A[s])/(1.f-a);
                float longitudinal=prefix*term[2]-(Z[s]-seen)/(1.f-a);
                float depth=(longitudinal-(A[s]>.08f?z[s]*coverage:0.f))/fmaxf(A[s],.08f);
                float g=pull[s]*depth-1.5f*fmaxf(0.f,.56f-A[s])*coverage;
                atomicAdd(gradient+j,w*g*term[1]);
            }
            prefix*=1.f-a;
        }
    }
}

extern "C" int capture_virtual(int H,int W,int N,int B,int tile,int last,int size,int cap,
                       const int* offsets,const int* flat,const float* means,const float* conic,
                       const float* z,const float* opacity,const int* positions,int* lengths,float* data,
                       cudaStream_t stream){
    extract<<<(size+127)/128,128,0,stream>>>(H,W,N,B,tile,last,size,cap,offsets,flat,means,conic,z,opacity,
             positions,lengths,data);
    return int(cudaGetLastError());
}

extern "C" int fit_virtual(int count,int cap,const float* events,const int* sizes,
        const float* truth,const float* weight,const float* state,float* gradient,float* losses,cudaStream_t stream) {
    rows<<<(count+127)/128,128,0,stream>>>(count,cap,events,sizes,truth,weight,state,gradient,losses);
    return int(cudaGetLastError());
}
