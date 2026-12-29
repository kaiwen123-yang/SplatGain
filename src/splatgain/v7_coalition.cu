// Attribution via two complementary insertion orders on the same optical basis.
// Depth order never changes. Only the order of admitting the *changes* differs.
#include "v7_barrier.cu"

struct Volume {
    float t, z;
    __device__ inline void append(float a,float d) {z+=t*a*d; t*=1.f-a;}
    __device__ inline void prepend(float a,float d) {z=a*d+(1.f-a)*z; t*=1.f-a;}
};
struct Sides {Volume initial,updated;};
struct Scores {float quality,hit,detail,cover,near;};

__device__ inline float soft(float value){
    return fminf(1.f,fmaxf(0.f,value));
}
__device__ inline Scores score(Volume p,Volume s,float a,float z,float d){
    float A=1.f-p.t*(1.f-a)*s.t;
    float Z=(p.z+p.t*(a*z+(1.f-a)*s.z))/fmaxf(A,1.e-8f);
    float delta=Z-d,e=fabsf(delta);
    float coverage=soft((A-.38f)*4.f);
    float close=soft((.14f-e)/.08f);
    float detail=soft((.045f-e)/.035f);
    float surface=coverage*(close+.27f*detail+.18f*__expf(-e/.075f));
    float q=surface+.54f*coverage-.14f*soft((-delta-.06f)/.08f)*coverage;
    return Scores{q,float(A>=.5f&&e<=.1f),float(A>=.5f&&e<=.02f),
                  float(A>=.5f),float(A>=.5f&&delta<-.1f)};
}
__device__ inline void deposit(float* row,float x,float y){
    float gain=.5f*(fmaxf(0.f,x)+fmaxf(0.f,y));
    float harm=.5f*(fmaxf(0.f,-x)+fmaxf(0.f,-y));
    if(gain>0.f)atomicAdd(row,gain);
    if(harm>0.f)atomicAdd(row+1,harm);
}
__device__ inline void record(float* output,Sides left,Sides right,float a,float b,float z,float d){
    Scores xb=score(left.updated,right.initial,a,z,d);
    Scores xn=score(left.updated,right.initial,b,z,d);
    Scores yb=score(left.initial,right.updated,a,z,d);
    Scores yn=score(left.initial,right.updated,b,z,d);
    float x=xn.quality-xb.quality,y=yn.quality-yb.quality;
    deposit(output,x,y);
    deposit(output+2,xn.hit-xb.hit,yn.hit-yb.hit);
    deposit(output+4,xn.detail-xb.detail,yn.detail-yb.detail);
    deposit(output+6,xn.cover-xb.cover,yn.cover-yb.cover);
    deposit(output+8,xb.near-xn.near,yb.near-yn.near);
    if(x*y<0.f)atomicAdd(output+10,fminf(fabsf(x),fabsf(y)));
    if(x!=y)atomicAdd(output+11,fabsf(x-y));
    if(x!=0.f)atomicAdd(output+12,x);
    if(y!=0.f)atomicAdd(output+13,y);
    if(fabsf(z-d)<.045f)atomicAdd(output+14,fabsf(a-b));
    atomicAdd(output+15,fabsf(a-b));
}

__device__ inline void alpha_pair(const Ray& ray,int m,float &a,float &b){
    int j=ray.ids[m],i=j-ray.offset;
    float k=footprint(j,ray.x,ray.y,ray.uv,ray.co);
    a=effect(k,ray.start[i]); b=effect(k,ray.target[i]);
}
__device__ inline Sides neutral(){return Sides{{1.f,0.f},{1.f,0.f}};}
__global__ void coalition_kernel(int B,int H,int W,int N,int tile,int length,
                  const int* off,const int* ids,const float* uv,const float* co,const float* z,
                  const unsigned char* before,const unsigned char* after,const float* depth,
                  float* out,float* check,int* counter) {
    int b=blockIdx.z,x=blockIdx.x*tile+threadIdx.x,y=blockIdx.y*tile+threadIdx.y;
    if(x>=W||y>=H)return;
    int t=(b*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    int p=(b*H+y)*W+x;
    float d=depth[p];
    if(!(d>=.3f&&d<=8.f))return;
    Ray ray={off[t],t+1<B*gridDim.y*gridDim.x?off[t+1]:length,b*N,x+.5f,y+.5f,ids,uv,co,z,before,after};
    constexpr int CAP=8;
    Sides prefix=neutral(),left[CAP];
    int count=0;
    for(int j=ray.begin;j<ray.end;j++){
        float a,c;
        alpha_pair(ray,j,a,c);
        if(a!=c){
            if(count<CAP)left[count]=prefix;
            ++count;
        }
        prefix.initial.append(a,z[ids[j]]);
        prefix.updated.append(c,z[ids[j]]);
    }
    if(count==0)return;
    atomicAdd(counter,1);
    if(count>CAP)atomicAdd(counter+1,1);
    Volume blank={1.f,0.f};
    Scores raw=score(prefix.initial,blank,0.f,0.f,d);
    Scores changed=score(prefix.updated,blank,0.f,0.f,d);
    check[p]=changed.quality-raw.quality;
    Sides suffix=neutral();
    for(int j=ray.end-1;j>=ray.begin;j--){
        int k=ids[j];
        float a,c;
        alpha_pair(ray,j,a,c);
        if(a!=c){
            --count;
            Sides local=neutral();
            if(count<CAP)local=left[count];
            else {
                // Deep stacks are not truncated. Recompute only their missing prefixes.
                for(int u=ray.begin;u<j;u++){
                    float f,g;
                    alpha_pair(ray,u,f,g);
                    local.initial.append(f,z[ids[u]]);
                    local.updated.append(g,z[ids[u]]);
                }
            }
            record(out+16*(k-b*N),local,suffix,a,c,z[k],d);
        }
        suffix.initial.prepend(a,z[k]);
        suffix.updated.prepend(c,z[k]);
    }
}
extern "C" int coalition(int B,int H,int W,int N,int tile,int length,
                  const int* off,const int* ids,const float* uv,const float* co,const float* z,
                  const unsigned char* before,const unsigned char* after,const float* depth,
                  float* out,float* check,int* counter,cudaStream_t stream){
    dim3 grid((W+tile-1)/tile,(H+tile-1)/tile,B);
    coalition_kernel<<<grid,dim3(tile,tile),0,stream>>>(B,H,W,N,tile,length,off,ids,uv,co,z,
                                      before,after,depth,out,check,counter);
    return (int)cudaGetLastError();
}
