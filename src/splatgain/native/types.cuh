#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace sg {
#ifdef SG_GRID_WIDTH
static_assert(SG_GRID_WIDTH==160 || SG_GRID_WIDTH==320 || SG_GRID_WIDTH==640);
constexpr int W=SG_GRID_WIDTH;
#else
constexpr int W=160;
#endif
constexpr int H=(3*W)/4, PIXELS=W*H, MAX_VIEWS=48, BLOCK=128;
constexpr int VARIANCE_DIVISOR=(640/W)*(640/W);
struct KMat { float fx=131.25f,fy=131.25f,cx=79.625f,cy=59.625f; };
struct Cam {
    float a[9];
    float3 t;
    int prior[4];
    int near[MAX_VIEWS];
};
struct RGB { uint8_t r,g,b; };
static_assert(sizeof(RGB)==3);
struct Surface { float3 normal; float z; int smooth; };
struct Moment {
    int ids[4];
    float weights[4];
    float mass,mean;
};
struct Twist { float3 v,w; };
struct Gaussian {
    float3 p,n;
    float width,alpha;
    float3 rgb;
};
constexpr int LOWER=21, COEF=28;
using std::size_t;
inline void ensure(bool x,const char *what) {
    if(!x) throw std::runtime_error(what);
}
inline void ensure(bool x,const std::string &what) {
    if(!x) throw std::runtime_error(what);
}
inline void gpu(cudaError_t x,const char *where) {
    if(x!=cudaSuccess) throw std::runtime_error(std::string(where)+" "+cudaGetErrorString(x));
}
#define CUDA(expr) ::sg::gpu((expr),#expr)
inline size_t allocated=0,peak=0;
template<class T> struct Buffer {
    size_t count=0;
    T *ptr=nullptr;
    Buffer()=default;
    explicit Buffer(size_t n) { reset(n); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer() { clear(); }
    void clear() {
        if(ptr) { cudaFree(ptr); allocated-=sizeof(T)*count; }
        ptr=nullptr;count=0;
    }
    void reset(size_t n) {
        clear();
        if(n){
            ensure(n<=SIZE_MAX/sizeof(T),"allocation overflow");
            CUDA(cudaMalloc(reinterpret_cast<void**>(&ptr),sizeof(T)*n));
            count=n;allocated+=sizeof(T)*n;peak=std::max(peak,allocated);
        }
    }
    void zero() { CUDA(cudaMemset(ptr,0,count*sizeof(T))); }
    void put(const T* x) { CUDA(cudaMemcpy(ptr,x,count*sizeof(T),cudaMemcpyHostToDevice)); }
    void get(T* x) const { CUDA(cudaMemcpy(x,ptr,count*sizeof(T),cudaMemcpyDeviceToHost)); }
};

inline int blocks(int n,int size=BLOCK) { return (n+size-1)/size; }
#define HD __host__ __device__ __forceinline__
HD float3 v3(float a,float b,float c) { return make_float3(a,b,c); }
HD float3 zero() {return v3(0,0,0);}
HD float3 operator+(float3 a,float3 b){return v3(a.x+b.x,a.y+b.y,a.z+b.z);}
HD float3 operator-(float3 a,float3 b){return v3(a.x-b.x,a.y-b.y,a.z-b.z);}
HD float3 operator*(float3 a,float k){return v3(a.x*k,a.y*k,a.z*k);}
HD float3 operator/(float3 a,float k){return v3(a.x/k,a.y/k,a.z/k);}
HD float dot(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
HD float3 cross(float3 a,float3 b){return v3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
HD float clamp(float x,float a,float b){return fminf(b,fmaxf(a,x));}
HD float3 rotate(const Cam &p,float3 x){
    return v3(p.a[0]*x.x+p.a[1]*x.y+p.a[2]*x.z,
              p.a[3]*x.x+p.a[4]*x.y+p.a[5]*x.z,
              p.a[6]*x.x+p.a[7]*x.y+p.a[8]*x.z);
}
HD float3 inverse_rotate(const Cam &p,float3 x){
    return v3(p.a[0]*x.x+p.a[3]*x.y+p.a[6]*x.z,
              p.a[1]*x.x+p.a[4]*x.y+p.a[7]*x.z,
              p.a[2]*x.x+p.a[5]*x.y+p.a[8]*x.z);
}
HD float3 ray(KMat K,int i){return v3((float(i%W)-K.cx)/K.fx,(float(i/W)-K.cy)/K.fy,1);}
HD float3 convert(RGB v){return v3(float(v.r)/255.f,float(v.g)/255.f,float(v.b)/255.f);}
HD float square(float x){return x*x;}
__device__ inline int pixel(KMat K,float3 x) {
    if(!(x.z>.1f)) return -1;
    int u=__float2int_rn(x.x/x.z*K.fx+K.cx);
    int v=__float2int_rn(x.y/x.z*K.fy+K.cy);
    return (u>=0&&u<W&&v>=0&&v<H)?v*W+u:-1;
}
__device__ inline float depth(unsigned short z){
    return (z>=1500&&z<=40000)?float(z)/5000.f:0.f;
}
} // namespace sg
