// Small deterministic reference. The CUDA path covers forward rendering.
// CPU also computes exact color / opacity partials for a fixed order and support.
#include <algorithm>
#include <cmath>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__
#else
#define HD
#endif

namespace {
constexpr int tile=8;
struct Projected {
    float u, v, z, a, b, c, r, g, blue, opacity;
    int id;
};
HD float weight(const Projected& s, int x, int y) {
    float u=x-s.u, v=y-s.v;
    float power=s.a*u*u+2*s.b*u*v+s.c*v*v;
    return (power>16.f) ? 0.f : s.opacity*expf(-.5f*power);
}
HD void draw(int i, int w, const Projected* p, const int* ptr, const int* ids,
             float* image, float threshold) {
    int x=i%w, y=i/w, t=(y/tile)*((w+tile-1)/tile)+x/tile;
    float tr=1, r=0, g=0, b=0, depth=INFINITY;
    for(int j=ptr[t];j<ptr[t+1];++j) {
        const auto& s=p[ids[j]];
        float alpha=weight(s,x,y);
        if(alpha==0) continue;
        float f=tr*alpha;
        r+=f*s.r; g+=f*s.g; b+=f*s.blue;
        tr*=1-alpha;
        if(depth==INFINITY && 1-tr>=threshold) depth=s.z;
    }
    float* out=image+5*i;
    out[0]=r; out[1]=g; out[2]=b; out[3]=1-tr; out[4]=depth;
}
#ifdef __CUDACC__
__global__ void render_gpu(int w, int h, const Projected* p, const int* ptr,
                           const int* ids, float* image, float q) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<w*h) draw(i,w,p,ptr,ids,image,q);
}
template <typename T> struct Buffer {
    T* data=nullptr;
    ~Buffer(){ if(data) cudaFree(data); }
    cudaError_t load(const T* src, size_t n) {
        if(n==0) return cudaSuccess;
        auto e=cudaMalloc((void**)&data,n*sizeof(T));
        if(e || !src) return e;
        return cudaMemcpy(data,src,n*sizeof(T),cudaMemcpyHostToDevice);
    }
};
#endif
} // namespace

extern "C" int raster(int w,int h,int n,const float* points,const double* k,
                      const double* pose,float q,float* out,const float* target,
                      double* grad,int gpu) {
    const int tw=(w+tile-1)/tile, th=(h+tile-1)/tile;
    std::vector<Projected> proj;
    proj.reserve(n);
    for(int i=0;i<n;i++) {
        const float* f=points+8*i; // world XYZ, isotropic sigma, RGB, opacity
        double xyz[3]={};
        for(int j=0;j<3;++j) for(int a=0;a<3;++a)
            xyz[j]+=pose[4*a+j]*(f[a]-pose[4*a+3]);
        const double z=xyz[2];
        if(z<0.01) continue;
        double u=(k[0]*xyz[0]+k[1]*xyz[1])/z, v=k[4]*xyz[1]/z;
        const double s=f[3]*f[3]/(z*z);
        // J Sigma J^T + pixel low-pass covariance, in squared pixels.
        double xx=s*(k[0]*k[0]+k[1]*k[1]+u*u)+.09;
        double xy=s*(k[1]*k[4]+u*v);
        double yy=s*(k[4]*k[4]+v*v)+.09;
        double det=xx*yy-xy*xy;
        u+=k[2];v+=k[5];
        if(u+4*sqrt(xx)<0 || v+4*sqrt(yy)<0 || u-4*sqrt(xx)>w-1 || v-4*sqrt(yy)>h-1) continue;
        proj.push_back({float(u),float(v),float(z),float(yy/det),float(-xy/det),
                        float(xx/det),f[4],f[5],f[6],f[7],i});
    }
    std::stable_sort(proj.begin(),proj.end(),[](const auto& a,const auto& b){return a.z<b.z;});
    std::vector<std::vector<int>> bins(tw*th);
    for(int i=0;i<int(proj.size());i++) {
        auto &a=proj[i];
        float det=a.a*a.c-a.b*a.b;
        if(!(det>0)) return -3;
        float dx=4*sqrtf(a.c/det)+.01f, dy=4*sqrtf(a.a/det)+.01f;
        int x0=int(std::max(0.f,a.u-dx))/tile, y0=int(std::max(0.f,a.v-dy))/tile;
        int x1=int(std::min(float(w-1),a.u+dx))/tile, y1=int(std::min(float(h-1),a.v+dy))/tile;
        for(int y=y0;y<=y1;++y) for(int x=x0;x<=x1;++x) bins[y*tw+x].push_back(i);
    }
    std::vector<int> ptr(1,0), ids;
    for(const auto& bin:bins) {
        ids.insert(ids.end(),bin.begin(),bin.end());
        ptr.push_back(int(ids.size()));
    }
    if(gpu) {
#ifdef __CUDACC__
        Buffer<Projected> dp; Buffer<int> dt,di; Buffer<float> dout;
        cudaError_t e;
        if((e=dp.load(proj.data(),proj.size())) || (e=dt.load(ptr.data(),ptr.size())) ||
           (e=di.load(ids.data(),ids.size())) || (e=dout.load(nullptr,5*w*h))) return int(e);
        render_gpu<<<(w*h+127)/128,128>>>(w,h,dp.data,dt.data,di.data,dout.data,q);
        if((e=cudaGetLastError())) return int(e);
        return int(cudaMemcpy(out,dout.data,5*w*h*sizeof(float),cudaMemcpyDeviceToHost));
#else
        return -1;
#endif
    }
    for(int i=0;i<w*h;++i) {
        draw(i,w,proj.data(),ptr.data(),ids.data(),out,q);
        if(!target) continue;
        int x=i%w,y=i/w,t=(y/tile)*tw+x/tile;
        const float* pixel=out+5*i;
        double tr=1., remain[3]={pixel[0],pixel[1],pixel[2]};
        for(int j=ptr[t];j<ptr[t+1];++j) {
            const auto& s=proj[ids[j]];
            double a=weight(s,x,y);
            if(a==0.) continue;
            const float color[3]={s.r,s.g,s.blue};
            double* g=grad+4*s.id;
            for(int c=0;c<3;++c) {
                remain[c]-=tr*a*color[c];
                double d=pixel[c]-target[3*i+c];
                g[c]+=d*tr*a;
                g[3]+=d*(tr*color[c]-remain[c]/(1.-a))*a/s.opacity;
            }
            tr*=1.-a;
        }
    }
    return 0;
}
