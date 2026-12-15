// S1 reference backend. Shared CPU bin construction, 8x8 CUDA thread blocks.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <climits>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__
#else
#define HD
#endif

namespace {
constexpr int side=8;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
struct Ellipse {
    double u,v,z,a,b,c,opacity,r,g,blue;
    int ref;
};

HD void add(double* dest, double value) {
#ifdef __CUDA_ARCH__
    atomicAdd(dest,value);
#else
    *dest+=value;
#endif
}

HD void pixel(int i,int w,const Ellipse* e,const int* offset,const int* ids,
              double* image,const double* upstream,double* grad) {
    const int x=i%w, y=i/w, t=(y/side)*((w+side-1)/side)+x/side;
    double val[5]={}, trans=1., depth=0.;
    for(int j=offset[t];j<offset[t+1];++j) {
        const Ellipse& p=e[ids[j]];
        const double dx=x-p.u, dy=y-p.v;
        const double q=dx*(p.a*dx+p.b*dy)+dy*(p.b*dx+p.c*dy);
        if(q>64.) continue;
        const double alpha=p.opacity*exp(-.5*q), weight=trans*alpha;
        val[0]+=weight*p.r; val[1]+=weight*p.g; val[2]+=weight*p.blue;
        val[3]+=weight*p.z;
        trans*=1.-alpha;
        if(depth==0. && trans<=.5) depth=p.z;
    }
    for(int c=0;c<3;++c) val[c]+=.05*trans;
    val[4]=1.-trans;
    for(int c=0;c<5;++c) image[6*i+c]=val[c];
    image[6*i+5]=depth;
    if(!upstream) return;
    const double* d=upstream+5*i;
    // remaining = downstream weighted sum, including the background.
    double remaining=0.;
    for(int c=0;c<5;++c) remaining+=d[c]*val[c];
    trans=1.;
    for(int j=offset[t];j<offset[t+1];++j) {
        const Ellipse& p=e[ids[j]];
        const double dx=x-p.u, dy=y-p.v;
        const double u=p.a*dx+p.b*dy, v=p.b*dx+p.c*dy;
        const double q=dx*u+dy*v;
        if(q>64.) continue;
        const double alpha=p.opacity*exp(-.5*q), weight=trans*alpha;
        const double dot=d[0]*p.r+d[1]*p.g+d[2]*p.blue+d[3]*p.z+d[4];
        remaining-=weight*dot;
        // g = dL / d(log alpha). Exact saturation has zero logit derivative
        // and zero screen derivatives at the centre of the ellipse.
        const double g=alpha<1. ? alpha*(trans*dot-remaining/(1.-alpha)) : 0.;
        double* a=grad+10*p.ref;
        add(a,g*u); add(a+1,g*v); add(a+2,weight*d[3]);
        add(a+3,.5*g*u*u); add(a+4,g*u*v); add(a+5,.5*g*v*v);
        add(a+6,g*(1.-p.opacity));
        for(int c=0;c<3;++c) add(a+7+c,weight*d[c]);
        trans*=1.-alpha;
        if(trans==0.) break;
    }
}

#ifdef __CUDACC__
__global__ void raster(int w,int h,const Ellipse* e,const int* offset,const int* ids,
                       double* image,const double* upstream,double* grad) {
    int x=blockIdx.x*side+threadIdx.x, y=blockIdx.y*side+threadIdx.y;
    if(x<w && y<h) pixel(y*w+x,w,e,offset,ids,image,upstream,grad);
}
struct Allocation {
    void* ptr=nullptr;
    ~Allocation() {if(ptr) cudaFree(ptr);}
};
#define TRY(call) do {auto err=(call); if(err!=cudaSuccess) return int(err);} while(0)
int gpu(int w,int h,int n,const std::vector<Ellipse>& points,const std::vector<int>& offsets,
        const std::vector<int>& refs,double* image,const double* upstream,double* grad,double* stats) {
    const size_t pixels=size_t(w)*h;
    const size_t size=points.size()*sizeof(Ellipse)+(offsets.size()+refs.size())*sizeof(int)
        +sizeof(double)*(6*pixels+(grad?5*pixels+10*n:0));
    stats[5]=double(size);
    auto start=Clock::now();
    Allocation buffer;
    TRY(cudaMalloc(&buffer.ptr,size));
    auto cursor=static_cast<char*>(buffer.ptr);
    auto e=reinterpret_cast<Ellipse*>(cursor);
    double *out=reinterpret_cast<double*>(e+points.size());
    double *up=grad ? out+6*pixels : nullptr, *g=grad ? up+5*pixels : nullptr;
    int *ptr=reinterpret_cast<int*>(grad ? g+10*n : out+6*pixels), *ids=ptr+offsets.size();
    stats[6]=elapsed(start);
    start=Clock::now();
    if(!points.empty()) TRY(cudaMemcpy(e,points.data(),points.size()*sizeof(Ellipse),cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(ptr,offsets.data(),offsets.size()*sizeof(int),cudaMemcpyHostToDevice));
    if(!refs.empty()) TRY(cudaMemcpy(ids,refs.data(),refs.size()*sizeof(int),cudaMemcpyHostToDevice));
    if(grad) {
        TRY(cudaMemcpy(up,upstream,5*pixels*sizeof(double),cudaMemcpyHostToDevice));
        if(n) TRY(cudaMemset(g,0,10*n*sizeof(double)));
    }
    TRY(cudaDeviceSynchronize());
    stats[7]=elapsed(start);
    start=Clock::now();
    raster<<<dim3((w+side-1)/side,(h+side-1)/side),dim3(side,side)>>>(w,h,e,ptr,ids,out,up,g);
    TRY(cudaGetLastError());
    TRY(cudaDeviceSynchronize());
    stats[8]=elapsed(start);
    start=Clock::now();
    TRY(cudaMemcpy(image,out,6*pixels*sizeof(double),cudaMemcpyDeviceToHost));
    if(grad && n) TRY(cudaMemcpy(grad,g,10*n*sizeof(double),cudaMemcpyDeviceToHost));
    stats[9]=elapsed(start);
    start=Clock::now();
    TRY(cudaFree(buffer.ptr));
    buffer.ptr=nullptr;
    stats[10]=elapsed(start);
    return 0;
}
#endif
}  // namespace

extern "C" int render_tiled(int w,int h,int n,const double* src,const int64_t* names,
                            double* image,const double* upstream,double* grad,double* stats,int cuda) {
    try {
        const int tw=(w+side-1)/side, th=(h+side-1)/side;
        auto start=Clock::now();
        std::vector<Ellipse> points;
        points.reserve(n);
        for(int i=0;i<n;++i) {
            const double* s=src+10*i;
            const double det=s[3]*s[5]-s[4]*s[4];
            if(!(det>0.) || !std::isfinite(det)) return -2;
            const double rx=8.*sqrt(s[3]), ry=8.*sqrt(s[5]);
            if(s[0]+rx<0 || s[1]+ry<0 || s[0]-rx>w-1 || s[1]-ry>h-1) continue;
            points.push_back({s[0],s[1],s[2],s[5]/det,-s[4]/det,s[3]/det,
                              s[6],s[7],s[8],s[9],i});
        }
        stats[0]=points.size();
        stats[1]=elapsed(start);
        start=Clock::now();
        std::sort(points.begin(),points.end(),[&](const Ellipse& a,const Ellipse& b){
            return a.z==b.z ? names[a.ref]<names[b.ref] : a.z<b.z;
        });
        stats[2]=elapsed(start);
        start=Clock::now();
        std::vector<std::vector<int>> bins(tw*th);
        size_t total=0;
        for(int i=0;i<int(points.size());++i) {
            const Ellipse& p=points[i];
            const double* s=src+10*p.ref;
            const double rx=8.*sqrt(s[3])+1.e-8, ry=8.*sqrt(s[5])+1.e-8;
            int x0=int(std::max(p.u-rx,0.))/side, x1=int(std::min(p.u+rx,w-1.))/side;
            int y0=int(std::max(p.v-ry,0.))/side, y1=int(std::min(p.v+ry,h-1.))/side;
            total+=size_t(x1-x0+1)*(y1-y0+1);
            if(total>INT_MAX) return -3;
            for(int y=y0;y<=y1;++y) for(int x=x0;x<=x1;++x) bins[y*tw+x].push_back(i);
        }
        std::vector<int> refs,offsets(1,0);
        refs.reserve(total);
        for(auto& bin:bins) {
            refs.insert(refs.end(),bin.begin(),bin.end());
            offsets.push_back(int(refs.size()));
        }
        stats[3]=elapsed(start);
        stats[4]=total;
        if(cuda) {
#ifdef __CUDACC__
            return gpu(w,h,n,points,offsets,refs,image,upstream,grad,stats);
#else
            return -1;
#endif
        }
        start=Clock::now();
        for(int i=0;i<w*h;++i)
            pixel(i,w,points.data(),offsets.data(),refs.data(),image,upstream,grad);
        stats[8]=elapsed(start);
        return 0;
    } catch(...) {return -4;}
}

// Cohort interventions share all centres, depths and sorting. Only the 0.5
// threshold depth is required by the evidence reader. Channel order is MENU.
namespace {
struct Shape {
    double a,b,c;
};
struct Alternatives {
    double x,y,z,peak,low,rx,ry;
    Shape form[5]; // original, tangent, normal, rotate, wide
    int ref;
    bool edit;
};
HD double kernel(const Shape& f,double x,double y) {
    const double r=x*(f.a*x+f.b*y)+y*(f.b*x+f.c*y);
    return r>64.?0.:exp(-.5*r);
}
HD void crossings(int index,int width,const Alternatives* points,const int* offset,
                  const int* ids,double* out) {
    int x=index%width, y=index/width;
    int t=(y/side)*((width+side-1)/side)+x/side;
    double T[7]={1.,1.,1.,1.,1.,1.,1.};
    double z[7]={};
    int pending=7;
    for(int j=offset[t];j<offset[t+1]&&pending>0;++j) {
        const auto& p=points[ids[j]];
        double dx=x-p.x,dy=y-p.y;
        if(fabs(dx)>p.rx||fabs(dy)>p.ry) continue;
        double base=kernel(p.form[0],dx,dy);
        double a[7];
        a[0]=p.peak*base;
        if(p.edit){
            double tangent=kernel(p.form[1],dx,dy);
            a[1]=p.peak*tangent;
            a[2]=p.peak*kernel(p.form[2],dx,dy);
            a[3]=p.peak*kernel(p.form[3],dx,dy);
            a[4]=p.low*base;
            a[5]=p.low*tangent;
            a[6]=p.peak*kernel(p.form[4],dx,dy);
        } else {
            for(int k=1;k<7;k++) a[k]=a[0];
        }
        for(int k=0;k<7;k++) if(!z[k]){
            T[k]*=1.-a[k];
            if(T[k]<=.5){z[k]=p.z; --pending;}
        }
    }
    for(int k=0;k<7;k++) out[7*index+k]=z[k];
}
#ifdef __CUDACC__
__global__ void many(int w,int h,const Alternatives* p,const int* o,const int* ids,double* result) {
    int x=blockIdx.x*side+threadIdx.x, y=blockIdx.y*side+threadIdx.y;
    if(x<w && y<h) crossings(y*w+x,w,p,o,ids,result);
}
#endif
}

extern "C" int cohort_depths(int w,int h,int n,int m,const double* data,const int64_t* names,
                           const int* key,const double* edits,double* out,int cuda) {
    try {
        if(w<=0||h<=0||n<0||m<0||m>n||int64_t(w)*h>16000000) return -1;
        const int tw=(w+side-1)/side,th=(h+side-1)/side;
        std::vector<Alternatives> points;
        points.reserve(n);
        for(int i=0;i<n;i++){
            const double* s=data+10*i;
            if(key[i]<-1||key[i]>=m) return -2;
            Alternatives p{};
            p.x=s[0];p.y=s[1];p.z=s[2];p.peak=s[6];p.ref=i;p.edit=key[i]>=0;
            const double* q=p.edit ? edits+13*key[i] : nullptr;
            if(q) p.low=q[12];
            for(int k=0;k<(p.edit?5:1);k++){
                const double* cov=k?q+3*(k-1):s+3;
                double det=cov[0]*cov[2]-cov[1]*cov[1];
                if(!(det>0.)||!std::isfinite(det))return -3;
                p.form[k]={cov[2]/det,-cov[1]/det,cov[0]/det};
                p.rx=std::max(p.rx,8.*sqrt(cov[0])+1.e-8);
                p.ry=std::max(p.ry,8.*sqrt(cov[2])+1.e-8);
            }
            if(p.x+p.rx>=0 && p.x-p.rx<=w-1 && p.y+p.ry>=0 && p.y-p.ry<=h-1)
                points.push_back(p);
        }
        std::sort(points.begin(),points.end(),[&](const Alternatives& a,const Alternatives& b){
            return a.z==b.z ? names[a.ref]<names[b.ref] : a.z<b.z;
        });
        std::vector<std::vector<int>> bins(tw*th);
        size_t count=0;
        for(int i=0;i<int(points.size());++i){
            const auto& p=points[i];
            int x0=int(std::max(p.x-p.rx,0.))/side,x1=int(std::min(p.x+p.rx,w-1.))/side;
            int y0=int(std::max(p.y-p.ry,0.))/side,y1=int(std::min(p.y+p.ry,h-1.))/side;
            count+=size_t(x1-x0+1)*(y1-y0+1);
            if(count>INT_MAX) return -4;
            for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++) bins[y*tw+x].push_back(i);
        }
        std::vector<int> refs,offsets(1,0);
        refs.reserve(count);
        for(auto& v:bins){
            refs.insert(refs.end(),v.begin(),v.end());
            offsets.push_back(int(refs.size()));
        }
        if(!cuda){
            for(int i=0;i<w*h;i++) crossings(i,w,points.data(),offsets.data(),refs.data(),out);
            return 0;
        }
#ifdef __CUDACC__
        Allocation buf;
        const size_t a=points.size()*sizeof(Alternatives),b=size_t(w)*h*7*sizeof(double);
        const size_t c=offsets.size()*sizeof(int),d=refs.size()*sizeof(int);
        TRY(cudaMalloc(&buf.ptr,a+b+c+d));
        auto P=static_cast<Alternatives*>(buf.ptr);
        auto Z=reinterpret_cast<double*>(P+points.size());
        auto O=reinterpret_cast<int*>(Z+size_t(w)*h*7);
        auto I=O+offsets.size();
        if(a) TRY(cudaMemcpy(P,points.data(),a,cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(O,offsets.data(),c,cudaMemcpyHostToDevice));
        if(d) TRY(cudaMemcpy(I,refs.data(),d,cudaMemcpyHostToDevice));
        many<<<dim3(tw,th),dim3(side,side)>>>(w,h,P,O,I,Z);
        TRY(cudaGetLastError());
        TRY(cudaMemcpy(out,Z,b,cudaMemcpyDeviceToHost));
        return 0;
#else
        return -5;
#endif
    }catch(...){return -6;}
}
