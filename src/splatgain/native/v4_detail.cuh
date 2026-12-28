#pragma once
#include "io.hpp"
#ifdef SG_DETAIL_LEAN
#include <future>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace sg::revision {
// Each record interleaves an RGB plane and a little-endian uint16 depth plane.
struct FineView {
    const unsigned char* ptr;
    int w,h;
    KMat K;
    HD int pixels()const{return w*h;}
    __device__ float z(int t,int i)const{
        if(i<0||i>=pixels())return 0.f;
#ifdef SG_DETAIL_LEAN
        auto p=ptr+size_t(t)*2*pixels()+2*i;
#else
        auto p=ptr+size_t(t)*5*pixels()+3*pixels()+2*i;
#endif
        int v=int(p[0])+int(p[1])*256;
        return v>=1500&&v<=40000?v*.0002f:0.f;
    }
#ifndef SG_DETAIL_LEAN
    __device__ float3 rgb(int t,int i)const{
        auto p=ptr+size_t(t)*5*pixels()+3*i;
        return v3(p[0],p[1],p[2])/255.f;
    }
#endif
    __device__ float3 lift(int x,int y,float depth)const{
        return v3((x-K.cx)/K.fx,(y-K.cy)/K.fy,1.f)*depth;
    }
    __device__ int project(float3 p)const{
        if(p.z<.25f)return -1;
        int x=__float2int_rn(p.x*K.fx/p.z+K.cx);
        int y=__float2int_rn(p.y*K.fy/p.z+K.cy);
        return x>=0&&x<w&&y>=0&&y<h?y*w+x:-1;
    }
    __device__ bool sides(int t,int i,int step,float d)const{
        int x=i%w,y=i/w;
        if(x<step||y<step||x+step>=w||y+step>=h)return false;
        for(int j=0;j<4;++j){
            int offset=step*(j==0?1:(j==1?w:(j==2?w+1:w-1)));
            if(z(t,i+offset)>d+.1f&&z(t,i-offset)>d+.1f)return true;
        }
        return false;
    }
};

// A replacement needs a pair of pass-through rays and an independent depth witness.
// Old/new scores are subsequently recomputed on the selected catalogue by the shared solver.
__global__ void propose_detail(FineView f,KMat k,const Cam* poses,int n,const float2* projection,
                               Gaussian* out,int* where,int* selected,int* fine_ids=nullptr){
    int id=blockIdx.x,t=id/192,tile=id%192,j=threadIdx.x;
    int x0=(tile%16)*f.w/16,x1=(tile%16+1)*f.w/16;
    int y0=(tile/16)*f.h/12,y1=(tile/16+1)*f.h/12;
    float best=0.f;
    int pick=-1,cell=-1;
    for(int r=j;r<(x1-x0)*(y1-y0);r+=128){
        int x=x0+r%(x1-x0),y=y0+r/(x1-x0),i=y*f.w+x;
        float z=f.z(t,i);
        if(z<=0.f)continue;
        bool thin=f.sides(t,i,3,z);
        if(!thin&&!f.sides(t,i,7,z))continue;
        float3 local=f.lift(x,y,z);
        int u=__float2int_rn(local.x/local.z*k.fx+k.cx),v=__float2int_rn(local.y/local.z*k.fy+k.cy);
        if(u<0||u>=W||v<0||v>=H||(v/10)*16+u/10!=tile)continue;
        int address=t*PIXELS+v*W+u;
        float2 b=projection[address];
        float deficit=clamp((b.x-z)/.12f,0.f,1.f)+1.f-b.y;
        if(deficit<.08f)continue;
        float3 world=rotate(poses[t],local)+poses[t].t;
        int support=0,through=0;
        for(int l=0;l<min(n,9);l++){
            int a=poses[t].near[l];
            if(a==t)continue;
            float3 p=inverse_rotate(poses[a],world-poses[a].t);
            int pos=f.project(p);
            float m=f.z(a,pos);
            if(m<=0)continue;
            float tol=fminf(.07f,.015f+.004f*m*m);
            support+=fabsf(m-p.z)<tol;
            through+=m>p.z+.10f;
        }
        if(!support||through>support)continue;
        float score=(1.f+thin)*deficit*(support+.5f)/(1+through);
        if(score>best){best=score;pick=i;cell=address;}
    }
    __shared__ float score[128];
    __shared__ int chosen[128],address[128];
    score[j]=best;chosen[j]=pick;address[j]=cell;
    __syncthreads();
    for(int r=64;r;r/=2){
        if(j<r&&score[j+r]>score[j]){
            score[j]=score[j+r];chosen[j]=chosen[j+r];address[j]=address[j+r];
        }
        __syncthreads();
    }
    if(j==0&&chosen[0]>=0){
        int i=chosen[0];
        float z=f.z(t,i);
        float3 center=rotate(poses[t],f.lift(i%f.w,i/f.w,z))+poses[t].t;
        float3 normal=rotate(poses[t],v3(0,0,1));
        float size=f.sides(t,i,3,z)?.92f:1.65f;
#ifdef SG_DETAIL_LEAN
        out[id]={center,normal,size*z/sqrtf(f.K.fx*f.K.fy),.2f,zero()};
        if(fine_ids)fine_ids[id]=i+1;
#else
        out[id]={center,normal,size*z/sqrtf(f.K.fx*f.K.fy),.2f,f.rgb(t,i)};
#endif
        where[id]=address[0];
        atomicAdd(selected,1);
    }
}

// A close, supported centre and a deeper flank jointly bound tangential support.
// A nearer measurement occludes us: it is never negative evidence for this centre.
__global__ void profile_detail(FineView f,Gaussian* field,const Cam* poses,const int* owners,
                               int n,int count,int old,float* limits,int mode){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    Gaussian g=field[i];
    int t=owners[i]/384;
    float sum=0.f,weight=0.f;
    int supporting=0,seen=0;
    for(int j=0;j<min(n,10);j++){
        int a=poses[t].near[j];
        float3 p=inverse_rotate(poses[a],g.p-poses[a].t);
        int cell=f.project(p);
        float center=f.z(a,cell);
        if(center<=0||fabsf(center-p.z)>fminf(.07f,.018f+.003f*p.z*p.z))continue;
        ++seen;
        int x=cell%f.w,y=cell/f.w;
        if(x<10||x+10>=f.w||y<10||y+10>=f.h)continue;
        float radius=g.width*sqrtf(f.K.fx*f.K.fy)/p.z;
        int jump=0;
        for(int r=2;r<=10&&r<=2.5f*radius;r+=2){
            bool free=false;
            for(int axis=0;axis<4;axis++){
                int off=r*(axis==0?1:axis==1?-1:axis==2?f.w:-f.w);
                free=free||f.z(a,cell+off)>p.z+.10f;
            }
            if(free){jump=r;break;}
        }
        if(jump){
            ++supporting;
            sum+=fminf(1.f,jump/(2.3f*radius));
            weight+=1.f;
        }
    }
    float ratio=1.f;
    if(supporting>=2&&supporting*3>=seen)
        ratio=fmaxf(.46f,1.f-(1.f-sum/weight)*supporting/seen);
    limits[i]=ratio;
    // The derivative must see the same footprint as the committed decision.
    if(mode&2)field[i].width*=ratio;
}

struct Detail {
#ifdef SG_DETAIL_LEAN
    struct Mapping {
        void* start=MAP_FAILED;
        size_t length=0;
        const unsigned char* data()const{return static_cast<const unsigned char*>(start)+24;}
        size_t size()const{return length-24;}
        void open_file(const fs::path& file,size_t size){
            int fd=::open(file.c_str(),O_RDONLY|O_CLOEXEC);
            ensure(fd>=0,"open detail failed");
            length=size;
            start=::mmap(nullptr,length,PROT_READ,MAP_PRIVATE,fd,0);
            ::close(fd);
            ensure(start!=MAP_FAILED,"map detail failed");
        }
        ~Mapping(){if(start!=MAP_FAILED)::munmap(start,length);}
    } host;
    std::vector<int> chosen;
    std::future<std::string> digest;
    void gather(std::vector<Gaussian>& proposals){
        for(size_t j=0;j<chosen.size();j++)if(chosen[j]){
            auto src=host.data()+(j/192)*5*f.pixels()+3*(chosen[j]-1);
            proposals[j].rgb=v3(src[0],src[1],src[2])/255.f;
        }
    }
#endif
    int policy=0,lifted=0,restricted=0;
    std::string signature;
    Buffer<unsigned char> samples;
    FineView f{};
    std::vector<float> limits;
    bool active()const{return policy!=0;}
    void load(const fs::path& file,int frames,int mode){
        policy=mode;
        std::ifstream s(file,std::ios::binary);
        uint32_t dims[2]={};
        float k[4]={};
        s.read(reinterpret_cast<char*>(dims),8);s.read(reinterpret_cast<char*>(k),16);
        ensure(s.good()&&dims[0]>=160&&dims[0]<=1024&&dims[1]>=120&&dims[1]<=768,"invalid detailed shape");
        for(float x:k)ensure(std::isfinite(x)&&x>0&&x<5000,"invalid detailed calibration");
        size_t bytes=size_t(frames)*dims[0]*dims[1]*5;
        ensure(fs::file_size(file)==bytes+24,"bad detail file length");
#ifdef SG_DETAIL_LEAN
        host.open_file(file,bytes+24);
        digest=std::async(std::launch::async,[this]{return hex(checksum(host.data(),host.size()));});
#else
        std::vector<unsigned char> raw(bytes);
        s.read(reinterpret_cast<char*>(raw.data()),bytes);
        ensure(s.good(),"truncated detail");
        signature=hex(checksum(raw.data(),raw.size()));
        samples.reset(bytes);samples.put(raw.data());
#endif
        f={samples.ptr,int(dims[0]),int(dims[1]),{k[0],k[1],k[2],k[3]}};
    }
    void propose(const Cam* cams,KMat k,int n,const float2* projection,Gaussian* extra,int* indices){
#ifdef SG_DETAIL_LEAN
        // Delay allocation until moments and dense geometry scratch are gone.
        size_t frame=f.pixels();
        samples.reset(size_t(n)*2*frame);
        CUDA(cudaMemcpy2D(samples.ptr,2*frame,host.data()+3*frame,5*frame,
                          2*frame,n,cudaMemcpyHostToDevice));
        f.ptr=samples.ptr;
#endif
        if(!(policy&1))return;
        Buffer<int> count(1);count.zero();
#ifdef SG_DETAIL_LEAN
        Buffer<int> lookup(192*n);lookup.zero();
        propose_detail<<<192*n,128>>>(f,k,cams,n,projection,extra,indices,count.ptr,lookup.ptr);
        chosen.resize(lookup.count);lookup.get(chosen.data());
#else
        propose_detail<<<192*n,128>>>(f,k,cams,n,projection,extra,indices,count.ptr);
#endif
        CUDA(cudaGetLastError());count.get(&lifted);
    }
    void explain(std::vector<Gaussian>& field,const std::vector<int>& owner,const Cam* cams,int n,int old){
        Buffer<Gaussian> g(field.size());g.put(field.data());
        Buffer<int> index(owner.size());index.put(owner.data());
        Buffer<float> bound(field.size());
        profile_detail<<<blocks(int(field.size())),BLOCK>>>(f,g.ptr,cams,index.ptr,n,int(field.size()),old,bound.ptr,policy);
        CUDA(cudaGetLastError());
        g.get(field.data());limits.resize(field.size());bound.get(limits.data());
        for(float x:limits)if(x<1.f)++restricted;
        samples.clear();
    }
    void restore(std::vector<Gaussian>& g){
#ifdef SG_DETAIL_LEAN
        signature=digest.get();
#endif
        // Control: same contraction, applied only after ordinary inference.
        if(policy==4)for(size_t i=0;i<g.size();i++)g[i].width*=limits[i];
    }
};
}
