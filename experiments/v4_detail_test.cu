#include "v4_detail.cuh"
#include <iostream>
using namespace sg;
using namespace sg::revision;

// Independent synthetic ray checks for the actual device kernels.
int main(){
    constexpr int n=7,w=160,h=120;
    const int x=24,y=24,at=y*w+x,tile=(y/10)*16+x/10;
    std::vector<Cam> cameras(n);
    std::vector<unsigned char> raw(5*n*w*h);
    Buffer<Cam> poses(n);
    for(int i=0;i<n;i++){
        cameras[i].a[0]=cameras[i].a[4]=cameras[i].a[8]=1.f;
        for(int j=0;j<n;j++)cameras[i].near[j]=j;
    }
    poses.put(cameras.data());
    Buffer<unsigned char> bytes(raw.size());
    KMat k{};
    FineView f{bytes.ptr,w,h,k};
    std::vector<float2> before(n*w*h,make_float2(3.f,1.f));
    Buffer<float2> projected(before.size());projected.put(before.data());
    Buffer<int> counter(1),index(n*192);
    Buffer<Gaussian> extra(n*192);
    Buffer<Gaussian> g(1);Buffer<float> limit(1);
    Buffer<int> owner(1);owner.zero();
    for(int mode=0;mode<5;mode++){
        for(int t=0;t<n;t++)for(int i=0;i<w*h;i++){
            uint16_t d=mode==3?0:mode==4?4500:15000;
            if(i==at&&(mode!=1||t==0))d=10000;
            if(mode==2)d=10000;
            int start=(t*5+3)*w*h+2*i;
            raw[start]=d&255;raw[start+1]=d>>8;
        }
#ifdef SG_DETAIL_LEAN
        CUDA(cudaMemcpy2D(bytes.ptr,2*w*h,raw.data()+3*w*h,5*w*h,2*w*h,n,cudaMemcpyHostToDevice));
#else
        bytes.put(raw.data());
#endif
        counter.zero();extra.zero();index.zero();
        propose_detail<<<n*192,128>>>(f,k,poses.ptr,n,projected.ptr,extra.ptr,index.ptr,counter.ptr);
        int count=-1;counter.get(&count);
        ensure(count==(mode==0?n:0),"wrong support decision");
        std::vector<int> ids(n*192);index.get(ids.data());
        if(mode==0)for(int t=0;t<n;t++)ensure(ids[192*t+tile]==t*w*h+at,"wrong source address");
        Gaussian sample{v3((x-k.cx)*2/k.fx,(y-k.cy)*2/k.fy,2),v3(0,0,1),.08f,.5f,zero()};
        g.put(&sample);
        profile_detail<<<1,128>>>(f,g.ptr,poses.ptr,owner.ptr,n,1,1,limit.ptr,2);
        float v;limit.get(&v);g.get(&sample);
        ensure((v<1.f)==(mode==0),"occlusion or hole treated as free space");
        ensure(v>=.46f&&fabsf(sample.width-.08f*v)<1.e-6f,"bad contraction");
        std::cout<<mode<<","<<count<<","<<v<<"\n";
    }
}
