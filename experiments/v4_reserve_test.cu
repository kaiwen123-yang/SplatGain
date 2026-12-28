// Exercise the actual reserve test at the coverage threshold and with holes.
#include "revision_source.cuh"
#include <iostream>
using namespace sg;
using namespace sg::revision;

int main(){
    constexpr int count=8, x=80,y=60;
    KMat K{};
    std::vector<Cam> cameras(count);
    for(auto &cam:cameras){
        cam.a[0]=cam.a[4]=cam.a[8]=1.f;
        for(int i=0;i<count;++i)cam.near[i]=i;
    }
    Buffer<Cam> poses(count);poses.put(cameras.data());
    Buffer<Surface> observed(count*PIXELS);
    Buffer<float2> remaining(count*PIXELS);
    Buffer<int> owner(1);owner.zero();
    Buffer<float> ratio(1);
    Buffer<Gaussian> g(1);
    Gaussian value{v3((x-K.cx)*2/K.fx,(y-K.cy)*2/K.fy,2),v3(0,0,1),.02f,.6f,zero()};
    g.put(&value);
    for(int mode=0;mode<7;++mode){
        std::vector<Surface> depth(count*PIXELS);
        std::vector<float2> image(count*PIXELS,make_float2(2.f,.5f));
        for(int i=0;i<count;++i){
            int j=i*PIXELS+y*W+x;
            depth[j].z=depth[j+1].z=2.f;
            if(mode==1&&i<2)image[j].y=.49f;
            if(mode==2&&i<3)image[j].y=.49f;
            if(mode==3)image[j+1].x=2.1f;
            if(mode==4)depth[j].z=0.f;
            if(mode==5&&i>0)depth[j].z=0.f;
            if(mode==6){image[j+1].y=0;depth[j+1].z=3.f;}
        }
        observed.put(depth.data());remaining.put(image.data());
        float v=.65f;ratio.put(&v);
        check_reserve<<<1,32>>>(g.ptr,owner.ptr,poses.ptr,observed.ptr,remaining.ptr,K,count,1,ratio.ptr);
        CUDA(cudaGetLastError());ratio.get(&v);
        bool should_pass=(mode==0||mode==1||mode==6);
        ensure(v==(should_pass?.65f:1.f),"unexpected coverage decision");
        std::cout<<mode<<","<<v<<"\n";
    }
}
