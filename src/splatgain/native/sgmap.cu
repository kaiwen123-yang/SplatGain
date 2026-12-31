// Standalone analytical map builder for the shared, camera-ready RGB-D protocol.
#include "types.cuh"
#include "io.hpp"
#include "geometry.cuh"
#include "visibility.cuh"
#include "consensus.cuh"
#include <chrono>
#include <iostream>
#include <iomanip>
#include <sstream>

namespace sg {
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double>(b-a).count();}

struct Options {
    fs::path input,output;
    int stride=4,steps=1;
    KMat K;
    Visibility vis;
    Consensus consensus_options;
};
Options parse(int argc,char** argv) {
    Options opt;
    for(int i=1;i<argc;i++){
        std::string flag=argv[i];
        if(++i>=argc)throw std::runtime_error("missing argument to "+flag);
        std::string v=argv[i];
        if(flag=="--input")opt.input=v;
        else if(flag=="--out")opt.output=v;
        else if(flag=="--stride"||flag=="--steps"){
            ensure(v.size()==1&&v[0]>='0'&&v[0]<='8',"invalid number");
            (flag=="--stride"?opt.stride:opt.steps)=v[0]-'0';
        } else if(flag=="--visibility"){
            // passes, free/occupied weight, RGB weight, rate, initial width, noise band, actions
            auto f=split(v,7);
            auto &r=opt.vis;
            double it=number(f[0]),mask=number(f[6]);
            ensure(it==std::floor(it)&&it>=0&&it<=32&&mask==std::floor(mask)&&mask>=0&&mask<=3,
                   "invalid iterations or visibility action");
            r.steps=int(it);r.mask=int(mask);
            r.weight=float(number(f[1]));r.photo=float(number(f[2]));r.rate=float(number(f[3]));
            r.expand=float(number(f[4]));r.band=float(number(f[5]));
            ensure(r.weight>=0.f&&r.weight<=100.f&&r.photo>=0.f&&r.photo<=500.f&&
                   r.rate>0.f&&r.rate<=8.f&&r.expand>=.25f&&r.expand<=3.f&&r.band>=.2f&&r.band<=5.f,
                   "invalid visibility parameters");
        } else if(flag=="--consensus"){
            auto f=split(v,3);
            double it=number(f[0]),mode=number(f[1]),weight=number(f[2]);
            ensure(std::floor(it)==it&&it>=0.&&it<=32.&&std::floor(mode)==mode&&mode>=0.&&mode<=2.
                   &&weight>=0.&&weight<=10.,"invalid consensus parameters");
            opt.consensus_options={int(it),int(mode),float(weight)};
        } else if(flag=="--intrinsics"){
            auto f=split(v,4);
            opt.K={float(number(f[0])),float(number(f[1])),float(number(f[2])),float(number(f[3]))};
        } else throw std::runtime_error("unexpected option "+flag);
    }
    ensure(!opt.input.empty()&&!opt.output.empty()&&fs::is_directory(opt.input),"input or output missing");
    ensure(!fs::exists(opt.output),"output already exists");
    ensure(opt.stride>=2&&opt.stride<=8&&opt.stride!=7&&opt.steps<=3,"invalid spacing or color iteration count");
    ensure(opt.K.fx>1.f&&opt.K.fx<1.e4f&&opt.K.fy>1.f&&opt.K.fy<1.e4f&&
           std::abs(opt.K.cx)<1.e3f&&std::abs(opt.K.cy)<1.e3f,"nonphysical intrinsics");
    return opt;
}

int build(const Options &o){
    auto start=Clock::now();
    auto input=load(o.input);
    auto loaded=Clock::now();
    int n=static_cast<int>(input.cam.size()),npx=n*PIXELS,s=o.stride;
    const auto K=o.K;
    int sites=((W+s-1)/s)*((H+s-1)/s);
    ensure(int64_t(n)*sites*AREA<INT_MAX,"too many samples");
    Buffer<uint16_t> depth_buffer(npx);
    Buffer<RGB> color(npx);
    Buffer<Cam> poses(n);
    poses.put(input.cam.data());
    color.put(input.colors.data());
    depth_buffer.put(input.depth.data());
    Buffer<Surface> surf(npx);
    Buffer<float> nearest(npx);
    geometry<<<blocks(npx),BLOCK>>>(depth_buffer.ptr,surf.ptr,nearest.ptr,npx,K);
    CUDA(cudaGetLastError());
#ifdef SG_COMPACT_SEED
    // Every input ray still participates in the normal equations. Only the selected
    // cells survive between chunks. Keep all geometry available to the cross-view reads.
    Buffer<Moment> moments(sites*n);
    Buffer<double> system(n*COEF);
    system.zero();
    Buffer<Twist> step(n);
    Buffer<float4> book(sites*n);
    book.zero();
    {
        constexpr int batch=12;
        Buffer<Moment> scratch(std::min(batch,n)*PIXELS);
        for(int first=0;first<n;first+=batch){
            int count=std::min(batch,n-first);
            equations<<<dim3(blocks(PIXELS),count),BLOCK>>>(
                surf.ptr,color.ptr,poses.ptr,scratch.ptr,system.ptr,K,first);
            CUDA(cudaGetLastError());
            solve_camera<<<blocks(count),BLOCK>>>(system.ptr+first*COEF,step.ptr+first,count);
            CUDA(cudaGetLastError());
            revise<<<blocks(count*PIXELS),BLOCK>>>(surf.ptr,poses.ptr,scratch.ptr,step.ptr,
                                                  book.ptr,K,count*PIXELS,first,s,sites,moments.ptr);
            CUDA(cudaGetLastError());
        }
    }
#else
    Buffer<Moment> moments(npx);
    Buffer<double> system(n*COEF);
    system.zero();
    equations<<<dim3(blocks(PIXELS),n),BLOCK>>>(surf.ptr,color.ptr,poses.ptr,moments.ptr,system.ptr,K);
    CUDA(cudaGetLastError());
    Buffer<Twist> step(n);
    solve_camera<<<blocks(n),BLOCK>>>(system.ptr,step.ptr,n);
    CUDA(cudaGetLastError());
    Buffer<float4> book(npx);
    book.zero();
    revise<<<blocks(npx),BLOCK>>>(surf.ptr,poses.ptr,moments.ptr,step.ptr,book.ptr,K,npx);
    CUDA(cudaGetLastError());
#endif
    Buffer<Gaussian> raw(sites*n);
    candidates<<<blocks(sites*n),BLOCK>>>(surf.ptr,poses.ptr,color.ptr,moments.ptr,step.ptr,book.ptr,
                                      nearest.ptr,raw.ptr,K,n,s,sites);
    CUDA(cudaGetLastError());
    std::vector<Gaussian> finite(raw.count);
    raw.get(finite.data());
    raw.clear();surf.clear();nearest.clear();
    if(!o.vis.steps&&!o.consensus_options.steps)depth_buffer.clear();
    book.clear();step.clear();system.clear();moments.clear();
    finite.erase(std::remove_if(finite.begin(),finite.end(),[](const auto& g){return g.width==0.f;}),finite.end());
    ensure(finite.size()>0,"no valid RGB-D support");
    auto mapped=Clock::now();
    if(o.vis.expand!=1.f)for(auto &g:finite)g.width*=o.vis.expand;
    if(o.steps||o.vis.steps||o.consensus_options.steps){
        Buffer<Gaussian> device(finite.size());
        device.put(finite.data());
        visibility_fit(device,poses.ptr,color.ptr,depth_buffer.ptr,n,K,o.vis);
        tint(device,poses.ptr,color.ptr,n,K,o.steps);
        consensus(device,poses.ptr,color.ptr,depth_buffer.ptr,n,K,o.consensus_options);
        device.get(finite.data());
    }
    auto polished=Clock::now();
    auto data=encode(finite);
    save(o.output,data);
    auto finished=Clock::now();
    std::cout<<std::setprecision(12)
             <<"{\"sensor\":\""<<input.hash<<"\",\"camera_csv\":\""<<input.pose_hash
             <<"\",\"writes\":"<<n<<",\"stride\":"<<s<<",\"steps\":"<<o.steps
             <<",\"visibility_steps\":"<<o.vis.steps<<",\"action_mask\":"<<o.vis.mask
             <<",\"consensus_steps\":"<<o.consensus_options.steps<<",\"consensus_mode\":"<<o.consensus_options.mode
             <<",\"consensus_weight\":"<<o.consensus_options.strength
             <<",\"points\":"<<finite.size()<<",\"output_bytes\":"<<data.size()
             <<",\"map_id\":\""<<hex(checksum(data.data(),data.size()))<<"\""
             <<",\"load_s\":"<<seconds(start,loaded)<<",\"geometry_s\":"<<seconds(loaded,mapped)
             <<",\"colour_s\":"<<seconds(mapped,polished)<<",\"compute_s\":"<<seconds(loaded,polished)
             <<",\"publish_s\":"<<seconds(polished,finished)<<",\"prepared_s\":"<<seconds(start,finished)
             <<",\"peak_allocated\":"<<peak<<"}\n";
    return 0;
}
} // namespace sg

int main(int argc,char**argv){
    if(argc==2&&std::string(argv[1])=="--help"){
        std::cout<<"sgmap --input mav0 --out new.sg16 [--stride 4] [--steps 1] [--intrinsics fx,fy,cx,cy]"
                   " [--visibility passes,depth_weight,rgb_weight,rate,scale,band,mask]"
                   " [--consensus passes,mode,weight]\n";
        return 0;
    }
    try{return sg::build(sg::parse(argc,argv));}
    catch(const std::exception &e){
        std::cerr<<"sgmap failed: "<<e.what()<<"\n";
        return 1;
    }
}
