// Keep the same camera-ready SG16 constructor resident across frames/sequences.
#define main sg_standalone_entry
#include "sgmap.cu"
#undef main
#include <mutex>
extern "C" int produce_seed(const char* path,const char* dest,
                            float fx,float fy,float cx,float cy){
    static std::mutex guard;
    std::lock_guard<std::mutex> lock(guard);
    try{
        sg::ensure(sg::allocated==0,"previous seed resources still live");
        sg::peak=0;
        sg::Options opt;
        opt.input=path;opt.output=dest;
        sg::ensure(sg::fs::is_directory(opt.input)&&!sg::fs::exists(opt.output),"invalid input or output");
        sg::ensure(fx>1.f&&fy>1.f&&fx<1.e4f&&fy<1.e4f&&std::abs(cx)<1.e3f&&std::abs(cy)<1.e3f,"bad intrinsics");
        opt.K={fx,fy,cx,cy};
        opt.stride=4;opt.steps=3;
        opt.vis.steps=6;opt.vis.weight=1.f;opt.vis.photo=12.f;
        opt.vis.rate=1.f;opt.vis.expand=1.25f;opt.vis.band=2.f;opt.vis.mask=3;
        opt.consensus_options={3,2,.4f};
        int code=sg::build(opt);
        std::cout<<std::flush;
        sg::ensure(sg::allocated==0,"nonempty allocation counter");
        return code;
    }catch(const std::exception& e){
        std::cerr<<"seed: "<<e.what()<<"\n";
        return 1;
    }
}
