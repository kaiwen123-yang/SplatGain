// Optional calibrated input sizes. Preserve the original seed objective and the stride-4 default.
#define main grid_private_entry
#include "sgmap.cu"
#undef main

extern "C" int build_grid(const char* source,const char* destination,int width,int stride,
                          float fx,float fy,float cx,float cy){
    try{
        sg::ensure(width==sg::W && (stride==4*width/160 || stride==3*width/160),
                   "unexpected native grid");
        sg::ensure(sg::allocated==0 && !sg::fs::exists(destination),"invalid build context");
        sg::peak=0;
        sg::Options p;
        p.input=source;
        p.output=destination;
        p.stride=stride;
        p.steps=3;
        p.K={fx,fy,cx,cy};
        p.vis.steps=6;
        p.vis.weight=1.f;
        p.vis.photo=12.f;
        p.vis.rate=1.f;
        p.vis.expand=1.25f;
        p.vis.band=2.f;
        p.vis.mask=3;
        p.consensus_options={3,2,.4f};
        auto result=sg::build(p);
        sg::ensure(sg::allocated==0,"retained native memory");
        std::cout<<std::flush;
        return result;
    }catch(const std::exception& e){
        std::cerr<<"grid: "<<e.what()<<"\n";
        return 1;
    }
}
