// Standalone source-addressed 3DGS with a large learned revision and one closed output.
#include "revision_rays.cuh"
#include "revision_apply.hpp"
#include "visibility.cuh"
#include "consensus.cuh"
#ifdef SG_RANGE_PROFILE
#include "range.cuh"
#endif
#include <iostream>
#include <map>

namespace sg::revision {
template<class T>void dump(const fs::path& path,const std::vector<T>& x){
    ensure(!fs::exists(path),"trace already exists");
    std::ofstream f(path,std::ios::binary);
    f.write(reinterpret_cast<const char*>(x.data()),x.size()*sizeof(T));f.close();
    ensure(f.good(),"failed to write trace");
}
template<class T>void dump(const fs::path& path,const Buffer<T>& b){
    std::vector<T> x(b.count);
    b.get(x.data());dump(path,x);
}
template<class T>std::string tag(const std::vector<T>& x){
    return hex(checksum(x.data(),x.size()*sizeof(T)));
}

struct Options {
#ifdef SG_DETAIL
    int detail=0;
    fs::path fine;
#endif
    fs::path input,model,dir;
    int stride=4;
    bool trace=false,reference_pixel=true,deferred=false,paged=false,packed=false,warm=false;
    std::string policy="learned",profile="full";
    KMat K{};
#ifdef SG_RANGE_PROFILE
    bool bank=false;
#endif
};
Options parse(int argc,char**argv){
    ensure(argc>=7&&argc%2==1,"provide --input --model --out");
    Options p;
    std::map<std::string,int> present;
    for(int j=1;j<argc;j+=2){
        std::string a=argv[j],v=argv[j+1];
        ensure(++present[a]==1,"duplicate parameter");
        if(a=="--input")p.input=v;
#ifdef SG_DETAIL
        else if(a=="--fine")p.fine=v;
        else if(a=="--detail"){
            ensure(v.size()==1&&v[0]>='0'&&v[0]<='7',"bad detail mode");
            p.detail=v[0]-'0';
        }
#endif
        else if(a=="--model")p.model=v;
        else if(a=="--out")p.dir=v;
        else if(a=="--policy")p.policy=v;
        else if(a=="--profile")p.profile=v;
        else if(a=="--source-ready"){ensure(v=="now"||v=="pipe","bad producer option");p.deferred=v=="pipe";}
#ifdef SG_RANGE_PROFILE
        else if(a=="--bank"){ensure(v=="range","unknown field comparison");p.bank=true;}
#endif
        else if(a=="--storage"){
            ensure(v=="resident"||v=="paged"||v=="packed","bad board storage");
            p.packed=v=="packed";p.paged=p.packed||v=="paged";
        }
        else if(a=="--backend"){ensure(v=="cold"||v=="warm","bad backend");p.warm=v=="warm";}
        else if(a=="--nomination"){ensure(v=="reference"||v=="scaled","bad nomination");p.reference_pixel=v=="reference";}
        else if(a=="--trace"){ensure(v=="yes"||v=="no","bad capture request");p.trace=v=="yes";}
        else if(a=="--stride"){ensure(v=="3"||v=="4"||v=="5","unexpected stride");p.stride=v[0]-'0';}
        else if(a=="--intrinsics"){
            auto k=split(v,4);
            p.K={float(number(k[0])),float(number(k[1])),float(number(k[2])),float(number(k[3]))};
        }else throw std::runtime_error("unknown option");
    }
    ensure(!p.input.empty()&&(p.deferred||fs::is_directory(p.input))&&fs::is_regular_file(p.model)
           &&!p.dir.empty()&&!fs::exists(p.dir),
           "inputs missing or output exists");
    ensure(p.policy=="learned"||p.policy=="mute"||p.policy=="zero","unsupported policy");
    ensure(
#ifdef SG_RANGE_PROFILE
           supported_profile(p.profile)||
#endif
           p.profile=="full"||p.profile=="short"||p.profile=="none"||p.profile=="tint"||
           p.profile=="replace"||p.profile=="four"||p.profile=="five"||p.profile=="three","bad profile");
    ensure(!p.warm||p.deferred,"backend preparation requires the input barrier");
    ensure(!p.packed||!p.trace,"packed storage does not export dense debug matrices");
    ensure(p.K.fx>1&&p.K.fy>1&&p.K.fx<1.e4&&p.K.fy<1.e4&&fabsf(p.K.cx)<1.e3&&fabsf(p.K.cy)<1.e3,
           "bad intrinsics");
    return p;
}
void polish(Changed& value,const RGBD& input,const Options& options){
    if(options.profile=="none")return;
    int n=int(input.cam.size());
    int passes=options.profile=="tint"?0:(options.profile=="short"?3:6);
    int colour=passes==0?1:(passes==3?2:3);
    bool direct=options.profile=="four"||options.profile=="five"||options.profile=="three";
    if(direct)passes=options.profile=="five"?5:(options.profile=="four"?4:3);
    Visibility visibility;
    visibility.steps=passes;visibility.weight=1.f;visibility.photo=12.f;visibility.rate=1.f;
    visibility.band=2.f;visibility.mask=3;
    Consensus detail{passes==0?0:colour,2,.4f};
    std::vector<unsigned char> silent(value.g.size());
    for(size_t j=0;j<value.g.size();j++){
        silent[j]=value.g[j].alpha==0.f;
        if(passes)value.g[j].width*=options.stride==3?1.65f:1.25f;
    }
    Buffer<Cam> cams(n);cams.put(value.poses.data());
    Buffer<RGB> rgb(input.colors.size());rgb.put(input.colors.data());
    Buffer<uint16_t> depth(input.depth.size());depth.put(input.depth.data());
    Buffer<Gaussian> field(value.g.size());field.put(value.g.data());
#ifdef SG_RANGE_PROFILE
    if(supported_profile(options.profile)){
        auto cfg=range_profile(options.profile);
        range_fit(field,cams.ptr,rgb.ptr,depth.ptr,n,options.K,cfg,visibility);
        tint(field,cams.ptr,rgb.ptr,n,options.K,cfg.ordinary);
    }else
#endif
    {
        visibility_fit(field,cams.ptr,rgb.ptr,depth.ptr,n,options.K,visibility);
        if(!direct&&options.profile!="replace")tint(field,cams.ptr,rgb.ptr,n,options.K,colour);
    }
    consensus(field,cams.ptr,rgb.ptr,depth.ptr,n,options.K,detail);
    field.get(value.g.data());
    for(size_t j=0;j<value.g.size();j++)if(silent[j]){
        ensure(value.g[j].alpha<1.f/255.f,"inactive point became visible");
        value.g[j].alpha=0.f;
    }
}

// Prepare the actual device libraries on an all-zero dummy frame. This work is
// inside the measured process. It never observes a real camera or its pixels.
void prepare_backend(Engine &engine,const Model &model){
    int n=TOK;
    Buffer<float> zeros(size_t(n)*std::max(70,int(model.meta.message)));
    Buffer<float> state(size_t(n)*D),logits(n*9);
    zeros.zero();
    engine.run(model,0,zeros.ptr,state.ptr,logits.ptr,1);
    engine.run(model,1,zeros.ptr,state.ptr,logits.ptr,1);
    SolverHandle solver;
    constexpr int d=96;
    std::vector<float> values(d*d);
    for(int j=0;j<d;j++)values[j*d+j]=1.f;
    Buffer<float> L(d*d);L.put(values.data());
    Buffer<int> code(1);
    int count=0;
    solve_ok(cusolverDnSpotrf_bufferSize(solver.handle,CUBLAS_FILL_MODE_LOWER,d,L.ptr,d,&count));
    Buffer<float> scratch(count);
    solve_ok(cusolverDnSpotrf(solver.handle,CUBLAS_FILL_MODE_LOWER,d,L.ptr,d,scratch.ptr,count,code.ptr));
    int info=-1;code.get(&info);
    ensure(info==0,"backend initialization failed");
    const float one=1.f;
    blas(cublasStrsv(engine.h,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,CUBLAS_DIAG_NON_UNIT,d,L.ptr,d,zeros.ptr,1));
    blas(cublasStrsm(engine.h,CUBLAS_SIDE_LEFT,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,CUBLAS_DIAG_NON_UNIT,
                     d,24,&one,L.ptr,d,zeros.ptr,d));
    CUDA(cudaDeviceSynchronize());
}

void build(const Options& cfg){
    auto start=Clock::now();
    // Defer all sensor and pose access until the producer has exited successfully.
    // The parent measures both processes from the first launch to the last exit.
    std::unique_ptr<Model> model_store;
    std::unique_ptr<Engine> engine_store;
    double init_s=0.,barrier_s=0.,warm_s=0.;
    auto initialize=[&](int frames){
        auto clock=Clock::now();
        model_store=std::make_unique<Model>(cfg.model);
        engine_store=std::make_unique<Engine>(cfg.paged?std::min(frames,4):frames);
        if(cfg.warm){
            auto start_warm=Clock::now();
            prepare_backend(*engine_store,*model_store);
            warm_s=interval(start_warm);
        }
        init_s=interval(clock);
    };
    if(cfg.deferred){
        initialize(CHUNK);
        auto barrier=Clock::now();
        std::string token;
        ensure(bool(std::getline(std::cin,token))&&token=="RGBD_COMPLETE","no successful RGB-D producer");
        barrier_s=interval(barrier);
        ensure(fs::is_directory(cfg.input),"producer omitted the registered input");
    }
    auto reading=Clock::now();
    RGBD data=load(cfg.input);
    ensure(data.cam.size()>=2&&data.cam.size()<=256,"expected 2 to 256 source frames");
    int frames=int(data.cam.size()),tiles=frames*GROUPS;
    double input_s=interval(reading);
    ensure(fs::create_directories(cfg.dir),"cannot create new destination");
    fs::path out=cfg.dir;
    Catalogue cat;
#ifdef SG_DETAIL
    if(cfg.detail)cat.detail.load(cfg.fine.empty()?cfg.input/"fine.bin":cfg.fine,frames,cfg.detail);
#endif
    std::vector<float> x(6*frames),u(2*tiles),margin(tiles);
    double eliminate_s=0.,decision_s=0.,ray_s=0.;
    int64_t hits=0;
    Hash network{},params{};
    Metadata meta{};
    {
        if(!cfg.deferred)initialize(frames);
        Model& model=*model_store;
        Engine& engine=*engine_store;
        meta=model.meta;network=model.file;params=meta.training;
        ensure(meta.message==29||frames>=7,"too few frames for ray messages");
        cat.generate(data,cfg.stride,cfg.K,cfg.reference_pixel,cfg.paged,cfg.packed);
        if(cfg.trace){
            dump(out/"initial.bin",cat.field);
            dump(out/"owner.bin",cat.owner);
            dump(out/"pixels.bin",cat.observed);
            dump(out/"pairs.bin",cat.pairs);
            if(cat.paged)dump(out/"edits.bin",cat.backing);
            else dump(out/"edits.bin",cat.edit);
        }
        auto begin=Clock::now();
        Board board(cat,engine.h);
        CUDA(cudaDeviceSynchronize());
        eliminate_s=interval(begin);
        Buffer<float> state(size_t(tiles)*D),first(tiles*9),last(tiles*9),message(tiles*meta.message);
        Buffer<float> price(meta.message==66?tiles*9:0);
        auto infer=Clock::now();
        engine.run(model,0,cat.features.ptr,state.ptr,first.ptr,frames);
        board.middle(meta,first.ptr,message.ptr,cfg.policy=="mute");
        if(meta.message==66){
            CUDA(cudaDeviceSynchronize());
            auto rays=Clock::now();
            hits=optical_message(cat,data,board,meta,message.ptr,price.ptr,cfg.policy=="mute");
            CUDA(cudaDeviceSynchronize());
            ray_s=interval(rays);
        }
        engine.run(model,1,message.ptr,state.ptr,last.ptr,frames);
        board.finish(first.ptr,last.ptr,price.ptr);
        board.twist.get(x.data());board.action.get(u.data());board.margin.get(margin.data());
        decision_s=interval(infer);
        if(cfg.trace){
            dump(out/"features.bin",cat.features);
            dump(out/"chol.bin",board.lower);
            if(board.window<board.n)dump(out/"white.bin",board.saved);
            else dump(out/"white.bin",board.columns);
            dump(out/"right.bin",board.right);dump(out/"local.bin",board.local);
            dump(out/"counts.bin",cat.counts);dump(out/"first.bin",first);dump(out/"last.bin",last);
            dump(out/"messages.bin",message);dump(out/"posterior.bin",board.prob);
            dump(out/"drive.bin",board.drive);dump(out/"margin.bin",margin);
            dump(out/"action.bin",u);dump(out/"twist.bin",x);
            if(price.count)dump(out/"price.bin",price);
        }
        cat.features.clear();cat.counts.clear();
    }
    engine_store.reset();
    model_store.reset();
    if(cfg.policy=="zero"){
        std::fill(x.begin(),x.end(),0.f);
        for(int i=0;i<2*tiles;i++)u[i]=i%2?-.25f:0.f;
    }
    int close=0;
    for(float v:margin){ensure(std::isfinite(v)&&v>=0.f,"bad margin");if(v<.03f)close++;}
    auto moved=Clock::now();
    auto delivered=commit(data,cat.field,cat.owner,x,u);
    if(cfg.trace)dump(out/"moved.bin",delivered.g);
    double move_s=interval(moved);
#ifdef SG_RANGE_PROFILE
    // Research sweep only. Reuse the exact pre-optical field and decisions.
    if(cfg.bank){
        ensure(cfg.profile=="full"&&!cfg.deferred&&!cfg.trace,"bank is not a timed mode");
        fs::create_directories(out/"bank");
        auto measure=[&](const std::string& name){
            auto alternate=cfg;
            alternate.profile=name;
            auto trial=delivered;
            polish(trial,data,alternate);
            ensure(trial.camera==delivered.camera,"range edit changed camera");
            save(out/"bank"/(name+".sg16"),encode(trial.g));
        };
        for(const auto& name:range_profiles)measure(name);
        measure("replace");measure("five");
    }
#endif
    auto polish_begin=Clock::now();
    polish(delivered,data,cfg);
#ifdef SG_DETAIL
    if(cfg.detail)cat.detail.restore(delivered.g);
#endif
    double optical_s=interval(polish_begin);
    auto written=Clock::now();
    auto bytes=encode(delivered.g);
    save(out/"field.sg16",bytes);
    std::vector<uint8_t> cameras(delivered.camera.size()*sizeof(float));
    std::memcpy(cameras.data(),delivered.camera.data(),cameras.size());save(out/"poses.f32",cameras);
    int active=0;
    for(size_t i=cat.old;i<delivered.g.size();i++)active+=bytes[40+16*i+12]>0;
    double persist_s=interval(written);
    std::cout<<std::setprecision(14)
       <<"{\"sensor\":\""<<data.hash<<"\",\"camera\":\""<<data.pose_hash
       <<"\",\"model\":\""<<hex(network)<<"\",\"weights\":\""<<hex(params)<<"\",\"kind\":"<<meta.kind
       <<",\"seed\":"<<meta.seed<<",\"messages\":"<<meta.message<<",\"stride\":"<<cfg.stride
       <<",\"policy\":\""<<cfg.policy<<"\",\"profile\":\""<<cfg.profile<<"\",\"writes\":"<<frames
       <<",\"nomination\":\""<<(cfg.reference_pixel?"reference":"scaled")<<"\""
       <<",\"parameters\":"<<meta.parameters<<",\"old\":"<<cat.old<<",\"points\":"<<cat.field.size()
#ifdef SG_DETAIL
       <<",\"detail\":"<<cfg.detail<<",\"fine_birth\":"<<cat.detail.lifted
       <<",\"restricted\":"<<cat.detail.restricted<<",\"fine_data\":\""<<cat.detail.signature<<"\""
#endif
       <<",\"owner\":\""<<tag(cat.owner)<<"\",\"source\":\""<<tag(cat.observed)
       <<"\",\"action\":\""<<tag(u)<<"\",\"pose_sha\":\""<<tag(cameras)<<"\",\"map_id\":\""<<tag(bytes)
       <<"\",\"born\":"<<delivered.birth<<",\"active\":"<<active<<",\"changed\":"<<delivered.attenuated
       <<",\"low_margin\":"<<close<<",\"shift_mm\":"<<delivered.shift_mm<<",\"output_bytes\":"<<bytes.size()
       <<",\"pose_bytes\":"<<cameras.size()<<",\"load_s\":"<<input_s<<",\"init_s\":"<<init_s
       <<",\"base_s\":"<<cat.geometric_s<<",\"proposal_s\":"<<cat.selection_s<<",\"factor_s\":"<<cat.factors_s
       <<",\"schur_s\":"<<eliminate_s<<",\"inference_s\":"<<decision_s<<",\"move_s\":"<<move_s
       <<",\"optical_s\":"<<optical_s<<",\"save_s\":"<<persist_s<<",\"prepared_s\":"<<interval(start)
       <<",\"paged\":"<<int(cfg.paged)<<",\"deferred\":"<<int(cfg.deferred)<<",\"wait_s\":"<<barrier_s
       <<",\"packed\":"<<int(cfg.packed)<<",\"links\":"<<cat.incidence.count<<",\"warm_s\":"<<warm_s
#ifdef SG_RANGE_PROFILE
       <<",\"range_bank\":"<<int(cfg.bank)
#endif
       <<",\"ray_s\":"<<ray_s<<",\"ray_hits\":"<<hits<<",\"peak_allocated\":"<<peak<<"}\n";
}
} // namespace sg::revision

int main(int argc,char**argv){
    try{sg::revision::build(sg::revision::parse(argc,argv));return 0;}
    catch(const std::exception &e){std::cerr<<"revision failed: "<<e.what()<<"\n";return 1;}
}
