// Independent cold mapping endpoint. Track first, consume the complete declared sensor stream,
// build a fresh Gaussian field, then actually register each observed patch and commit it.
#define main sg_map_legacy_entry
#include "sgmap.cu"
#undef main
#include "k_rays.cuh"

namespace sg::aperture {
inline std::vector<Gaussian> reopen(const fs::path& path){
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    ensure(f.good()&&f.tellg()>72&&f.tellg()<20000000,"bad seed size");
    std::vector<uint8_t> data(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    ensure(bool(f.read(reinterpret_cast<char*>(data.data()),data.size())),"truncated seed");
    uint64_t n=0;
    std::memcpy(&n,data.data()+8,8);
    ensure(n<1000000&&n>0&&std::memcmp(data.data(),"SGAX16V1",8)==0&&data.size()==n*16+72,"bad seed header");
    Hash h=checksum(data.data(),data.size()-32);
    ensure(std::memcmp(data.data()+data.size()-32,h.data(),32)==0,"bad seed digest");
    float a[3],b[3];
    std::memcpy(a,data.data()+16,12);std::memcpy(b,data.data()+28,12);
    std::vector<Gaussian> g(n);
    for(size_t j=0;j<n;j++){
        const uint8_t* r=data.data()+40+16*j;
        uint16_t p[3];std::memcpy(p,r,6);
        float x[3];for(int i=0;i<3;i++)x[i]=float(a[i]+double(p[i])*(double(b[i])-a[i])/65535.);
        float u=(r[6]-127.5f)/127.5f,v=(r[7]-127.5f)/127.5f;
        float3 normal=v3(.5f*(u+v),.5f*(u-v),0.f);
        normal.z=fmaxf(0.f,1.f-fabsf(normal.x)-fabsf(normal.y));
        normal=normal/sqrtf(dot(normal,normal));
        __half width;std::memcpy(&width,r+8,2);
        g[j]={v3(x[0],x[1],x[2]),normal,__half2float(width),r[12]/255.f,
              v3(r[13]/255.f,r[14]/255.f,r[15]/255.f)};
    }
    return g;
}

__global__ void tally(const float* logits,const float* old,const int* ids,const float* equations,
                      Edit* measures){
    int idx=blockIdx.x,t=threadIdx.x;
    int g=ids[idx];
    if(g<0)return;
    int slot=idx%8,ray=(idx/8)*T+t;
    float role[4];normalized<4>(logits+ray*7+3,role);
    const float *row=equations+ray*ROW;
    __shared__ float mass[T],cause[T];
    mass[t]=hypotf(row[17+slot],row[25+slot]);
    cause[t]=role[2];
    __syncthreads();
    for(int k=T/2;k;k>>=1){
        if(t<k){
            mass[t]+=mass[t+k];cause[t]+=cause[t+k];
        }
        __syncthreads();
    }
    if(!t){
        float w=fminf(mass[0],1.f)*(.25f+.75f*(cause[0]/T));
        atomicAdd(&measures[g].strength,w*clamp(old[idx],-1.f,.70f));
        atomicAdd(&measures[g].weight,w);
    }
}

__global__ void integrate(Gaussian* g,const Edit* evidence,int n,int* stats,float gain){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    Edit e=evidence[j];
    if(e.weight<=0.f)return;
    float old=g[j].alpha;
    float delta=clamp(e.strength/fmaxf(.45f,e.weight),-.62f,.55f);
    float a=clamp(old*(1.f+gain*delta),0.f,1.f);
    int code=__float2int_rn(255.f*a)-__float2int_rn(255.f*old);
    if(code)atomicAdd(stats+int(code>0),1);
    g[j].alpha=a;
}

__global__ void propose(int j,const Cam* poses,const Point* sites,const float* cues,
       const float* optical,const float* decision,const Camera* correction,const float* birth,KMat K,
       Gaussian *out,int *statistics,float gain){
    // One choice per group of eight neighbouring rays. No unbounded proliferation at depth edges.
    int g=blockIdx.x,t=threadIdx.x,i=g*8+t;
    const Point &p=sites[i];
    const float* a=optical+i*ROW;
    float layer[3],role[4];
    normalized<3>(decision+7*i,layer);normalized<4>(decision+7*i+3,role);
    bool rear=layer[1]>1.8f*layer[0]&&p.p[5]>.25f;
    float z=p.p[rear?5:2],u=clamp(birth[i],0.f,1.f);
    int hit=0;
    float3 colour=zero();
    for(int b=0;b<OBS;b++){
        const float* r=cues+(i*OBS+b)*CUES+(rear?27:0);
        if(r[1]>.5f&&fabsf(r[2])<1.75f){
            colour=colour+v3(r[9],r[10],r[11]);hit++;
        }
    }
    float prob=layer[int(rear)];
    bool valid=hit>=2&&z>=.3f&&z<=8.f&&(a[0]-z>.07f||a[1]<.60f)&&prob>.35f&&u>.015f;
    float w=valid?(.3f+.7f*role[3])*prob*u:0.f;
    __shared__ float rank[8];rank[t]=w;
    __syncthreads();
    for(int k=0;k<8;k++)if(rank[k]>w||(rank[k]==w&&k<t))return;
    int index=j*(N/8)+g;
    out[index]={};
    if(w<=.006f||gain<=0.f)return;
    float3 x=ray(K,p.id)*z;
    const float* c=correction->v;
    float3 mv=v3(clamp(c[0],-1.5f,1.5f),clamp(c[1],-1.5f,1.5f),clamp(c[2],-1.5f,1.5f))*.01f;
    float3 spin=v3(clamp(c[3],-1.5f,1.5f),clamp(c[4],-1.5f,1.5f),clamp(c[5],-1.5f,1.5f))*.005f;
    const Cam& cam=poses[j];
    x=rotate(cam,x+cross(spin,x)+mv)+cam.t;
    float3 normal=rotate(cam,v3(0,0,1));
    out[index]={x,normal,z*.74f/sqrtf(K.fx*K.fy),gain*clamp(u,.22f,.83f),colour/float(hit)};
    atomicAdd(statistics+2,1);
}

struct Input {
    Buffer<float> features{N*ATTR},cues{N*OBS*CUES},optical{N*ROW};
    Buffer<int> address{G*8};
    Buffer<Image> frames{VIEWS*PIXELS};
};
__global__ void health(const float *logits,const float *old,const float *birth,const Camera* pose,int* stats){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if((t<N*7&&!isfinite(logits[t]))||(t<G*8&&!isfinite(old[t]))||(t<N&&!isfinite(birth[t]))
         ||(t<6&&!isfinite(pose->v[t])))atomicAdd(stats+3,1);
}

std::vector<Gaussian> revise_k(Engine& engine,const Weights& net,const RGBD& raw,KMat K,
                    const std::vector<Gaussian>& seed,int *stats,float gain,int& seen){
    int n=int(seed.size()),m=int(raw.cam.size());
    Observations context(raw,K);
    Input input;
    Buffer<Gaussian> field(n),added(m*(N/8));
    Buffer<int> counts(4);
    Buffer<Edit> edit(n);
    field.put(seed.data());added.zero();edit.zero();counts.zero();
    visit_views<1>(field,context.poses.ptr,m,K,1,[&](int){},
      [&](const Projected* p,const int* ids,const int2* ranges,int start,int batch){
        draw_k<<<batch*AREA,T>>>(field.ptr,p,ids,ranges,n,input.frames.ptr);
        for(int b=0;b<batch;b++){
            int j=start+b;
            const Point* sites=context.picked.ptr+j*N;
            patch_columns<<<G,T>>>(field.ptr,p,ids,ranges+b*AREA,n,sites,input.frames.ptr+b*PIXELS,K,
                           input.optical.ptr,input.features.ptr,input.address.ptr);
            cues_k<<<blocks(N*OBS),BLOCK>>>(j,context.poses.ptr,context.adj.ptr,sites,K,
                           context.support.ptr,context.metres.ptr,context.rgb.ptr,input.cues.ptr);
            engine.run(net,input.features.ptr,input.cues.ptr,input.optical.ptr);
            tally<<<G*8,T>>>(engine.decision.ptr,engine.solver.old.ptr,input.address.ptr,input.optical.ptr,edit.ptr);
            propose<<<N/8,8>>>(j,context.poses.ptr,sites,input.cues.ptr,input.optical.ptr,engine.decision.ptr,
                       engine.solver.cam.ptr,engine.solver.birth.ptr,K,added.ptr,counts.ptr,gain);
            health<<<blocks(N*7),BLOCK>>>(engine.decision.ptr,engine.solver.old.ptr,engine.solver.birth.ptr,
                     engine.solver.cam.ptr,counts.ptr);
            ++seen;
        }
      },[&](int){});
    ensure(seen==m,"not every input reached the network");
    integrate<<<blocks(n),BLOCK>>>(field.ptr,edit.ptr,n,counts.ptr,gain);
    CUDA(cudaGetLastError());
    std::vector<Gaussian> out(n),extra(added.count);
    field.get(out.data());added.get(extra.data());counts.get(stats);
    ensure(!stats[3],"nonfinite model output");
    for(auto &g:extra)if(g.alpha>0.f)out.push_back(g);
    ensure(out.size()==seed.size()+size_t(stats[2]),"lost birth");
    return out;
}
} // namespace sg::aperture

int main(int argc,char** argv){
    using namespace sg;
    try{
        ensure(argc==8,"kmap WEIGHTS SENSOR ROOT WAIT STEPS GAIN HASH");
        fs::path source=argv[2],root=argv[3],wait_path=argv[4];
        int steps=int(number(argv[5]));
        float gain=float(number(argv[6]));
        ensure((steps==4||steps==6)&&gain>=0.f&&gain<=1.f&&fs::is_directory(root),"invalid job");
        auto start=Clock::now();
        aperture::Weights weights(argv[1]);
        ensure(hex(weights.hash)==std::string(argv[7]),"wrong network digest");
        aperture::Engine net;
        auto ready=Clock::now();
        if(wait_path!="-"){
            while(!fs::exists(wait_path))std::this_thread::sleep_for(std::chrono::milliseconds(2));
            std::ifstream status(wait_path);
            int flag=-1;
            ensure(bool(status>>flag)&&flag==0,"tracking failed");
        }
        auto registered=Clock::now();
        Options opt;
        opt.input=source;opt.output=root/"seed.sg16";
        opt.stride=4;opt.steps=3;
        opt.vis.steps=steps;opt.vis.weight=1.f;opt.vis.photo=12.f;
        opt.vis.rate=1.f;opt.vis.expand=1.25f;opt.vis.band=2.f;opt.vis.mask=3;
        opt.consensus_options={3,2,.4f};
        ensure(build(opt)==0,"seed build failed");
        auto initial=Clock::now();
        auto raw=load(source);
        auto seed=aperture::reopen(opt.output);
        int counts[4]={},seen=0;
        auto updated=aperture::revise_k(net,weights,raw,opt.K,seed,counts,gain,seen);
        auto changed=Clock::now();
        auto blob=encode(updated);
        save(root/"field.sg16",blob);
        auto done=Clock::now();
        ensure(gain==0.f||counts[0]+counts[1]+counts[2]>0,"no K intervention");
        std::cout<<std::setprecision(12)<<"{\"runtime_s\":"<<seconds(start,done)
          <<",\"load_s\":"<<seconds(start,ready)<<",\"wait_s\":"<<seconds(ready,registered)
          <<",\"initial_s\":"<<seconds(registered,initial)<<",\"update_s\":"<<seconds(initial,changed)
          <<",\"save_s\":"<<seconds(changed,done)<<",\"reduced\":"<<counts[0]<<",\"increased\":"<<counts[1]
          <<",\"born\":"<<counts[2]<<",\"views\":"<<seen<<",\"n\":"<<seed.size()
          <<",\"final\":"<<updated.size()<<",\"kind\":"<<weights.h.mode<<",\"seed\":"<<weights.h.seed
          <<",\"peak\":"<<peak<<",\"source\":\""<<hex(weights.h.source)<<"\",\"model\":\""
          <<hex(weights.hash)<<"\",\"map_id\":\""<<hex(checksum(blob.data(),blob.size()))<<"\"}\n";
        return 0;
    }catch(const std::exception& ex){
        std::cerr<<"kmap failure: "<<ex.what()<<"\n";return 1;
    }
}
