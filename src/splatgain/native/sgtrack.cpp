// RGB-D-only mapping-frame registration. Input pairing and connected components are part of the run.
#include "rgbd_optimize.hpp"
#include "rgbd_reprojection.hpp"
#include "rgbd_subpixel.hpp"
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <omp.h>

namespace sgr {
struct Options {
    fs::path input,output;
    int stride=8,features=512,threads=12;
    bool sift=false;
    std::string refit="same",alignment="off";
};
inline int positive(const std::string& s){
    require(!s.empty()&&s.find_first_not_of("0123456789")==std::string::npos,"invalid integer");
    return std::stoi(s);
}
Options arguments(int argc,char**argv){
    Options o;
    for(int i=1;i<argc;i+=2){
        require(i+1<argc,"missing argument");
        std::string k=argv[i],v=argv[i+1];
        if(k=="--input")o.input=v;
        else if(k=="--out")o.output=v;
        else if(k=="--stride")o.stride=positive(v);
        else if(k=="--features")o.features=positive(v);
        else if(k=="--threads")o.threads=positive(v);
        else if(k=="--refit"){rays::read_recipe(v);o.refit=v;}
        else if(k=="--alignment"){patches::config(v);o.alignment=v;}
        else if(k=="--method"){
            require(v=="orb"||v=="sift","invalid method");
            o.sift=v=="sift";
        }else throw std::runtime_error("unknown argument");
    }
    require(fs::is_directory(o.input)&&!o.output.empty()&&!fs::exists(o.output),"input missing or output present");
    require(o.threads>=1&&o.threads<=64&&o.features>=80&&o.features<=2000,"invalid thread or feature limit");
    require(o.stride==8||o.stride==4||o.stride==2,"unsupported sensor spacing");
    return o;
}
inline std::string name(int frame){
    std::ostringstream buf;
    buf<<std::setfill('0')<<std::setw(6)<<frame<<".png";
    return buf.str();
}
inline void write_csv(const Options& o,const std::vector<Entry>& clk,const std::vector<Capture>& frames,
                      const std::vector<Rigid>& poses,const std::vector<bool>& ok){
    const fs::path out=o.output;
    std::ofstream meta(out/"registration.csv");
    meta<<"index,rgb_time,depth_time,located,features,px,py,pz,qx,qy,qz,qw\n"<<std::setprecision(17);
    std::ofstream stream(out/"mav0/rgb0/data.csv"),path(out/"mav0/gt_trajectory.csv");
    stream<<"#timestamp [ns],filename\n";
    path<<"timestamp,px,py,pz,qx,qy,qz,qw\n";
    for(size_t i=0;i<frames.size();++i){
        auto& frame=frames[i];
        int f=frame.frame;
        auto& row=clk[f];
        meta<<f<<','<<row.rgb<<','<<row.depth<<','<<int(ok[i])<<','<<frame.points.size();
        if(!ok[i]){
            meta<<",,,,,,,\n";
            continue;
        }
        auto& q=poses[i];
        require(std::abs(cv::determinant(q.R)-1.)<1.e-7&&std::isfinite(cv::norm(q.t)),"invalid solved pose");
        Vec a;
        cv::Rodrigues(q.R,a);
        double theta=cv::norm(a);
        a*=theta>1.e-12?std::sin(.5*theta)/theta:.5;
        std::ostringstream line;
        line<<std::setprecision(17)<<','<<q.t[0]<<','<<q.t[1]<<','<<q.t[2]<<','<<a[0]<<','<<a[1]<<','<<a[2]<<','<<std::cos(.5*theta)<<'\n';
        meta<<line.str();
        if(f%8)continue;
        int64_t ns=int64_t(std::nearbyint(row.rgb*1.e9));
        stream<<ns<<','<<name(f)<<'\n';
        path<<ns<<line.str();
    }
    stream.close();path.close();meta.close();
    require(stream&&meta&&path,"manifest writing failed");
    fs::copy_file(out/"mav0/rgb0/data.csv",out/"mav0/depth0/data.csv");
}
using Clock=std::chrono::steady_clock;
inline double duration(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double>(b-a).count();}

int run(const Options& o){
    auto start=Clock::now();
    cv::setNumThreads(1);
    omp_set_num_threads(o.threads);
    auto entries=associate(o.input);
    int n=int((entries.size()+o.stride-1)/o.stride);
    auto clocked=Clock::now();
    std::vector<Capture> frames(n);
    std::vector<std::string> error(n);
    #pragma omp parallel for schedule(dynamic,2)
    for(int i=0;i<n;++i){
        try{frames[i]=read(entries[i*o.stride],i*o.stride,o.features,o.sift,o.alignment!="off");}
        catch(const std::exception& e){error[i]=e.what();}
    }
    for(auto &msg:error)require(msg.empty(),msg);
    auto pairs=candidates(frames);
    auto captured=Clock::now();
    std::vector<Link> connections(pairs.size());
    std::vector<std::string> failures(pairs.size());
    #pragma omp parallel for schedule(dynamic,8)
    for(int i=0;i<int(pairs.size());++i){
        try{connections[i]=connect(frames,pairs[i].first,pairs[i].second,o.sift);}
        catch(const std::exception& e){failures[i]=e.what();}
    }
    for(auto &msg:failures)require(msg.empty(),msg);
    connections.erase(std::remove_if(connections.begin(),connections.end(),[](auto& edge){return edge.a<0;}),connections.end());
    std::vector<Rigid> poses(n);
    auto ok=place(connections,poses);
    connections.erase(std::remove_if(connections.begin(),connections.end(),[&](auto& edge){return !ok[edge.a]||!ok[edge.b];}),connections.end());
    int writes=0,located=0,far=0;
    for(int i=0;i<n;++i){
        if(ok[i]&&frames[i].frame%8==0)writes++;
        if(ok[i])located++;
    }
    for(const auto& e:connections)far+=int(e.b-e.a>8);
    auto placed=Clock::now();
    int refined=0,total=0;
    auto options=patches::config(o.alignment);
    #pragma omp parallel for schedule(dynamic,8) reduction(+:refined,total)
    for(int j=0;j<int(connections.size());j++){
        auto& edge=connections[j];
        total+=int(edge.pairs.size());
        if(o.alignment!="off")
            for(auto& c:edge.pairs)
                refined+=int(patches::refine(frames[edge.a].gray,frames[edge.b].gray,c,options));
    }
    auto aligned=Clock::now();
    int iterations=rays::solve(poses,connections,rays::read_recipe(o.refit));
    auto fitted=Clock::now();
    require(fs::create_directories(o.output),"output already exists");
#ifdef SG_COARSE
    // The portable resident path consumes the same 160x120 samples directly.
    fs::create_directories(o.output/"mav0/rgb0");
    fs::create_directories(o.output/"mav0/depth0");
    {
        std::ofstream coarse(o.output/"mav0/coarse.bin",std::ios::binary);
        const uint32_t dims[4]={0x53474337u,160,120,uint32_t(writes)};
        coarse.write(reinterpret_cast<const char*>(dims),sizeof(dims));
        cv::Mat rgb;
        for(int i=0;i<n;++i)if(ok[i]&&frames[i].frame%8==0){
            const auto& f=frames[i];
            cv::cvtColor(f.rgb,rgb,cv::COLOR_BGR2RGB);
            require(rgb.isContinuous()&&f.depth.isContinuous(),"invalid packed image");
            coarse.write(reinterpret_cast<const char*>(rgb.data),160*120*3);
            coarse.write(reinterpret_cast<const char*>(f.depth.data),160*120*2);
        }
        coarse.close();
        require(coarse.good(),"incomplete coarse RGB-D");
    }
#else
    for(auto tag:{"rgb0","depth0"})fs::create_directories(o.output/"mav0"/tag/"data");
    #pragma omp parallel for schedule(dynamic,4)
    for(int i=0;i<n;++i){
        int frame=frames[i].frame;
        if(!ok[i]||frame%8)continue;
        try{
            auto file=name(frame);
            require(cv::imwrite((o.output/"mav0/rgb0/data"/file).string(),frames[i].rgb),"RGB write failed");
            require(cv::imwrite((o.output/"mav0/depth0/data"/file).string(),frames[i].depth),"depth write failed");
        }catch(const std::exception& e){error[i]=e.what();}
    }
    for(auto &msg:error)require(msg.empty(),msg);
#endif
    write_csv(o,entries,frames,poses,ok);
#ifdef SG_WITNESS
    // Reuse frame-to-frame matches, without loading a second set of images.
    std::ofstream witness(o.output/"mav0/links.f64",std::ios::binary);
    std::vector<int> position(n,-1);
    int rank=0;
    for(int i=0;i<n;i++)if(ok[i]&&frames[i].frame%8==0)position[i]=rank++;
    require(rank==writes,"broken output schedule");
    for(const auto& e:connections){
        int i=position[e.a],j=position[e.b];
        if(i<0||j<0||j-i>3||e.pairs.size()<10)continue;
        Rigid X=e.forward;
        if(!fit(e.pairs,X,1.65))continue;
        Vec mean(0.,0.,0.);
        double count=double(e.pairs.size());
        for(const auto& p:e.pairs)mean+=p.a/count;
        Mat covariance=Mat::zeros();
        for(const auto& p:e.pairs)covariance+=(p.a-mean)*(p.a-mean).t()/count;
        Vec values;
        cv::SVD::compute(covariance,values);
        double row[19]={double(i),double(j)};
        for(int k=0;k<9;k++)row[2+k]=X.R.val[k];
        for(int k=0;k<3;k++)row[11+k]=X.t[k];
        row[14]=count;
        row[15]=count*std::min(count,110.)/(e.quality*(.35+e.error));
        row[16]=e.error;row[17]=std::sqrt(std::max(0.,values[1]));row[18]=mean[2];
        witness.write(reinterpret_cast<const char*>(row),sizeof(row));
    }
    witness.close();
    require(witness.good(),"incomplete witness data");
#endif
#ifdef SG_DETAIL
    // Publish only admitted writes. Registration-only frames and probes stay out.
    std::ofstream fine(o.output/"mav0/fine.bin",std::ios::binary);
    const uint32_t dims[2]={640,480};
    const float cal[4]={525,525,319.5f,239.5f};
    fine.write(reinterpret_cast<const char*>(dims),sizeof(dims));
    fine.write(reinterpret_cast<const char*>(cal),sizeof(cal));
    for(int i=0;i<n;++i)if(ok[i]&&frames[i].frame%8==0){
        const auto &f=frames[i];
        require(f.full_rgb.isContinuous()&&f.full_z.isContinuous(),"non-contiguous detail");
        fine.write(reinterpret_cast<const char*>(f.full_rgb.data),640*480*3);
        fine.write(reinterpret_cast<const char*>(f.full_z.data),640*480*2);
    }
    fine.close();
    require(fine.good(),"incomplete detailed RGB-D");
#endif
    auto stop=Clock::now();
    std::cout<<std::setprecision(12)
         <<"{\"refit\":\""<<o.refit<<"\",\"pairs\":"<<entries.size()<<",\"sampled\":"<<n<<",\"located\":"<<located
         <<",\"scheduled\":"<<(entries.size()+7)/8<<",\"writes\":"<<writes
         <<",\"tested\":"<<pairs.size()<<",\"connected\":"<<connections.size()<<",\"long_edges\":"<<far
         <<",\"alignment\":\""<<o.alignment<<"\",\"matches\":"<<total<<",\"adjusted\":"<<refined
         <<",\"alignment_s\":"<<duration(placed,aligned)
         <<",\"steps\":"<<iterations<<",\"read_clock_s\":"<<duration(start,clocked)
         <<",\"read_features_s\":"<<duration(clocked,captured)<<",\"links_s\":"<<duration(captured,placed)
         <<",\"optimize_s\":"<<duration(aligned,fitted)<<",\"publish_s\":"<<duration(fitted,stop)
         <<",\"prepared_s\":"<<duration(start,stop)<<"}\n";
    return 0;
}
} // namespace sgr
int main(int argc,char**argv){
    if(argc==2&&std::string(argv[1])=="--help"){
        std::cout<<"sgtrack --input registered_tum --out new_folder [--stride 8|4|2] [--method orb|sift] [--features 512] [--threads 12] [--refit same|ray4|ray1|ray8|direct|short|all|crisp] [--alignment off|symmetric|forward|absolute|partial|reverse|wide]\n";
        return 0;
    }
    try{return sgr::run(sgr::arguments(argc,argv));}
    catch(const std::exception& e){
        std::cerr<<"sgtrack failed: "<<e.what()<<"\n";
        return 1;
    }
}
