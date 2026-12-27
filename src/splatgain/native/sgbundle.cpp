#include "landmarks.hpp"
#include "trajectory.hpp"
#include <chrono>
#include <iostream>
#include <omp.h>

namespace sgr::bundle {
using Clock=std::chrono::steady_clock;
inline double span(Clock::time_point p,Clock::time_point q){
    return std::chrono::duration<double>(q-p).count();
}

int run(int argc,char**argv){
    auto start=Clock::now();
    require(argc==7,"sgbundle raw_tum mav0 new_dir threads features panel|fixed|individual|shared|weak");
    const fs::path raw=fs::canonical(argv[1]),mav=fs::canonical(argv[2]),out=argv[3];
    int threads=int(value(argv[4])),cap=int(value(argv[5]));
    const std::string select=argv[6];
    require(threads>=1&&threads<=32&&cap>=32&&cap<=1500,"invalid resources");
    const std::array<std::string,4> variants={"fixed","individual","shared","weak"};
    require(select=="panel"||std::find(variants.begin(),variants.end(),select)!=variants.end(),"unknown arm");
    require(!fs::exists(out),"output exists");
    const auto full=associate(raw);
    std::ifstream im(mav/"rgb0/data.csv"),z(mav/"depth0/data.csv"),pose(mav/"gt_trajectory.csv");
    std::string a,b,c;
    require(std::getline(im,a)&&std::getline(z,b)&&std::getline(pose,c)&&a==b&&
            split(a,2)[1]=="filename"&&split(c,8)[0]=="timestamp","missing schedule");
    std::vector<int> ids;
    std::vector<std::string> times;
    std::vector<Rigid> initial;
    while(std::getline(im,a)){
        require(std::getline(z,b)&&std::getline(pose,c)&&a==b,"inconsistent schedule");
        auto row=split(a,2),p=split(c,8);
        require(row[0]==p[0]&&row[1].size()==10&&row[1].substr(6)==".png"&&
                row[1].substr(0,6).find_first_not_of("0123456789")==std::string::npos,"wrong sensor name");
        int i=std::stoi(row[1].substr(0,6));
        require(i%8==0&&i<int(full.size())&&(ids.empty()||ids.back()<i)&&
                std::llround(full[i].rgb*1.e9)==std::stoll(p[0]),"query leakage or wrong clock");
        ids.push_back(i);times.push_back(p[0]);initial.push_back(parse(p));
    }
    const int n=int(ids.size());
    require(n>=2&&n<=1024&&!std::getline(z,b)&&!std::getline(pose,c),"wrong schedule length");
    cv::setNumThreads(1);
    omp_set_num_threads(threads);
    std::vector<View> data(n);
    std::vector<std::string> error(n);
    #pragma omp parallel for schedule(dynamic,1)
    for(int i=0;i<n;i++){
        try{data[i]=corners(full[ids[i]],cap);}
        catch(const std::exception& ex){error[i]=ex.what();}
    }
    for(auto& e:error)require(e.empty(),e);
    auto loaded=Clock::now();
    std::vector<Fan> features(n);
    #pragma omp parallel for schedule(dynamic,1)
    for(int i=0;i<n;i++){
        try{features[i]=construct(data,initial,i);}
        catch(const std::exception& ex){error[i]=ex.what();}
    }
    for(auto& e:error)require(e.empty(),e);
    data.clear();
    auto prepared=Clock::now();
    long count=0,supported=0,shared=0,observations=0;
    for(const auto &fan:features)for(const auto &p:fan.points){
        count++;supported+=!p.hits.empty();shared+=p.hits.size()>=2;observations+=p.hits.size();
    }
    require(observations>n,"insufficient correspondences");
    require(fs::create_directories(out),"failed to create output");
    for(int k=0;k<4;k++){
        if(select!="panel"&&select!=variants[k])continue;
        auto now=Clock::now();
        auto graph=features;
        auto P=initial;
        optimize(graph,P,std::min(k,2),k==3?100.:2500.);
        save_poses(out/(variants[k]+".csv"),P,times);
        std::cout<<std::setprecision(12)<<"{\"arm\":\""<<variants[k]<<"\",\"views\":"<<n
          <<",\"points\":"<<count<<",\"supported\":"<<supported<<",\"multi\":"<<shared
          <<",\"incidences\":"<<observations<<",\"load_s\":"<<span(start,loaded)
          <<",\"flow_s\":"<<span(loaded,prepared)<<",\"refit_s\":"<<span(now,Clock::now())<<"}\n";
    }
    return 0;
}
} // namespace sgr::bundle

int main(int argc,char**argv){
    try{return sgr::bundle::run(argc,argv);}
    catch(const std::exception& e){std::cerr<<"sgbundle failed: "<<e.what()<<"\n";return 1;}
}
