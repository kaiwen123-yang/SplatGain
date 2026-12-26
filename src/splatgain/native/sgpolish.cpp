// Refit prepared mapping cameras against the same RGB-D stream, retaining the original gauge.
#include "rgbd_dense.hpp"
#include <omp.h>
#include <chrono>
#include <iostream>

namespace sgr {
std::vector<std::string> split(std::string row,int n){
    if(!row.empty()&&row.back()=='\r')row.pop_back();
    std::istringstream s(row);
    std::vector<std::string> cols;
    std::string x;
    while(std::getline(s,x,','))cols.push_back(x);
    require(int(cols.size())==n,"wrong column count");
    return cols;
}
double value(const std::string &s){
    size_t i=0;
    double x=std::stod(s,&i);
    require(i==s.size()&&std::isfinite(x),"invalid parameter");
    return x;
}
Rigid parse(const std::vector<std::string>& cols){
    Vec a(value(cols[4]),value(cols[5]),value(cols[6]));
    double w=value(cols[7]),d=cv::norm(a);
    require(std::abs(d*d+w*w-1.)<1.e-6,"invalid quaternion");
    if(w<0.){w=-w;a=-a;}
    if(d>0.)a*=2.*std::atan2(d,w)/d;
    Mat R;cv::Rodrigues(a,R);
    return {R,Vec(value(cols[1]),value(cols[2]),value(cols[3]))};
}
int run(int argc,char**argv){
    const auto start=std::chrono::steady_clock::now();
    require(argc==6,"sgpolish input_mav0 output_csv mode penalty threads");
    fs::path root=fs::canonical(argv[1]),file=argv[2];
    require(!fs::exists(file),"existing output");
    std::string mode=argv[3];
    double penalty=value(argv[4]);
    int threads=int(value(argv[5]));
    require(penalty>=0.&&penalty<=200.&&threads>0&&threads<=64,"invalid settings");
    require(mode=="plane"||mode=="mixed"||mode=="local","invalid correspondence mode");
    cv::setNumThreads(1);
    omp_set_num_threads(threads);
    std::ifstream a(root/"rgb0/data.csv"),b(root/"depth0/data.csv"),c(root/"gt_trajectory.csv");
    std::string left,right,pose;
    require(bool(std::getline(a,left))&&bool(std::getline(b,right))&&bool(std::getline(c,pose)),"missing manifest");
    require(left==right&&split(left,2)[1]=="filename"&&split(pose,8)==
            std::vector<std::string>({"timestamp","px","py","pz","qx","qy","qz","qw"}),"wrong manifest header");
    std::vector<std::string> names,times;
    std::vector<Rigid> P;
    int prev=-1;
    while(std::getline(a,left)){
        require(bool(std::getline(b,right))&&bool(std::getline(c,pose))&&left==right,"inconsistent input");
        auto row=split(left,2),p=split(pose,8);
        require(row[0]==p[0]&&row[0].find_first_not_of("0123456789")==std::string::npos,"clock mismatch");
        auto n=row[1];
        require(n.size()==10&&n.substr(6)==".png"&&n.substr(0,6).find_first_not_of("0123456789")==std::string::npos,
                "bad filename");
        int id=std::stoi(n.substr(0,6));
        require(id>prev&&id%8==0,"repeated or held-out frame");
        prev=id;
        names.push_back(n);times.push_back(p[0]);P.push_back(parse(p));
    }
    require(P.size()>1&&P.size()<=1024&&!std::getline(b,right)&&!std::getline(c,pose),"inconsistent streams");
    std::vector<Grid> X(P.size());
    std::vector<std::string> errors(P.size());
    #pragma omp parallel for schedule(dynamic,3)
    for(int i=0;i<int(P.size());++i){
        try{
            auto rgb=cv::imread((root/"rgb0/data"/names[i]).string(),cv::IMREAD_COLOR);
            auto z=cv::imread((root/"depth0/data"/names[i]).string(),cv::IMREAD_UNCHANGED);
            X[i]=grid(rgb,z);
        }catch(const std::exception& e){errors[i]=e.what();}
    }
    for(auto& e:errors)require(e.empty(),e);
    const auto ready=std::chrono::steady_clock::now();
    polish(X,P,mode!="plane",mode!="local",penalty);
    std::ofstream out(file);
    out<<"timestamp,px,py,pz,qx,qy,qz,qw\n"<<std::setprecision(17);
    for(size_t i=0;i<P.size();++i){
        const auto& p=P[i];
        Vec v;
        cv::Rodrigues(p.R,v);
        double theta=cv::norm(v);
        if(theta>0.)v*=std::sin(.5*theta)/theta;
        out<<times[i]<<','<<p.t[0]<<','<<p.t[1]<<','<<p.t[2]<<','<<v[0]<<','<<v[1]<<','<<v[2]<<','<<std::cos(.5*theta)<<'\n';
    }
    out.close();
    require(bool(out),"camera export failed");
    const auto stop=std::chrono::steady_clock::now();
    std::cout<<"{\"count\":"<<P.size()<<",\"input_s\":"<<std::chrono::duration<double>(ready-start).count()
             <<",\"update_s\":"<<std::chrono::duration<double>(stop-ready).count()<<"}\n";
    return 0;
}
} // namespace sgr
int main(int argc,char**argv){
    try{return sgr::run(argc,argv);}
    catch(const std::exception& e){std::cerr<<"sgpolish failed: "<<e.what()<<"\n";return 1;}
}
