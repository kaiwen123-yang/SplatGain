#pragma once
#include "rgbd_pairs.hpp"
namespace sgr {
inline std::vector<std::string> split(std::string row,int n){
    if(!row.empty()&&row.back()=='\r')row.pop_back();
    std::istringstream s(row);
    std::vector<std::string> cols;
    std::string x;
    while(std::getline(s,x,','))cols.push_back(x);
    require(int(cols.size())==n,"wrong column count");
    return cols;
}
inline double value(const std::string &s){
    size_t i=0;
    double x=std::stod(s,&i);
    require(i==s.size()&&std::isfinite(x),"invalid parameter");
    return x;
}
inline Rigid parse(const std::vector<std::string>& cols){
    Vec a(value(cols[4]),value(cols[5]),value(cols[6]));
    double w=value(cols[7]),d=cv::norm(a);
    require(std::abs(d*d+w*w-1.)<1.e-6,"invalid quaternion");
    if(w<0.){w=-w;a=-a;}
    if(d>0.)a*=2.*std::atan2(d,w)/d;
    Mat R;cv::Rodrigues(a,R);
    return {R,Vec(value(cols[1]),value(cols[2]),value(cols[3]))};
}

inline void save_poses(const fs::path& file,const std::vector<Rigid>& P,
                       const std::vector<std::string>& times){
    require(P.size()==times.size()&&!fs::exists(file),"invalid camera destination");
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
}
} // namespace sgr
