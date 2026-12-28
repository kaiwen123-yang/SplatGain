#pragma once

// Sensor-only reader for the supplied registered TUM RGB-D recordings.
// All cameras and transitions are constructed in memory from these two lists.
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace sgr {
namespace fs=std::filesystem;
using Vec=cv::Vec3d;
using Mat=cv::Matx33d;
inline void require(bool valid,const std::string& message){
    if(!valid)throw std::runtime_error(message);
}
struct Rigid {
    Mat R=Mat::eye();
    Vec t={0,0,0};
    Vec operator()(const Vec& x)const{return R*x+t;}
    Rigid operator*(const Rigid& x)const{return {R*x.R,R*x.t+t};}
    Rigid inverse()const{return {R.t(),-R.t()*t};}
};
struct Entry {
    double rgb,depth;
    fs::path colour,range;
};
inline std::map<double,fs::path> schedule(const fs::path& root,const std::string &subdir){
    std::ifstream f(root/(subdir+".txt"));
    require(bool(f),"missing stream list");
    std::map<double,fs::path> result;
    std::string line;
    while(std::getline(f,line)){
        std::istringstream item(line.substr(0,line.find('#')));
        item>>std::ws;
        if(item.eof())continue;
        double timestamp;
        std::string file,other;
        require(bool(item>>timestamp>>file)&&!(item>>other)&&std::isfinite(timestamp)&&timestamp>0.,"invalid row");
        fs::path p(file);
        require(p.parent_path()==subdir&&p.extension()==".png"&&
                fs::weakly_canonical(root/p).parent_path()==root/subdir,"unsafe input path");
        require(result.emplace(timestamp,root/p).second,"duplicate clock");
    }
    require(!result.empty(),"empty stream list");
    return result;
}
inline std::vector<Entry> associate(fs::path root){
    root=fs::canonical(root);
    const auto a=schedule(root,"rgb"),b=schedule(root,"depth");
    std::vector<std::tuple<double,double,double>> matches;
    for(const auto& [t,name]:a){
        (void)name;
        for(auto j=b.lower_bound(t-.02);j!=b.end()&&j->first<=t+.02;++j){
            double dt=std::abs(t-j->first);
            if(dt<.02)matches.emplace_back(dt,t,j->first);
        }
    }
    std::sort(matches.begin(),matches.end());
    std::map<double,double> fixed;
    std::set<double> used;
    for(auto [dt,t,d]:matches){
        (void)dt;
        if(!fixed.count(t)&&used.insert(d).second)fixed.emplace(t,d);
    }
    std::vector<Entry> list;
    std::set<fs::path> files;
    for(auto [t,d]:fixed){
        require(files.insert(a.at(t)).second&&files.insert(b.at(d)).second,"repeated sensor input");
        list.push_back({t,d,a.at(t),b.at(d)});
    }
    require(list.size()>=9&&list.size()<1000000,"unsupported sequence length");
    return list;
}
struct Capture {
#ifdef SG_DETAIL
    cv::Mat full_rgb,full_z;
#endif
    int frame=0;
    cv::Mat descriptors,thumbnail,rgb,depth,gray;
    std::vector<Vec> points;
};
inline Capture read(const Entry& input,int frame,int cap,bool sift,bool keep_gray=false){
    require(frame>=0&&frame%40!=39,"held frame");
    auto rgb=cv::imread(input.colour.string(),cv::IMREAD_COLOR);
    auto z=cv::imread(input.range.string(),cv::IMREAD_UNCHANGED);
    require(rgb.type()==CV_8UC3&&z.type()==CV_16UC1&&rgb.rows==480&&rgb.cols==640&&
            z.size()==rgb.size(),"invalid registered RGB-D");
    Capture out;
    out.frame=frame;
    if(frame%8==0){
#ifdef SG_DETAIL
        cv::cvtColor(rgb,out.full_rgb,cv::COLOR_BGR2RGB);
        out.full_z=z;
#endif
        out.rgb.create(120,160,rgb.type());
        out.depth.create(120,160,z.type());
        for(int r=0;r<120;++r)for(int c=0;c<160;++c){
            out.rgb.at<cv::Vec3b>(r,c)=rgb.at<cv::Vec3b>(4*r+1,4*c+1);
            out.depth.at<uint16_t>(r,c)=z.at<uint16_t>(4*r+1,4*c+1);
        }
    }
    cv::Mat gray,lo,hi,valid;
    cv::cvtColor(rgb,gray,cv::COLOR_BGR2GRAY);
    if(keep_gray)out.gray=gray;
    cv::resize(gray,out.thumbnail,cv::Size(24,18),0,0,cv::INTER_AREA);
    out.thumbnail.convertTo(out.thumbnail,CV_32F);
    out.thumbnail-=cv::mean(out.thumbnail)[0];
    out.thumbnail/=std::max(cv::norm(out.thumbnail),1.);
    cv::erode(z,lo,cv::Mat());
    cv::dilate(z,hi,cv::Mat());
    valid.create(z.size(),CV_8U);
    for(int i=0;i<z.rows;++i){
        auto a=lo.ptr<uint16_t>(i),b=hi.ptr<uint16_t>(i);
        auto ok=valid.ptr<uint8_t>(i);
        for(int j=0;j<z.cols;++j)
            ok[j]=(a[j]>=1500&&b[j]<=40000&&(b[j]-a[j])<200.+1.8e-6*a[j]*double(a[j]))?255:0;
    }
    std::vector<cv::KeyPoint> k;
    cv::Mat desc;
    if(sift){
        auto det=cv::SIFT::create(2*cap,3,.018);
        det->detectAndCompute(gray,valid,k,desc);
    } else {
        auto det=cv::ORB::create(2*cap,1.2f,6,20,0,2,cv::ORB::HARRIS_SCORE,31,8);
        det->detectAndCompute(gray,valid,k,desc);
    }
    if(k.empty())return out;
    std::vector<int> perm(k.size());
    std::iota(perm.begin(),perm.end(),0);
    std::stable_sort(perm.begin(),perm.end(),[&](int a,int b){return k[a].response>k[b].response;});
    std::array<int,20*15> quota{};
    std::vector<unsigned char> seen(320*240);
    std::vector<int> chosen;
    for(int j:perm){
        auto px=k[j].pt;
        int x=cvRound(px.x),y=cvRound(px.y);
        if(x<0||x>=640||y<0||y>=480||!valid.at<uint8_t>(y,x))continue;
        int block=(y/32)*20+x/32,idx=(y/2)*320+x/2;
        if(seen[idx]||quota[block]>=std::max(6,cap/64))continue;
        seen[idx]=1;
        quota[block]++;
        const double d=z.at<uint16_t>(y,x)/5000.;
        out.points.emplace_back(d*(px.x-319.5)/525.,d*(px.y-239.5)/525.,d);
        chosen.push_back(j);
        if(int(chosen.size())>=cap)break;
    }
    out.descriptors.create(int(chosen.size()),desc.cols,desc.type());
    for(int i=0;i<int(chosen.size());++i){
        auto target=out.descriptors.row(i);
        desc.row(chosen[i]).copyTo(target);
        if(sift){
            target/=std::max(cv::sum(target)[0],1.);
            cv::sqrt(target,target);
        }
    }
    return out;
}

inline std::vector<std::pair<int,int>> candidates(const std::vector<Capture>& frames){
    std::set<std::pair<int,int>> links;
    for(int j=1;j<int(frames.size());++j){
        for(int delta:{1,2,3,5,8,13})if(j>=delta)links.emplace(j-delta,j);
        std::vector<std::pair<double,int>> score;
        for(int i=0;i<j-8;++i)score.emplace_back(-frames[i].thumbnail.dot(frames[j].thumbnail),i);
        std::sort(score.begin(),score.end());
        std::vector<int> selected;
        for(auto [cost,i]:score){
            (void)cost;
            if(std::any_of(selected.begin(),selected.end(),[&](int a){return std::abs(a-i)<5;}))continue;
            selected.push_back(i);
            links.emplace(i,j);
            if(selected.size()>=6)break;
        }
    }
    return {links.begin(),links.end()};
}
} // namespace sgr
