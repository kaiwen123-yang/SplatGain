#pragma once
#include "rgbd_dense.hpp"
#include <opencv2/video/tracking.hpp>

// Every target of the same source ray can share one metric depth correction.
// A disjoint depth per link is the ablation; the two use the same measurements.
namespace sgr::bundle {
constexpr double fx=525., x0=319.5, y0=239.5;
constexpr int LIMIT=10;
using Point=cv::Point2f;
struct View {
    cv::Mat z;
    std::vector<cv::Mat> pyramid;
    std::vector<Point> uv;
    std::vector<Vec> ray;
    std::vector<double> range;
};
struct Read {
    int at=0;
    double x=0.,y=0.,z=0.,weight=0.,dz=0.;
};
struct Track {
    Vec unit;
    double measured=0.,dz=0.;
    std::vector<Read> hits;
};
struct Fan {
    std::vector<int> ids;
    std::vector<Track> points;
};
inline Point project(Vec p){
    return Point(float(x0+fx*p[0]/p[2]),float(y0+fx*p[1]/p[2]));
}
inline Vec bearing(Point q){
    return Vec((q.x-x0)/fx,(q.y-y0)/fx,1.);
}
inline double tolerance(double z){return .008+.0025*z*z;}
inline double reliable(const cv::Mat& z,Point q){
    if(!(q.x>=4. && q.y>=4. && q.x<z.cols-4 && q.y<z.rows-4))return 0.;
    int u=cvRound(q.x),v=cvRound(q.y);
    int c=z.at<uint16_t>(v,u);
    if(c<1500||c>40000)return 0.;
    double d=c/5000.;
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
        int val=z.at<uint16_t>(v+j,u+i);
        if(val<1500||val>40000||std::abs(val-c)>5000.*(2.5*tolerance(d)))return 0.;
    }
    return d;
}

inline View corners(const Entry& entry,int max_points){
    cv::Mat grey=cv::imread(entry.colour.string(),cv::IMREAD_GRAYSCALE);
    View v;
    v.z=cv::imread(entry.range.string(),cv::IMREAD_UNCHANGED);
    require(grey.type()==CV_8U&&grey.rows==480&&grey.cols==640&&v.z.type()==CV_16U&&
            v.z.size()==grey.size(),"expected registered RGB-D");
    std::vector<Point> seeds;
    cv::goodFeaturesToTrack(grey,seeds,3*max_points,.008,8.,cv::noArray(),5);
    for(auto q:seeds){
        double z=reliable(v.z,q);
        if(z<=0.)continue;
        v.uv.push_back(q);
        v.ray.push_back(bearing(q));
        v.range.push_back(z);
        if(int(v.uv.size())==max_points)break;
    }
    cv::buildOpticalFlowPyramid(grey,v.pyramid,{17,17},2,true);
    return v;
}

inline std::vector<int> related(const std::vector<Rigid>& P,int index){
    std::vector<int> list{index};
    for(int d:{-1,1,-2,2,-4,4})
        if(index+d>=0&&index+d<int(P.size()))list.push_back(index+d);
    std::vector<std::pair<double,int>> rank;
    for(int j=0;j<int(P.size());j++){
        auto R=P[index].R.t()*P[j].R;
        double cost=cv::norm(P[index].t-P[j].t)+1.5*(1.-R(2,2));
        if(cost<1.2 && std::abs(j-index)>6)rank.emplace_back(cost,j);
    }
    std::sort(rank.begin(),rank.end());
    for(auto [cost,j]:rank){
        (void)cost;
        if(std::any_of(list.begin(),list.end(),[&](int i){return std::abs(j-i)<4;}))continue;
        list.push_back(j);
        if(int(list.size())==LIMIT)break;
    }
    return list;
}

inline Fan construct(const std::vector<View>& images,const std::vector<Rigid>& P,int anchor){
    Fan g;
    g.ids=related(P,anchor);
    const auto& s=images[anchor];
    for(size_t i=0;i<s.uv.size();i++)g.points.push_back(Track{s.ray[i],s.range[i],0.,{}});
    const auto window=cv::Size(17,17);
    cv::TermCriteria term(cv::TermCriteria::COUNT|cv::TermCriteria::EPS,15,.015);
    for(int k=1;k<int(g.ids.size());k++){
        const auto& t=images[g.ids[k]];
        Rigid rel=P[g.ids[k]].inverse()*P[anchor];
        std::vector<Point> from,to,back;
        std::vector<int> ids;
        for(size_t i=0;i<s.uv.size();i++){
            Vec q=rel(s.ray[i]*s.range[i]);
            if(q[2]<.25)continue;
            auto v=project(q);
            if(v.x<6.f||v.x>=634.f||v.y<6.f||v.y>=474.f)continue;
            from.push_back(s.uv[i]);to.push_back(v);ids.push_back(int(i));
        }
        if(from.size()<8)continue;
        auto guess=to;
        std::vector<unsigned char> forward,reverse;
        std::vector<float> ef,er;
        cv::calcOpticalFlowPyrLK(s.pyramid,t.pyramid,from,to,forward,ef,window,2,term,
                                 cv::OPTFLOW_USE_INITIAL_FLOW);
        back=from;
        cv::calcOpticalFlowPyrLK(t.pyramid,s.pyramid,to,back,reverse,er,window,2,term,
                                 cv::OPTFLOW_USE_INITIAL_FLOW);
        for(size_t i=0;i<from.size();i++){
            if(!forward[i]||!reverse[i]||ef[i]>20.f||er[i]>20.f||
               cv::norm(to[i]-guess[i])>18.)continue;
            double fb=cv::norm(back[i]-from[i]);
            if(!(fb<1.25))continue;
            double z=reliable(t.z,to[i]);
            auto& point=g.points[ids[i]];
            if(z<=0.||std::abs(rel(point.unit*point.measured)[2]-z)>.08+3.*tolerance(z))continue;
            double w=1./(1.+fb*fb*3.+ef[i]*ef[i]/225.);
            point.hits.push_back(Read{k,to[i].x,to[i].y,z,w,0.});
        }
    }
    return g;
}

struct Linear {
    std::array<Step,LIMIT> u;
    std::array<Block,LIMIT*LIMIT> h;
    Linear(){u.fill(Step::all(0.));h.fill(Block::zeros());}
    Block& H(int i,int j){return h[i*LIMIT+j];}
};

struct Eliminate {
    double c=0.,b=0.;
    std::array<Step,LIMIT> cross;
    Eliminate(double dz,double z){
        c=1./std::pow(tolerance(z),2);
        b=c*dz;
        cross.fill(Step::all(0.));
    }
    void reduce(Linear& out,int n)const{
        for(int i=0;i<n;i++){
            out.u[i]-=cross[i]*(b/c);
            for(int j=i;j<n;j++)out.H(i,j)-=(cross[i]*cross[j].t())*(1./c);
        }
    }
};

inline void ray(Linear& t,Eliminate& profile,int at,const Vec& p,const Vec& n,
                const Vec& along,double value,double weight){
    Vec w=p.cross(n);
    Step J{n[0],n[1],n[2],w[0],w[1],w[2]};
    Step v=J*weight;
    const Block H=v*J.t();
    t.H(0,0)+=H;t.H(at,at)+=H;t.H(0,at)-=H;
    t.u[0]+=v*value;t.u[at]-=v*value;
    double gz=along.dot(n);
    profile.c+=weight*gz*gz;
    profile.b+=weight*gz*value;
    profile.cross[0]+=v*gz;profile.cross[at]-=v*gz;
}

inline void observe(Linear& out,Eliminate& profile,const Rigid& target,
                    const Read& r,const Vec& X,const Vec& A,double robust){
    Vec q=target.inverse()(X);
    if(!(q[2]>.1))return;
    double x=q[0]/q[2],y=q[1]/q[2],s=fx/q[2];
    double dx=x0+fx*x-r.x,dy=y0+fx*y-r.y,st=tolerance(r.z);
    double dz=(q[2]-r.z)/st;
    double weight=r.weight/(1.+(dx*dx+dy*dy+dz*dz)/(robust*robust));
    ray(out,profile,r.at,X,target.R*Vec(s,0,-x*s),A,dx,weight);
    ray(out,profile,r.at,X,target.R*Vec(0,s,-y*s),A,dy,weight);
    ray(out,profile,r.at,X,target.R*Vec(0,0,1./st),A,dz,weight);
}

inline Linear linearize(const Fan& fan,const std::vector<Rigid>& P,int method,double robust){
    const Rigid& src=P[fan.ids[0]];
    Linear out;
    for(auto& p:fan.points){
        if(p.hits.empty())continue;
        Vec A=src.R*p.unit;
        Eliminate one(p.dz,p.measured);
        for(auto& r:p.hits){
            Eliminate many(r.dz,p.measured);
            double d=method==1?r.dz:p.dz;
            Vec X=src.t+A*(p.measured+d);
            observe(out,method==1?many:one,P[fan.ids[r.at]],r,X,A,robust);
            if(method==1)many.reduce(out,int(fan.ids.size()));
        }
        if(method==2)one.reduce(out,int(fan.ids.size()));
    }
    return out;
}

inline void restore(Fan& fan,const std::vector<Rigid>& P,const std::vector<Step>& step,
                    int method,double robust,double rate){
    if(!method)return;
    const Rigid& src=P[fan.ids[0]];
    for(auto& p:fan.points){
        if(p.hits.empty())continue;
        auto recover=[&](const Eliminate& z,double &v){
            double g=z.b;
            for(size_t j=0;j<fan.ids.size();j++)g+=z.cross[j].dot(step[fan.ids[j]]);
            double limit=3.*tolerance(p.measured);
            v=std::clamp(v-rate*g/z.c,-limit,limit);
        };
        Vec A=src.R*p.unit;
        Eliminate one(p.dz,p.measured);
        Linear unused;
        for(auto& r:p.hits){
            Eliminate many(r.dz,p.measured);
            double d=method==1?r.dz:p.dz;
            Vec X=src.t+A*(p.measured+d);
            observe(unused,method==1?many:one,P[fan.ids[r.at]],r,X,A,robust);
            if(method==1)recover(many,r.dz);
        }
        if(method==2)recover(one,p.dz);
    }
}

// Condense source stars before the graph PCG. Off-diagonal blocks are not assumed symmetric.
inline std::vector<Step> solve(const std::vector<Fan>& fans,const std::vector<Linear>& blocks,
                               const std::vector<Rigid>& P,const std::vector<Rigid>& init,double tether){
    int n=int(P.size());
    std::vector<PairTerms> diagonal(n);
    std::map<std::pair<int,int>,Block> cross;
    for(int i=0;i<n;i++){
        const auto &g=fans[i];
        Linear const& b=blocks[i];
        for(int j=0;j<int(g.ids.size());j++){
            int a=g.ids[j];
            diagonal[a].aa+=b.h[j*LIMIT+j];
            diagonal[a].u+=b.u[j];
            for(int k=j+1;k<int(g.ids.size());k++){
                int c=g.ids[k];
                if(a<c)cross.try_emplace({a,c},Block::zeros()).first->second+=b.h[j*LIMIT+k];
                else cross.try_emplace({c,a},Block::zeros()).first->second+=b.h[j*LIMIT+k].t();
            }
        }
    }
    std::vector<Link> edges(n);
    for(int i=0;i<n;i++){
        edges[i].a=edges[i].b=i;
        for(auto q:{Vec(0,0,0),Vec(.5,0,1),Vec(-.5,0,1),Vec(0,.5,1),Vec(0,-.5,1)}){
            Vec x=P[i](q),prior=init[i](q);
            auto J=derivative(x);
            diagonal[i].aa+=tether*(J.t()*J);
            diagonal[i].u+=tether*(J.t()*(x-prior));
        }
    }
    for(const auto& [pair,B]:cross){
        Link link;link.a=pair.first;link.b=pair.second;
        edges.push_back(link);
        PairTerms v;v.ab=B;
        diagonal.push_back(v);
    }
    return direction(edges,diagonal,n);
}

inline void optimize(std::vector<Fan>& fans,std::vector<Rigid>& P,int method,double tether){
    int n=int(P.size());
    auto init=P;
    std::vector<Linear> data(n);
    for(int it=0;it<8;it++){
        double robust=it<2?5.:(it<5?2.5:1.5);
        #pragma omp parallel for schedule(dynamic,1)
        for(int j=0;j<n;j++)data[j]=linearize(fans[j],P,method,robust);
        auto x=solve(fans,data,P,init,tether);
        double scale=.85;
        for(int j=1;j<n;j++){
            Vec v(x[j][0],x[j][1],x[j][2]),w(x[j][3],x[j][4],x[j][5]);
            scale=std::min({scale,.035/(1.e-12+cv::norm(v+w.cross(P[j].t))),
                            .020/(1.e-12+cv::norm(w))});
        }
        require(std::isfinite(dot(x,x))&&scale>0.,"nonfinite bundle increment");
        #pragma omp parallel for schedule(dynamic,1)
        for(int j=0;j<n;j++)restore(fans[j],P,x,method,robust,scale);
        for(int j=1;j<n;j++){
            Mat R;
            cv::Rodrigues(Vec(x[j][3],x[j][4],x[j][5])*scale,R);
            P[j]=Rigid{R,Vec(x[j][0],x[j][1],x[j][2])*scale}*P[j];
        }
    }
}
} // namespace sgr::bundle
