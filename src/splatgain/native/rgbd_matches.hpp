#pragma once
#include "rgbd_pairs.hpp"
#include <cstring>

namespace sgr {
struct Correspondence {
    Vec a,b;
    double sigma;
};
struct Link {
    int a=-1,b=-1;
    std::vector<Correspondence> pairs;
    Rigid forward;
    double quality=0.,error=0.;
};

inline std::vector<std::pair<int,int>> match(const cv::Mat& left,const cv::Mat& right,bool sift){
    int n=left.rows,m=right.rows;
    std::vector<std::pair<int,int>> valid;
    if(n<8||m<8)return valid;
    std::vector<int> f(n,-1),g(m,-1);
    if(!sift){
        std::vector<int> reverseCost(m,257);
        for(int a=0;a<n;++a){
            uint64_t p[4];
            std::memcpy(p,left.ptr(a),32);
            int best=257,second=257,idx=-1;
            for(int b=0;b<m;++b){
                uint64_t q[4];
                std::memcpy(q,right.ptr(b),32);
                int d=__builtin_popcountll(p[0]^q[0])+__builtin_popcountll(p[1]^q[1])+
                      __builtin_popcountll(p[2]^q[2])+__builtin_popcountll(p[3]^q[3]);
                if(d<reverseCost[b]){reverseCost[b]=d;g[b]=a;}
                if(d<best){second=best;best=d;idx=b;}else second=std::min(second,d);
            }
            if(best<70&&best*100<85*second)f[a]=idx;
        }
    } else {
        cv::Mat S=left*right.t();
        std::vector<float> reverseCost(m,-1.f);
        for(int a=0;a<n;++a){
            float best=-1.f,second=-1.f;
            int idx=-1;
            for(int b=0;b<m;++b){
                float v=S.at<float>(a,b);
                if(v>reverseCost[b]){reverseCost[b]=v;g[b]=a;}
                if(v>best){second=best;best=v;idx=b;}else second=std::max(second,v);
            }
            if(best>.72f&&(1.f-best)<.72f*(1.f-second))f[a]=idx;
        }
    }
    for(int a=0;a<n;++a)if(f[a]>=0&&g[f[a]]==a)valid.emplace_back(a,f[a]);
    return valid;
}

inline bool basis(const Vec& a,const Vec& b,const Vec& c,Mat& B){
    Vec x=b-a,z=x.cross(c-a);
    double len=cv::norm(x),area=cv::norm(z);
    if(len<.04||area<.003||area<.02*len)return false;
    x/=len;z/=area;
    Vec y=z.cross(x);
    B=Mat(x[0],y[0],z[0],x[1],y[1],z[1],x[2],y[2],z[2]);
    return true;
}

inline bool fit(const std::vector<Correspondence>& pts,Rigid& X,double cut){
    Vec u(0,0,0),v(0,0,0);
    double sum=0.;
    Mat cross=Mat::zeros();
    for(const auto& p:pts){
        Vec e=X(p.a)-p.b;
        double q=e.dot(e)/(p.sigma*p.sigma*cut*cut);
        if(q>=1.)continue;
        double w=(1.-q)/(p.sigma*p.sigma);
        sum+=w;
        u+=w*p.a;v+=w*p.b;
        cross+=w*p.a*p.b.t();
    }
    if(sum<=0.)return false;
    u/=sum;v/=sum;
    Mat H=cross*(1./sum)-u*v.t();
    Mat U,Vt;
    Vec d;
    cv::SVD::compute(H,d,U,Vt);
    if(d[1]<.0005)return false;
    if(cv::determinant(Vt.t()*U.t())<0.)for(int j=0;j<3;++j)Vt(2,j)*=-1.;
    X.R=Vt.t()*U.t();
    X.t=v-X.R*u;
    return true;
}

inline Link connect(const std::vector<Capture>& views,int i,int j,bool sift){
    auto ids=match(views[i].descriptors,views[j].descriptors,sift);
    const bool near=j-i<=3;
    const int need=near?7:13;
    if(int(ids.size())<need)return {};
    std::vector<Correspondence> pts;
    for(auto [a,b]:ids){
        auto u=views[i].points[a],v=views[j].points[b];
        double z=std::min(u[2],v[2]);
        pts.push_back({u,v,std::min(.12,.018+.0035*z*z)});
    }
    std::mt19937 rng(uint32_t(i)*741109u+uint32_t(j)*66103u+137u);
    Rigid X;
    double best=0;
    for(int iter=0;iter<96;++iter){
        auto &a=pts[rng()%pts.size()],&b=pts[rng()%pts.size()],&c=pts[rng()%pts.size()];
        if(&a==&b||&a==&c||&b==&c)continue;
        if(std::abs(cv::norm(a.a-b.a)-cv::norm(a.b-b.b))>2.*(a.sigma+b.sigma))continue;
        Mat A,B;
        if(!basis(a.a,b.a,c.a,A)||!basis(a.b,b.b,c.b,B))continue;
        Mat R=B*A.t();
        Rigid trial={R,((a.b+b.b+c.b)-R*(a.a+b.a+c.a))/3.};
        double score=0.;
        for(const auto& p:pts){
            Vec e=trial(p.a)-p.b;
            score+=std::max(0.,1.-e.dot(e)/(4.*p.sigma*p.sigma));
        }
        if(score>best){best=score;X=trial;}
        if(best>.90*pts.size()&&iter>=12)break;
    }
    if(best<need*.56||!fit(pts,X,2.8)||!fit(pts,X,2.)||!fit(pts,X,1.65))return {};
    Link result;
    result.a=i;result.b=j;result.forward=X;
    double err=0.;
    std::set<std::pair<int,int>> regions;
    for(const auto& p:pts){
        Vec e=X(p.a)-p.b;
        double value=e.dot(e)/(p.sigma*p.sigma);
        if(value>1.7*1.7)continue;
        err+=value;
        result.pairs.push_back(p);
        regions.emplace(int((p.a[0]/p.a[2]*525.+319.5)/128.),int((p.a[1]/p.a[2]*525.+239.5)/120.));
    }
    double n=double(result.pairs.size());
    if(n<need||n<(near?.22:.34)*pts.size()||regions.size()<(near?2u:3u))return {};
    result.error=std::sqrt(err/n);
    result.quality=std::min(n,110.)*(n/pts.size())/(.35+result.error);
    return result;
}

// Only the origin-connected component has a metric gauge. Never fill gaps by interpolation.
inline std::vector<bool> place(const std::vector<Link>& links,std::vector<Rigid>& poses){
    std::vector<std::vector<int>> adjacency(poses.size());
    for(int e=0;e<int(links.size());++e){
        auto& l=links[e];
        adjacency[l.a].push_back(e);
        adjacency[l.b].push_back(e);
    }
    std::vector<double> cost(poses.size(),INFINITY);
    std::vector<bool> done(poses.size());
    using Item=std::pair<double,int>;
    std::priority_queue<Item,std::vector<Item>,std::greater<Item>> todo;
    todo.emplace(0.,0);cost[0]=0.;
    while(!todo.empty()){
        auto [score,a]=todo.top();
        todo.pop();
        if(done[a])continue;
        done[a]=true;
        for(int i:adjacency[a]){
            const Link& e=links[i];
            int b=a==e.a?e.b:e.a;
            if(done[b])continue;
            double w=score+(e.b-e.a>8?1.8:1.)/std::sqrt(e.quality);
            if(w<cost[b]){
                cost[b]=w;
                poses[b]=poses[a]*(a==e.a?e.forward.inverse():e.forward);
                todo.emplace(w,b);
            }
        }
    }
    return done;
}
} // namespace sgr
