#pragma once
#include "rgbd_optimize.hpp"

namespace sgr {
constexpr int width=160,height=120;
constexpr double focus=131.25,cx=79.625,cy=59.625;
struct Sample {
    cv::Vec3f xyz={0,0,0};
    cv::Vec3f normal={0,0,0};
    float intensity=0.f;
    bool smooth=false;
};
struct Grid {
    std::vector<Sample> pixels;
    explicit Grid():pixels(width*height){}
};
inline Grid grid(const cv::Mat& rgb,const cv::Mat& depth){
    require(rgb.type()==CV_8UC3&&depth.type()==CV_16UC1&&depth.size()==rgb.size()&&
            depth.size()==cv::Size(width,height),"expected registered 160 by 120");
    Grid view;
    auto& X=view.pixels;
    cv::Mat g;
    cv::cvtColor(rgb,g,cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(g,g,{3,3},.72);
    for(int r=0;r<height;++r)for(int u=0;u<width;++u){
        int i=r*width+u;
        double z=depth.at<uint16_t>(r,u)/5000.;
        X[i].intensity=g.at<uint8_t>(r,u);
        if(z>=.3&&z<=8.)X[i].xyz=cv::Vec3f(z*(u-cx)/focus,z*(r-cy)/focus,z);
    }
    for(int r=1;r<height-1;++r)for(int u=1;u<width-1;++u){
        int i=r*width+u;
        auto z=X[i].xyz[2];
        if(!(z>0.))continue;
        float range=0;
        for(int j:{i-1,i+1,i-width,i+width})range=std::max(range,std::abs(X[j].xyz[2]-z));
        if(range>.035+.008*z*z)continue;
        auto n=(X[i+1].xyz-X[i-1].xyz).cross(X[i+width].xyz-X[i-width].xyz);
        double norm=cv::norm(n);
        if(norm<1.e-8)continue;
        n/=norm;
        if(n.dot(X[i].xyz)<.18*z)continue;
        X[i].normal=n;
        X[i].smooth=true;
    }
    return view;
}

struct Local {
    Block H=Block::zeros();
    Step g=Step::all(0.);
    int count=0;
    double loss=0.;
    void add(const Vec& p,const Vec& n,double residual,double weight){
        Vec w=p.cross(n);
        Step a(n[0],n[1],n[2],w[0],w[1],w[2]);
        for(int i=0;i<6;++i){
            double u=weight*a[i];
            g[i]+=u*residual;
            for(int j=0;j<=i;++j)H(i,j)+=u*a[j];
        }
    }
};

inline Local align(const Grid& src,const Grid& dst,const Rigid& a,const Rigid& b,
                   int phase,bool photo,double broad){
    const auto rel=b.inverse()*a;
    Local out;
    const auto& d=dst.pixels;
    for(int r=2+phase/3;r<height-2;r+=3)for(int col=2+phase%3;col<width-2;col+=3){
        auto& f=src.pixels[r*width+col];
        if(!f.smooth)continue;
        Vec point=f.xyz;
        Vec q=rel(point);
        if(!(q[2]>.2&&q[2]<8.2))continue;
        double z=q[2],x=q[0]/z,y=q[1]/z,u=x*focus+cx,v=y*focus+cy;
        if(!(u>1.&&u<width-2&&v>1.&&v<height-2))continue;
        const Sample& s=d[cvRound(v)*width+cvRound(u)];
        if(!s.smooth)continue;
        Vec n=s.normal;
        if(n.dot(rel.R*Vec(f.normal))<.72)continue;
        const double tol=std::min(.12,.015+.004*z*z);
        if(std::abs(z-s.xyz[2])>broad*tol*3.)continue;
        double e=n.dot(q-Vec(s.xyz));
        if(std::abs(e)>2.8*broad*tol)continue;
        Vec global=a(point);
        double relative=e/(tol*broad);
        double w=.000625/(tol*tol)/(1.+relative*relative);
        out.add(global,b.R*n,e,w);
        out.count++;
        out.loss+=e*e;
        if(!photo)continue;
        int i=int(v)*width+int(u);
        const auto &p0=d[i],&p1=d[i+1],&p2=d[i+width],&p3=d[i+width+1];
        if(!p0.smooth||!p1.smooth||!p2.smooth||!p3.smooth)continue;
        if(std::max({std::abs(p1.xyz[2]-p0.xyz[2]),std::abs(p2.xyz[2]-p0.xyz[2]),
                    std::abs(p3.xyz[2]-p0.xyz[2])})>2.*tol)continue;
        double du=u-int(u),dv=v-int(v);
        double top=(1.-du)*p0.intensity+du*p1.intensity;
        double bottom=(1.-du)*p2.intensity+du*p3.intensity;
        double dx=(1.-dv)*(p1.intensity-p0.intensity)+dv*(p3.intensity-p2.intensity);
        double dy=bottom-top;
        double l=top+(bottom-top)*dv-f.intensity;
        const double m=.0012;
        Vec grad=Vec(dx,dy,-dx*x-dy*y)*(m*focus/z);
        const double qphoto=l/(15.*broad);
        out.add(global,b.R*grad,m*l,(.18/(1.+qphoto*qphoto))/(1.+relative*relative));
    }
    return out;
}

inline PairTerms correspondence(const std::vector<Grid>& cloud,const std::vector<Rigid>& P,
           const std::vector<Rigid>& prior,int i,int j,int iteration,bool photo,double weight){
    const int phase=(iteration*5)%9;
    const double broad=iteration<3?1.8:1.;
    auto a=align(cloud[i],cloud[j],P[i],P[j],phase,photo,broad);
    auto b=align(cloud[j],cloud[i],P[j],P[i],phase,photo,broad);
    PairTerms pair;
    int n=a.count+b.count;
    if(n>=120){
        double energy=(a.loss+b.loss)/n;
        double factor=std::min(1.,800./n)/(1.+energy/(.0016*broad*broad));
        for(int p=0;p<6;++p)for(int q=0;q<=p;++q)
            pair.aa(q,p)=pair.aa(p,q)=factor*(a.H(p,q)+b.H(p,q));
        pair.ab=-pair.aa;
        pair.bb=pair.aa;
        pair.u=factor*(a.g-b.g);
        pair.v=-pair.u;
    }
    if(j-i<=3&&weight>0.){
        Rigid a0=P[i]*prior[i].inverse(),b0=P[j]*prior[j].inverse();
        for(const Vec& delta:{Vec(.8,0,0),Vec(-.8,0,0),Vec(0,.8,0),
                             Vec(0,-.8,0),Vec(0,0,.8),Vec(0,0,-.8)}){
            Vec x=(prior[i].t+prior[j].t)*.5+delta;
            Vec u=a0(x),v=b0(x),d=u-v;
            auto A=derivative(u),B=derivative(v);
            pair.aa+=weight*(A.t()*A);
            pair.bb+=weight*(B.t()*B);
            pair.ab-=weight*(A.t()*B);
            pair.u+=weight*(A.t()*d);
            pair.v-=weight*(B.t()*d);
        }
    }
    return pair;
}

inline std::vector<Link> neighbours(const std::vector<Rigid>& poses,bool loops){
    std::vector<Link> edges;
    for(int j=1;j<int(poses.size());++j){
        std::vector<int> matches;
        for(int d:{1,2,3,5})if(j>=d)matches.push_back(j-d);
        if(loops){
            std::vector<std::pair<double,int>> rank;
            for(int i=0;i+6<j;i++){
                auto R=poses[j].R.t()*poses[i].R;
                double d=cv::norm(poses[i].t-poses[j].t)+1.5*(1.-R(2,2));
                if(d<1.6)rank.emplace_back(d,i);
            }
            std::sort(rank.begin(),rank.end());
            int more=0;
            for(auto [d,i]:rank){
                (void)d;
                if(std::any_of(matches.begin(),matches.end(),[&](int k){return std::abs(i-k)<4;}))continue;
                matches.push_back(i);
                if(++more==5)break;
            }
        }
        for(int i:matches){
            Link e;
            e.a=i;e.b=j;
            edges.push_back(e);
        }
    }
    return edges;
}

inline void polish(const std::vector<Grid>& cloud,std::vector<Rigid>& poses,bool photo,bool loops,double weight){
    auto initial=poses;
    auto edges=neighbours(poses,loops);
    std::vector<PairTerms> t(edges.size());
    for(int iter=0;iter<9;++iter){
        #pragma omp parallel for schedule(dynamic,8)
        for(int k=0;k<int(edges.size());++k)
            t[k]=correspondence(cloud,poses,initial,edges[k].a,edges[k].b,iter,photo,weight);
        auto d=direction(edges,t,int(poses.size()));
        for(int j=1;j<int(poses.size());++j){
            Vec v(d[j][0],d[j][1],d[j][2]),w(d[j][3],d[j][4],d[j][5]);
            Vec delta=v+w.cross(poses[j].t);
            require(std::isfinite(cv::norm(delta)+cv::norm(w)),"ill-conditioned refinement");
            double k=std::min({.75,.04/(cv::norm(delta)+1.e-14),.025/(cv::norm(w)+1.e-14)});
            Mat R;cv::Rodrigues(k*w,R);
            poses[j]=Rigid{R*poses[j].R,poses[j].t+k*delta};
        }
    }
}
} // namespace sgr
