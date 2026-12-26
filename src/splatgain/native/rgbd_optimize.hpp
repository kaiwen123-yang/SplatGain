#pragma once
#include "rgbd_matches.hpp"

namespace sgr {
using Block=cv::Matx<double,6,6>;
using Step=cv::Vec<double,6>;
using Jac=cv::Matx<double,3,6>;

inline Jac derivative(const Vec& p){
    return Jac{1,0,0,0,p[2],-p[1],
               0,1,0,-p[2],0,p[0],
               0,0,1,p[1],-p[0],0};
}
struct PairTerms {
    Block aa=Block::zeros(),ab=Block::zeros(),bb=Block::zeros();
    Step u=Step::all(0.),v=Step::all(0.);
    double cost=0.;
};

// Robust block normal equations, left camera increments in world coordinates.
inline PairTerms terms(const Link& e,const std::vector<Rigid>& poses,double scale,bool linearize){
    PairTerms t;
    const double cap=(e.b-e.a>8?.7:1.)*std::min(1.,48./e.pairs.size());
    for(const auto& p:e.pairs){
        Vec a=poses[e.a](p.a),b=poses[e.b](p.b),err=a-b;
        double c2=(scale+p.sigma)*(scale+p.sigma);
        double precision=cap*.025*.025/(p.sigma*p.sigma);
        double q=err.dot(err)/c2;
        t.cost+=precision*c2*std::log1p(q);
        if(!linearize)continue;
        double w=precision/(1.+q);
        auto J=derivative(a),K=derivative(b);
        t.aa+=w*(J.t()*J);
        t.bb+=w*(K.t()*K);
        t.ab-=w*(J.t()*K);
        t.u+=w*(J.t()*err);
        t.v-=w*(K.t()*err);
    }
    return t;
}

inline double dot(const std::vector<Step>& a,const std::vector<Step>& b){
    double total=0.;
    for(size_t i=1;i<a.size();++i)total+=a[i].dot(b[i]);
    return total;
}

inline std::vector<Step> direction(const std::vector<Link>& edges,const std::vector<PairTerms>& h,int n){
    std::vector<Step> x(n,Step::all(0.)),b=x,z=x,p=x,v=x;
    std::vector<Block> D(n,Block::zeros()),inv=D;
    for(size_t i=0;i<edges.size();++i){
        const auto& e=edges[i];
        D[e.a]+=h[i].aa;D[e.b]+=h[i].bb;
        b[e.a]-=h[i].u;b[e.b]-=h[i].v;
    }
    for(int i=1;i<n;++i){
        for(int k=0;k<6;++k)D[i](k,k)+=1.e-6*std::max(1.,D[i](k,k));
        bool ok=false;
        inv[i]=D[i].inv(cv::DECOMP_CHOLESKY,&ok);
        require(ok,"nonpositive damped camera block");
        z[i]=p[i]=inv[i]*b[i];
    }
    b[0]=Step::all(0.);
    double f=dot(b,z);
    double tolerance=std::max(1.e-22,f*1.e-10);
    for(int step=0;step<100&&f>tolerance;++step){
        for(int i=1;i<n;++i)v[i]=D[i]*p[i];
        for(size_t i=0;i<edges.size();++i){
            const auto& e=edges[i];
            v[e.a]+=h[i].ab*p[e.b];
            v[e.b]+=h[i].ab.t()*p[e.a];
        }
        double denom=dot(p,v);
        if(denom<=1.e-24)break;
        double amount=f/denom;
        for(int i=1;i<n;++i){
            x[i]+=amount*p[i];
            b[i]-=amount*v[i];
            z[i]=inv[i]*b[i];
        }
        double next=dot(b,z);
        for(int i=1;i<n;++i)p[i]=z[i]+(next/f)*p[i];
        f=next;
    }
    return x;
}

inline int refine(std::vector<Rigid>& poses,const std::vector<Link>& edges,int passes){
    int accepted=0;
    std::vector<PairTerms> h(edges.size());
    std::vector<double> test(edges.size());
    for(int iter=0;iter<passes;++iter){
        double scale=std::max(.035,.42*std::pow(.55,iter));
        #pragma omp parallel for schedule(dynamic,32)
        for(int i=0;i<int(edges.size());++i)
            h[i]=terms(edges[i],poses,scale,true);
        double loss=0.;
        for(auto& v:h)loss+=v.cost;
        auto x=direction(edges,h,int(poses.size()));
        require(std::isfinite(dot(x,x)),"invalid pose direction");
        if(dot(x,x)<1.e-15)break;
        bool ok=false;
        for(double f:{1.,.5,.25,.125,.0625}){
            std::vector<Rigid> trial=poses;
            for(int i=1;i<int(trial.size());++i){
                const auto& u=x[i];
                Mat R;
                cv::Rodrigues(Vec(f*u[3],f*u[4],f*u[5]),R);
                trial[i]=Rigid{R,Vec(f*u[0],f*u[1],f*u[2])}*poses[i];
            }
            #pragma omp parallel for schedule(dynamic,48)
            for(int i=0;i<int(edges.size());++i)
                test[i]=terms(edges[i],trial,scale,false).cost;
            if(std::accumulate(test.begin(),test.end(),0.)<loss){
                poses.swap(trial);
                ok=true;
                accepted++;
                break;
            }
        }
        if(!ok)break;
    }
    return accepted;
}
} // namespace sgr
