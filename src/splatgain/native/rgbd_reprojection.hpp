#pragma once
#include "rgbd_optimize.hpp"

// Normalized RGB-D estimates of the same 3-D point. In a camera's coordinate
// frame the two lateral pixel errors and the axial range error are independent.
// Their Cartesian propagation is rotated together with that camera.
namespace sgr::rays {
struct Mahalanobis {
    Vec a,b,center,force;
    Mat precision;
    double distance;
};

inline Mat covariance(const Rigid& pose,const Vec& sample,double depth_weight,double image_sigma){
    const double z=sample[2];
    const double side=z*image_sigma/525.,depth=depth_weight*(.004+.002*z*z);
    const Vec f(pose.R(0,2),pose.R(1,2),pose.R(2,2));
    const Vec beam=pose.R*(sample*(1./z));
    return (side*side)*(Mat::eye()-f*f.t())+(depth*depth)*(beam*beam.t());
}
inline Mahalanobis profile(const Rigid& a,const Rigid& b,const Correspondence& p,
                           double depth_weight,double image_sigma){
    Mat A=covariance(a,p.a,depth_weight,image_sigma),B=covariance(b,p.b,depth_weight,image_sigma);
    Vec x=a(p.a),y=b(p.b),e=x-y;
    Mat W=(A+B).inv(cv::DECOMP_LU);
    Vec v=W*e;
    return {x,y,x-A*v,v,W,e.dot(v)};
}

inline PairTerms equations(const Link& edge,const std::vector<Rigid>& poses,double radius,
                           double depth_weight,double image_sigma,bool derivative_needed,bool balance){
    PairTerms q;
    const double cap=balance?(edge.b-edge.a>8?.7:1.)*std::min(1.,48./edge.pairs.size()):1.;
    const Rigid& a=poses[edge.a];
    const Rigid& b=poses[edge.b];
    for(const auto& sample:edge.pairs){
        auto val=profile(a,b,sample,depth_weight,image_sigma);
        double u=val.distance/(radius*radius);
        q.cost+=cap*radius*radius*std::log1p(u);
        if(!derivative_needed)continue;
        // Linearize each whitened observation at the common point and
        // eliminate its three free coordinates. The two camera Jacobians
        // are exact opposites in the left increment convention.
        auto J=derivative(val.center);
        double w=cap/(1.+u);
        q.aa+=w*((J.t()*val.precision)*J);
        q.u+=w*(J.t()*val.force);
    }
    q.bb=q.aa;q.ab=-q.aa;q.v=-q.u;
    return q;
}

struct Recipe {
    int first,iterations;
    double depth,image;
    bool balance;
};
inline Recipe read_recipe(const std::string& name){
    if(name=="same")return {10,0,1.,1.,true};
    if(name=="ray4")return {4,6,4.,1.25,true};
    if(name=="ray1")return {4,6,1.,1.25,true};
    if(name=="ray8")return {4,6,8.,1.25,true};
    if(name=="direct")return {0,10,4.,1.25,true};
    if(name=="short")return {2,4,4.,1.25,true};
    if(name=="all")return {4,6,4.,1.25,false};
    if(name=="crisp")return {4,6,4.,.75,true};
    throw std::runtime_error("unknown refit method");
}

inline int solve(std::vector<Rigid>& poses,const std::vector<Link>& edges,const Recipe& info){
    int accepted=refine(poses,edges,info.first);
    if(!info.iterations)return accepted;
    const int n=int(edges.size());
    std::vector<PairTerms> H(n);
    std::vector<double> terms(n);
    for(int iter=0;iter<info.iterations;++iter){
        double threshold=std::max(2.7,(info.first?12.:38.)*std::pow(.60,iter));
        #pragma omp parallel for schedule(dynamic,24)
        for(int j=0;j<n;j++)
            H[j]=equations(edges[j],poses,threshold,info.depth,info.image,true,info.balance);
        double loss=0.;
        for(auto& h:H)loss+=h.cost;
        auto delta=direction(edges,H,int(poses.size()));
        double length=dot(delta,delta);
        require(std::isfinite(loss)&&std::isfinite(length),"invalid profiled step");
        if(length<1.e-16)break;
        for(double weight:{1.,.5,.25,.125,.0625}){
            std::vector<Rigid> trial=poses;
            for(int i=1;i<int(poses.size());++i){
                const auto& x=delta[i];
                Mat R;
                cv::Rodrigues(Vec(x[3],x[4],x[5])*weight,R);
                trial[i]=Rigid{R,Vec(x[0],x[1],x[2])*weight}*poses[i];
            }
            #pragma omp parallel for schedule(dynamic,36)
            for(int j=0;j<n;j++)
                terms[j]=equations(edges[j],trial,threshold,info.depth,info.image,false,info.balance).cost;
            double next=std::accumulate(terms.begin(),terms.end(),0.);
            if(std::isfinite(next)&&next<loss){
                poses.swap(trial);
                ++accepted;
                break;
            }
        }
    }
    return accepted;
}
} // namespace sgr::rays
