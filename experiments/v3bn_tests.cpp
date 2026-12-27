#include "rgbd_reprojection.hpp"
#include <iostream>
#include <random>
using namespace sgr;

Rigid delta(int axis,double scale){
    Mat R;
    Vec t(0.,0.,0.),w=t;
    (axis<3?t:w)[axis%3]=scale;
    cv::Rodrigues(w,R);
    return {R,t};
}
int main(){
    try{
        std::mt19937 rng(7701);
        std::uniform_real_distribution<double> noise(-1.,1.);
        std::cout<<"depth_scale,cases,derivatives,point_error,gradient_error,gauge_error,objective_error\n";
        for(double depth:{1.,4.,8.}){
            double point=0.,gradient=0.,gauge=0.,objective=0.;
            for(int i=0;i<64;i++){
                Vec u(.5*noise(rng),.4*noise(rng),1.6+.8*noise(rng));
                std::vector<Rigid> T(2);
                T[0]=delta(3,.23)*delta(4,.5)*delta(1,.2);
                T[1]=delta(4,.51)*delta(3,.22)*delta(0,.08);
                Vec v=T[1].inverse()(T[0](u))+Vec(.005*noise(rng),.01*noise(rng),.02*noise(rng));
                Link e;e.a=0;e.b=1;e.pairs.push_back({u,v,.03});
                auto data=rays::profile(T[0],T[1],e.pairs[0],depth,1.25);
                auto H=rays::equations(e,T,2.7,depth,1.25,true,true);
                Mat A=rays::covariance(T[0],u,depth,1.25).inv();
                Mat B=rays::covariance(T[1],v,depth,1.25).inv();
                Vec truth=(A+B).inv()*(A*data.a+B*data.b);
                point=std::max(point,cv::norm(data.center-truth));
                Vec a=data.a-truth,b=data.b-truth;
                double exact=a.dot(A*a)+b.dot(B*b);
                objective=std::max(objective,std::abs(exact-data.distance)/(1.+exact));
                for(int t=0;t<2;t++)for(int k=0;k<6;k++){
                    double h=1.e-6;
                    auto plus=T,minus=T;
                    plus[t]=delta(k,h)*T[t];minus[t]=delta(k,-h)*T[t];
                    auto cost=[&](const auto& p){return rays::equations(e,p,2.7,depth,1.25,false,true).cost;};
                    double finite=(cost(plus)-cost(minus))/(2.*h);
                    double expect=2.*(t?H.v:H.u)[k];
                    gradient=std::max(gradient,std::abs(finite-expect)/(1.+std::abs(expect)));
                }
                Rigid common=delta(3,.52)*delta(4,-.18)*delta(2,.5);
                T[0]=common*T[0];T[1]=common*T[1];
                auto h=rays::equations(e,T,2.7,depth,1.25,true,true);
                gauge=std::max(gauge,std::abs(h.cost-H.cost)/(1.+H.cost));
                require(cv::norm(H.u+H.v)==0.&&cv::norm(H.aa+H.ab)==0.,"common motion leaked");
            }
            std::cout<<std::setprecision(13)<<depth<<",64,768,"<<point<<","<<gradient<<","<<gauge<<","<<objective<<"\n";
            require(point<1.e-8&&gradient<1.e-4&&gauge<1.e-8&&objective<1.e-8,"gradient or geometric identity failed");
        }
        return 0;
    }catch(const std::exception& e){
        std::cerr<<e.what()<<"\n";return 1;
    }
}
