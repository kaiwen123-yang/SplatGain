#pragma once
#include "io.hpp"
// One source camera and every splat it emitted receive the very same left rigid transform.
namespace sg::revision {
inline Cam increment(const float *q){
    Cam out{};
    double x=.02*q[3],y=.02*q[4],z=.02*q[5],t=x*x+y*y+z*z;
    double a=t>1.e-16?std::sin(std::sqrt(t))/std::sqrt(t):1.-t/6.;
    double b=t>1.e-12?(1.-std::cos(std::sqrt(t)))/t:.5-t/24.;
    double r[9]={1.-b*(y*y+z*z),b*x*y-a*z,b*x*z+a*y,
                 b*x*y+a*z,1.-b*(x*x+z*z),b*y*z-a*x,
                 b*x*z-a*y,b*y*z+a*x,1.-b*(x*x+y*y)};
    for(int j=0;j<9;j++)out.a[j]=float(r[j]);
    out.t=v3(.04f*q[0],.04f*q[1],.04f*q[2]);
    return out;
}

struct Changed {
    double shift_mm=0.;
    int birth=0,attenuated=0;
    std::vector<float> camera;
    std::vector<Cam> poses;
    std::vector<Gaussian> g;
};

inline Changed commit(const RGBD& input,const std::vector<Gaussian>& base,
                      const std::vector<int>& owner,const std::vector<float>& twist,
                      const std::vector<float>& action){
    int frames=int(input.cam.size());
    ensure(owner.size()==base.size()&&twist.size()==input.cam.size()*6&&action.size()==input.cam.size()*384,
           "incompatible revision dimensions");
    for(int k=0;k<6;k++)ensure(twist[k]==0.f,"unfixed origin");
    for(float value:twist)ensure(std::isfinite(value),"bad camera update");
    Changed q;
    q.poses=input.cam;
    q.g=base;
    q.camera.resize(frames*16,0.f);
    std::vector<Cam> delta(frames);
    for(int t=0;t<frames;t++){
        const Cam& prior=input.cam[t];
        auto& next=q.poses[t];
        auto& d=delta[t];
        d=increment(twist.data()+6*t);
        next.t=rotate(d,prior.t)+d.t;
        q.shift_mm+=1000.*std::sqrt(dot(next.t-prior.t,next.t-prior.t))/frames;
        float* p=q.camera.data()+16*t;
        p[3]=next.t.x;p[7]=next.t.y;p[11]=next.t.z;p[15]=1.f;
        for(int c=0;c<3;c++){
            float3 col=rotate(d,v3(prior.a[c],prior.a[c+3],prior.a[c+6]));
            next.a[c]=p[c]=col.x;next.a[3+c]=p[4+c]=col.y;next.a[6+c]=p[8+c]=col.z;
        }
    }
    for(size_t j=0;j<base.size();j++){
        int k=owner[j];
        ensure(k>=0&&k<frames*384,"invalid origin");
        const auto& d=delta[k/384];
        Gaussian& v=q.g[j];
        v.p=rotate(d,v.p)+d.t;
        v.n=rotate(d,v.n);
        if(k%2){
            v.alpha=.8f*(.25f+action[k]);
            if(v.alpha>0.f)q.birth++;
        }else{
            v.alpha*=1.f-action[k];
            if(action[k]>0.f)q.attenuated++;
        }
        ensure(v.alpha>=0.f&&v.alpha<=1.f&&std::abs(dot(v.n,v.n)-1.f)<1.e-4f,"invalid committed peak or normal");
    }
    return q;
}
} // namespace sg::revision
