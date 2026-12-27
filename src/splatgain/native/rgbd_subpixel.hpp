#pragma once
#include "rgbd_matches.hpp"
#include <cmath>

namespace sgr::patches {
using V2=cv::Vec2d;
inline V2 xy(const Vec& X){
    return {525.*X[0]/X[2]+319.5,525.*X[1]/X[2]+239.5};
}
inline Vec xyz(V2 u,double depth){
    return {(u[0]-319.5)*depth/525.,(u[1]-239.5)*depth/525.,depth};
}

struct Config {
    double left=.5,scale=1.;
    bool brightness=true;
    int half=4;
};
inline Config config(const std::string& method){
    if(method=="symmetric"||method=="off")return {};
    if(method=="forward")return {0.,1.,true,4};
    if(method=="absolute")return {.5,1.,false,4};
    if(method=="partial")return {.5,.5,true,4};
    if(method=="reverse")return {.5,-1.,true,4};
    if(method=="wide")return {.5,1.,true,6};
    throw std::runtime_error("unknown feature alignment");
}

// Evaluate bilinear brightness and both derivatives in native camera pixels.
struct Sample {double c,u,v;};
inline Sample pixel(const unsigned char* row,size_t step,double a,double b){
    double f=row[0],g=row[1],h=row[step],k=row[step+1];
    double l=f+a*(g-f),m=h+a*(k-h);
    return {l+b*(m-l),(1.-b)*(g-f)+b*(k-h),m-l};
}

struct Model {
    double xx=0.,xy=0.,yy=0.,xr=0.,yr=0.,rr=0.;
};
inline bool moment(const cv::Mat& A,const cv::Mat& B,V2 u,V2 v,V2 shift,const Config& cfg,Model& H){
    V2 p=u-cfg.left*shift,q=v+(1.-cfg.left)*shift;
    int xa=int(std::floor(p[0])),ya=int(std::floor(p[1]));
    int xb=int(std::floor(q[0])),yb=int(std::floor(q[1]));
    int r=cfg.half;
    if(std::min({xa,ya,xb,yb})<r||std::max(xa,xb)+r+1>=A.cols||std::max(ya,yb)+r+1>=A.rows)return false;
    double a=p[0]-xa,b=p[1]-ya,c=q[0]-xb,d=q[1]-yb;
    double sum_x=0.,sum_y=0.,sum_r=0.;
    for(int j=-r;j<=r;j++){
        const auto* U=A.ptr<unsigned char>(ya+j)+xa;
        const auto* V=B.ptr<unsigned char>(yb+j)+xb;
        for(int i=-r;i<=r;i++){
            Sample l=pixel(U+i,A.step,a,b),h=pixel(V+i,B.step,c,d);
            double x=cfg.left*l.u+(1.-cfg.left)*h.u;
            double y=cfg.left*l.v+(1.-cfg.left)*h.v;
            double t=l.c-h.c;
            H.xx+=x*x;H.xy+=x*y;H.yy+=y*y;
            H.xr+=x*t;H.yr+=y*t;H.rr+=t*t;
            sum_x+=x;sum_y+=y;sum_r+=t;
        }
    }
    if(cfg.brightness){
        double n=(2*r+1)*(2*r+1);
        H.xx-=sum_x*sum_x/n;H.xy-=sum_x*sum_y/n;H.yy-=sum_y*sum_y/n;
        H.xr-=sum_x*sum_r/n;H.yr-=sum_y*sum_r/n;H.rr-=sum_r*sum_r/n;
    }
    return std::isfinite(H.rr);
}

inline bool refine(const cv::Mat& left,const cv::Mat& right,Correspondence& obs,const Config& cfg){
    V2 u=xy(obs.a),v=xy(obs.b),shift(0.,0.);
    Model H;
    if(!moment(left,right,u,v,shift,cfg,H))return false;
    int n=(cfg.half*2+1)*(cfg.half*2+1);
    const double first=H.rr;
    for(int k=0;k<4;++k){
        double a=H.xx,b=H.xy,c=H.yy,det=a*c-b*b;
        if(det<(a+c)*n*2.||det<=0.)return false;
        V2 d((c*H.xr-b*H.yr)/det,(a*H.yr-b*H.xr)/det);
        double size=d.dot(d);
        if(size<1.e-6)break;
        if(size>1.)d/=std::sqrt(size);
        V2 next=shift+d;
        if(next.dot(next)>9.)return false;
        Model trial;
        if(!moment(left,right,u,v,next,cfg,trial))return false;
        if(trial.rr>=H.rr)break;
        shift=next;H=trial;
    }
    if(H.rr>=.98*first||H.rr>n*22.*22.||shift.dot(shift)<1.e-6)return false;
    shift*=cfg.scale;
    obs.a=xyz(u-cfg.left*shift,obs.a[2]);
    obs.b=xyz(v+(1.-cfg.left)*shift,obs.b[2]);
    return true;
}
} // namespace sgr::patches
