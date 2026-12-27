// Fixed, untruncated depth order. Intersect optical budgets over recently observed rays.
// This is a CPU calculation on map *inputs*, never on evaluation images.
#include <algorithm>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <cstdint>

namespace {
constexpr int W=160,H=120,N=W*H;
struct Ray {
    double gap=0.,fixed=0.,active=0.,ratio=1.,limit=0.;
};
struct Footprint {
    int first_x=0,last_x=-1,first_y=0,last_y=-1;
    double x=0.,y=0.,z=0.,xx=0.,xy=0.,yy=0.,a=0.;
};
inline Footprint project(const double *g,const double *t,const double *k){
    Footprint out;
    auto inverse=[&](const double* p,int i,bool center){
        return t[i]*(p[0]-(center?t[3]:0.))+t[4+i]*(p[1]-(center?t[7]:0.))
             + t[8+i]*(p[2]-(center?t[11]:0.));
    };
    const double z=inverse(g,2,true);
    if(!(z>.05 && z<=8. && g[8]>=1./255.))return out;
    double u=inverse(g,0,true)/z, v=inverse(g,1,true)/z;
    out.x=k[0]*u+k[2];out.y=k[1]*v+k[3];out.z=z;out.a=g[8];
    if(!std::isfinite(out.x+out.y))throw std::runtime_error("invalid projection");
    u=std::clamp(u,(-.15*W-k[2]-.5)/k[0],(1.15*W-k[2]-.5)/k[0]);
    v=std::clamp(v,(-.15*H-k[3]-.5)/k[1],(1.15*H-k[3]-.5)/k[1]);
    double c=inverse(g+3,2,false);
    double s=inverse(g+3,0,false)-u*c,b=inverse(g+3,1,false)-v*c;
    double p=g[6]*g[6],d=g[7]*g[7]-p;
    double xx=k[0]*k[0]*(p*(1.+u*u)+d*s*s)/(z*z)+.09/16.;
    double yy=k[1]*k[1]*(p*(1.+v*v)+d*b*b)/(z*z)+.09/16.;
    double xy=k[0]*k[1]*(p*u*v+d*s*b)/(z*z);
    double det=xx*yy-xy*xy;
    if(!(det>0.&&xx>0.&&yy>0.))throw std::runtime_error("non-positive footprint");
    double radius=std::sqrt(2.*std::log(out.a*255.));
    double rx=radius*std::sqrt(xx),ry=radius*std::sqrt(yy);
    if(out.x+rx<0||out.y+ry<0||out.x-rx>W-1||out.y-ry>H-1)return out;
    out.first_x=int(std::ceil(std::max(0.,out.x-rx)));
    out.last_x=int(std::floor(std::min(double(W-1),out.x+rx)));
    out.first_y=int(std::ceil(std::max(0.,out.y-ry)));
    out.last_y=int(std::floor(std::min(double(H-1),out.y+ry)));
    out.xx=yy/det;out.xy=xy/det;out.yy=xx/det;
    return out;
}

template<typename Fn>
inline void walk(const Footprint& p,const float* image,Fn use){
    for(int y=p.first_y;y<=p.last_y;y++)for(int x=p.first_x;x<=p.last_x;x++){
        int r=y*W+x;
        double z=image[r],gap=z-p.z;
        if(!(gap>.10&&z>=.3&&z<=8.))continue;
        double u=x-p.x,v=y-p.y;
        double e=.5*(p.xx*u*u+2.*p.xy*u*v+p.yy*v*v);
        if(e>5.55||e<0.)continue;
        double alpha=std::min(.999,p.a*std::exp(-e));
        if(alpha<1./255.)continue;
        use(r,gap,alpha);
    }
}
}

// Row layout: xyz, normal, radius, axial, alpha. Units are meters and unitless opacity.
extern "C" int optical_budget(const double* field,int n,const uint8_t *eligible,const double* pose,
                              const double* calibration,const float* depth,int views,double beta,
                              double eta,double* ratio,int64_t* counts){
    if(n<=0||n>2000000||views<=0||views>512||!(beta>0.&&beta<=1.&&eta>=0.&&eta<.10))return 1;
    try{
        std::fill(ratio,ratio+n,1.);
        std::fill(counts,counts+5,0);
        std::vector<Ray> rays(N);
        std::vector<int> active;
        for(int i=0;i<n;i++)if(eligible[i])active.push_back(i);
        if(active.empty())return 0;
        std::vector<Footprint> footprints(active.size());
        for(int j=0;j<views;j++){
            const double* camera=pose+16*j;
            const float* data=depth+N*j;
            std::fill(rays.begin(),rays.end(),Ray{});
            for(size_t k=0;k<active.size();k++){
                int i=active[k];
                auto p=project(field+9*i,camera,calibration);
                footprints[k]=p;
                walk(p,data,[&](int r,double gap,double a){
                    rays[r].gap=std::max(rays[r].gap,gap);
                    rays[r].active-=std::log1p(-a);
                });
            }
            for(int i=0;i<n;i++)if(!eligible[i]){
                auto p=project(field+9*i,camera,calibration);
                walk(p,data,[&](int r,double gap,double a){
                    if(!(rays[r].active>0.))return;
                    rays[r].gap=std::max(rays[r].gap,gap);
                    rays[r].fixed-=std::log1p(-a);
                });
            }
            for(auto& r:rays){
                if(!(r.active>0.))continue;
                counts[0]++;
                r.limit=std::log1p(beta*(.10-eta)/(r.gap-.10));
                if(r.limit<r.fixed)counts[1]++;
                if(r.limit>=r.fixed+r.active)counts[2]++;
                r.ratio=std::clamp((r.limit-r.fixed)/r.active,0.,1.);
            }
            for(size_t k=0;k<active.size();k++){
                int i=active[k];
                walk(footprints[k],data,[&](int r,double,double){
                    ratio[i]=std::min(ratio[i],rays[r].ratio);
                });
            }
            // A ray will only see smaller ratios after future intersections.
            for(auto& r:rays)r.active=0.;
            for(size_t k=0;k<active.size();k++){
                int i=active[k];
                const double alpha=field[9*i+8];
                if(!(alpha>0.))continue;
                double fraction=std::floor(alpha*255.*ratio[i]+1.e-10)/(alpha*255.);
                walk(footprints[k],data,[&](int r,double,double a){
                    if(fraction*a>=1./255.)rays[r].active-=std::log1p(-fraction*a);
                });
            }
            for(const auto& r:rays)if(r.limit>0.){
                if(r.fixed<=r.limit && r.fixed+r.active>r.limit+1.e-8)counts[3]++;
                if(r.fixed+r.active>r.limit+1.e-8)counts[4]++;
            }
        }
        return 0;
    }catch(...){return 2;}
}
