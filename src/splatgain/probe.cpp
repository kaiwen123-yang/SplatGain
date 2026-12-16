// Sparse screen-space probes. Depth and covariances follow tiled.py.
// One pass per view, evaluating only pixels requested by the selected regions.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>

namespace {
constexpr int W=160,H=120,B=8,D=12;
struct Ellipse {
    double x,y,z,a,b,c,aa,bb,cc,peak;
};
double qform(double x,double y,double a,double b,double c){
    return (c*x*x-2*b*x*y+a*y*y)/(a*c-b*b);
}
double density(double q,double peak){
    return q>64.?0.:-std::log1p(-peak*std::exp(-.5*std::max(0.,q)));
}
}

extern "C" int rayprobe(int n,int m,const float* points,const float* axes,const float* scales,
      const float* logits,const int32_t* groups,const int64_t* chosen,const double* K,
      const double* T,const double* depth,double* result){
    try {
        if(n<0 || m<0 || m>48*B) return 1;
        std::vector<Ellipse> e(n);
        for(int i=0;i<n;++i){
            auto& p=e[i];
            double X[3]={};
            for(int j=0;j<3;++j) for(int k=0;k<3;++k)
                X[j]+=T[4*k+j]*(points[3*i+k]-T[4*k+3]);
            p.z=X[2];
            if(!(p.z>.05)) continue;
            double u=K[0]*X[0]/p.z,v=K[4]*X[1]/p.z;
            p.x=u+K[2];p.y=v+K[5];
            p.a=p.c=.09/16.;p.b=0.;
            for(int l=0;l<3;++l){
                double r[3]={};
                for(int j=0;j<3;++j) for(int k=0;k<3;++k)
                    r[j]+=T[4*k+j]*axes[9*i+3*k+l];
                double scale=std::exp(double(scales[3*i+l]))/p.z;
                double dx=(K[0]*r[0]-u*r[2])*scale,dy=(K[4]*r[1]-v*r[2])*scale;
                p.a+=dx*dx; p.b+=dx*dy; p.c+=dy*dy;
                if(l==1){ p.aa=p.a-.09/16.;p.bb=p.b;p.cc=p.c-.09/16.; }
            }
            p.peak=1./(1.+std::exp(-double(logits[i])));
            if(!std::isfinite(p.a+p.b+p.c+p.x+p.y+p.z) || p.a*p.c<=p.b*p.b ||
                !(p.peak>=0 && p.peak<1.)) return 2;
        }
        int offset[5][2]={{0,0},{-1,0},{1,0},{0,-1},{0,1}};
        std::vector<int> first(W*H,-1),next(5*m,-1),step(H*(W+1),W);
        for(int k=0;k<m;++k){
            const auto i=chosen[k];
            if(i==-1) continue;
            if(i<0 || i>=n || groups[i]<0) return 3;
            const auto& p=e[i];
            if(!(p.z>.05) || p.x< -2 || p.x>W+1 || p.y< -2 || p.y>H+1) continue;
            for(int h=0;h<5;++h){
                int x=std::nearbyint(p.x)+offset[h][0],y=std::nearbyint(p.y)+offset[h][1];
                if(x<0 || x>=W || y<0 || y>=H) continue;
                int j=k*5+h,r=y*W+x;
                next[j]=first[r];first[r]=j;
                double* d=result+j*D;
                d[0]=p.z; d[1]=depth[r];
            }
        }
        for(int y=0;y<H;++y) for(int x=W-1;x>=0;--x)
            step[y*(W+1)+x]=(first[y*W+x]<0 ? step[y*(W+1)+x+1] : x);
        for(int i=0;i<n;++i){
            const auto& p=e[i];
            if(!(p.z>.05)) continue;
            const double wide=groups[i]>=0?.5625:0.;
            const double rx=8.*std::sqrt(p.a+wide*p.aa),ry=8.*std::sqrt(p.c+wide*p.cc);
            if(p.x+rx<0 || p.x-rx>W-1 || p.y+ry<0 || p.y-ry>H-1) continue;
            int l=std::ceil(std::max(0.,p.x-rx)),r=std::floor(std::min(double(W-1),p.x+rx));
            int top=std::ceil(std::max(0.,p.y-ry)),bottom=std::floor(std::min(double(H-1),p.y+ry));
            for(int y=top;y<=bottom;++y){
                const int* line=&step[y*(W+1)];
                for(int x=line[l];x<=r;x=line[x+1]){
                    double a=x-p.x,b=y-p.y;
                    double tau=density(qform(a,b,p.a,p.b,p.c),p.peak);
                    for(int j=first[y*W+x];j>=0;j=next[j]){
                        int64_t k=chosen[j/5];
                        double* d=result+D*j;
                        if(i==k) d[2]=tau;
                        if(p.z<d[0] || (p.z==d[0] && i<k)) d[3]+=tau;
                        bool front=p.z<d[1]-.10,through=p.z<=d[1]+.10;
                        if(front) d[4]+=tau;
                        if(through) d[5]+=tau;
                        d[6]+=tau;
                        if(groups[i]!=groups[k]) continue;
                        double plus=density(qform(a,b,p.a+.5625*p.aa,p.b+.5625*p.bb,p.c+.5625*p.cc),p.peak)-tau;
                        double minus=density(qform(a,b,p.a-.36*p.aa,p.b-.36*p.bb,p.c-.36*p.cc),p.peak)-tau;
                        if(front){ d[7]+=plus; d[9]+=minus; }
                        if(through){ d[8]+=plus; d[10]+=minus; }
                        d[11]+=plus;
                    }
                }
            }
        }
    }catch(...){return 4;}
    return 0;
}
