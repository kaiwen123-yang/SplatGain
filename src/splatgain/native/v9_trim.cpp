// Conditional ray support for the nine product Gauss-Hermite nodes of a tangent ellipse.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <omp.h>

namespace {
struct V {
    double x,y,z;
    V operator+(V v)const{return{x+v.x,y+v.y,z+v.z};}
    V operator*(double a)const{return{x*a,y*a,z*a};}
};
V rotate(const double *t,V x){
    return {t[0]*x.x+t[1]*x.y+t[2]*x.z,
            t[4]*x.x+t[5]*x.y+t[6]*x.z,
            t[8]*x.x+t[9]*x.y+t[10]*x.z};
}
constexpr double delta=1.7320508075688772935;
}

extern "C" int sg_tangent_support(int n,int count,int h,int w,int threads,
            const double *k,const double *poses,const uint16_t *depth,
            const uint8_t *labels,const float *g,int32_t *out){
    if(n<1||n>4096||count<1||count>10000000||h<3||w<3||h>480||w>640||
       k[0]<=0||k[1]<=0||threads<1||threads>16)return -1;
    for(int a=0;a<n;++a)if(labels[a]>1)return -2;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int i=0;i<count;++i){
        const float *p=g+14*i;
        if(p[10]<=0.f)continue;
        double r=p[3],x=p[4],y=p[5],z=p[6];
        V X={p[0],p[1],p[2]};
        V U=V{1.-2.*(y*y+z*z),2.*(x*y+r*z),2.*(x*z-r*y)}*(p[7]*delta);
        V W=V{2.*(x*y-r*z),1.-2.*(x*x+z*z),2.*(y*z+r*x)}*(p[8]*delta);
        for(int j=0;j<n;++j){
            const double *t=poses+j*12;
            V a=rotate(t,X)+V{t[3],t[7],t[11]};
            if(!(a.z>.1&&a.z<8.5))continue;
            V u=rotate(t,U),v=rotate(t,W);
            int *bin=out+((i*2+labels[j])*9)*3;
            const uint16_t *d=depth+j*h*w;
            for(int jx=-1;jx<=1;++jx)for(int jy=-1;jy<=1;++jy){
                V b=a+u*jx+v*jy;
                if(!(b.z>=.30&&b.z<=8.))continue;
                double px=b.x*k[0]/b.z+k[2],py=b.y*k[1]/b.z+k[3];
                if(!(px>=0.&&py>=0.&&px<=w-1&&py<=h-1))continue;
                int xx=int(px+.5),yy=int(py+.5);
                int m=yy*w+xx;
                int32_t *slot=bin+3*((jx+1)*3+jy+1);
                if(d[m]<1500||d[m]>40000)continue;
                double eps=std::min(.14,.030+.005*b.z*b.z);
                double value=d[m]/5000.-b.z;
                if(std::abs(value)<=eps)++slot[0];
                if(value<=std::max(.075,1.35*eps))continue;
                ++slot[1];
                if(xx==0||xx==w-1||yy==0||yy==h-1)continue;
                double need=(b.z+eps)*5000.;
                bool clear=true;
                for(int offset:{-1,1,-w,w}){
                    int other=d[m+offset];
                    clear&=other>=1500&&other<=40000&&other>need;
                }
                if(clear)++slot[2];
            }
        }
    }
    return 0;
}
