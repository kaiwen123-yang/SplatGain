// CPU assembly of the shared-range Schur complement from the two registered clocks.
// One source camera owns a local block. No atomics or shared floating reductions.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <cstdint>
#include <omp.h>

namespace {
constexpr int K=6, D=6*K, pitch=40;
struct V {
    double x,y,z;
    V operator+(V v)const{return {x+v.x,y+v.y,z+v.z};}
    V operator-(V v)const{return {x-v.x,y-v.y,z-v.z};}
    V operator*(double q)const{return {x*q,y*q,z*q};}
    double dot(V v)const{return x*v.x+y*v.y+z*v.z;}
    V cross(V v)const{return {y*v.z-z*v.y,z*v.x-x*v.z,x*v.y-y*v.x};}
};
struct Pose {
    const double *q;
    V rotate(V v)const{
        return {q[0]*v.x+q[1]*v.y+q[2]*v.z,
                q[4]*v.x+q[5]*v.y+q[6]*v.z,
                q[8]*v.x+q[9]*v.y+q[10]*v.z};
    }
    V centre()const{return {q[3],q[7],q[11]};}
    V local(V x)const{
        V v=x-centre();
        return {q[0]*v.x+q[4]*v.y+q[8]*v.z,
                q[1]*v.x+q[5]*v.y+q[9]*v.z,
                q[2]*v.x+q[6]*v.y+q[10]*v.z};
    }
};

struct Reading{ double val,width; V derivative; };
struct Camera {
    int w,h;
    const double *k;
    bool read(const float *p,V v,Reading &q)const{
        if(v.z<=.25)return false;
        double x=k[0]*v.x/v.z+k[2],y=k[1]*v.y/v.z+k[3];
        if(!(x>=0.&&y>=0.&&x<w-1.&&y<h-1.))return false;
        // Match the subpixel guard in the reference gather exactly.
        x=std::min(x,w-1.001); y=std::min(y,h-1.001);
        int i=int(x),j=int(y);
        p+=j*w+i;
        double a=x-i,b=y-j,A=p[0],B=p[1],C=p[w],E=p[w+1];
        double l=A+b*(C-A),r=B+b*(E-B);
        q.val=l+a*(r-l);
        q.width=std::max({A,B,C,E})-std::min({A,B,C,E});
        double dx=k[0]*(r-l)/v.z,dy=k[1]*((1.-a)*(C-A)+a*(E-B))/v.z;
        q.derivative={dx,dy,-(dx*v.x+dy*v.y)/v.z};
        return true;
    }
};
struct alignas(64) Normal{
    double H[D][pitch]={}, pixels[5]={};
    void row(int j,V a,V x,double b,double r,double w,double *u,double &d,int type){
        if(w==0.)return;
        V rot=x.cross(a);
        double q[6]={.03*a.x,.03*a.y,.03*a.z,.015*rot.x,.015*rot.y,.015*rot.z};
        int k=6*j;
        pixels[type]+=1.;
        pixels[2]+=w*r*r; pixels[3]+=w; pixels[4]+=w*b*b;
        for(int s=0;s<6;++s){
            double h=w*q[s];
            for(int l=0;l<6;++l)H[k+s][k+l]+=h*q[l];
            H[k+s][D]+=h*r;
            u[k+s]+=h*b;
        }
        d+=w*b*b;
        u[D]+=w*b*r;
    }
    void remove(double *u,double d){
        for(int a=0;a<D;++a){
            if(u[a]==0.)continue;
            double k=u[a]/d;
            #pragma omp simd
            for(int b=0;b<pitch;++b)H[a][b]-=k*u[b];
        }
    }
};

inline double noise(double d){return .012+.0025*d*d;}

void assemble(Camera camera,int i,int stride,int phase,const double *poses,const double *range,
       const int *edges,const float *z,const float *gray,double geom,double photo,Normal &result){
    Pose source{poses+i*16},sensor{range+i*16};
    const int size=camera.w*camera.h;
    const double *k=camera.k;
    for(int y=(phase/stride)%stride;y<camera.h;y+=stride){
        for(int x=phase%stride;x<camera.w;x+=stride){
            double d=z[size*i+y*camera.w+x];
            if(d<.3||d>8.)continue;
            V axis=sensor.rotate({(x-k[2])/k[0],(y-k[3])/k[1],1.});
            V X=sensor.centre()+axis*d;
            Reading sourceRGB{};
            bool visible=photo>0.&&camera.read(gray+i*size,source.local(X),sourceRGB);
            V colourAxis=source.rotate(sourceRGB.derivative);
            double dz=noise(d),den=1.;
            alignas(64) double u[pitch]={};
            for(int j=0;j<K;++j){
                int other=edges[K*i+j];
                Pose target{range+other*16};
                V Y=target.local(X);
                Reading measure;
                if(!camera.read(z+size*other,Y,measure))continue;
                double a=measure.val,error=Y.z-a;
                if(a<.3||a>8.||measure.width>=.05+.016*a||std::abs(error)>=.095+.018*a*a)continue;
                V normal=V{0.,0.,1.}-measure.derivative;
                double sd=noise(a);
                double scale=std::sqrt(sd*sd+.000009*normal.dot(normal));
                V g=target.rotate(normal)*(1./scale);
                double r=error/scale;
                result.row(j,g,X,g.dot(axis)*dz,r,geom/(1.+.25*r*r),u,den,0);
                if(!visible)continue;
                Pose rgb{poses+other*16};
                Reading value;
                if(!camera.read(gray+other*size,rgb.local(X),value))continue;
                V colour=rgb.rotate(value.derivative);
                double c=(value.val-sourceRGB.val)/.065;
                double w=photo/((1.+.25*c*c)*(1.+.16*r*r));
                result.row(j,colour*(1./.065),X,(colour-colourAxis).dot(axis)*dz/.065,c,w,u,den,1);
            }
            result.remove(u,den);
        }
    }
}

extern "C" int sg_warp(int n,int w,int h,int threads,const double *k,const double *M,
                  const float *z,const uint8_t *rgb,uint8_t *out){
    if(n<1||n>1024||w<4||h<4||w>640||h>480||threads<1||threads>16)return -1;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int i=0;i<n;++i){
        Pose local{M+16*i};
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            const int pixel=(i*h+y)*w+x;
            double d=z[pixel];
            if(!(d>=.3&&d<=8.))continue;
            V p=local.centre()+local.rotate({(x-k[2])*d/k[0],(y-k[3])*d/k[1],d});
            if(p.z<=.25)continue;
            double u=p.x*k[0]/p.z+k[2],v=p.y*k[1]/p.z+k[3];
            if(!(u>=0.&&u<=w-1&&v>=0.&&v<=h-1))continue;
            int a=std::min(int(u),w-2),b=std::min(int(v),h-2);
            double l=u-a,r=v-b;
            const uint8_t *p0=rgb+((i*h+b)*w+a)*3;
            for(int c=0;c<3;++c){
                double x0=p0[c]+l*(double(p0[c+3])-p0[c]);
                double x1=p0[c+3*w]+l*(double(p0[c+3+3*w])-p0[c+3*w]);
                out[pixel*3+c]=uint8_t(std::nearbyint(x0+r*(x1-x0)));
            }
        }
    }
    return 0;
}
}

extern "C" int sg_pose(int n,int w,int h,int stride,int phase,int threads,
                       const double *k,const double *pose,const double *range,
                       const int *edges,const float *z,const float *gray,
                       double geom,double photo,double *H,double *gradient,double *summary){
    if(n<=6||n>1024||w<4||h<4||w>640||h>480||threads<1||threads>16||
       stride<1||phase<0||geom<0.||photo<0.)return -1;
    for(int j=0;j<n*K;++j)if(edges[j]<0||edges[j]>=n||edges[j]==j/K)return -2;
    std::vector<Normal> items(n);
    Camera camera{w,h,k};
    #pragma omp parallel for schedule(dynamic,1) num_threads(threads)
    for(int i=0;i<n;++i)assemble(camera,i,stride,phase,pose,range,edges,z,gray,geom,photo,items[i]);
    int N=6*n;
    for(int i=0;i<n;++i){
        const Normal &m=items[i];
        for(int j=0;j<5;++j)summary[j]+=m.pixels[j];
        for(int a=0;a<D;++a){
            int p=6*i+a%6,q=6*edges[i*K+a/6]+a%6;
            gradient[p]+=m.H[a][D];
            gradient[q]-=m.H[a][D];
            for(int b=0;b<D;++b){
                int r=6*i+b%6,s=6*edges[i*K+b/6]+b%6;
                double h=m.H[a][b];
                H[p*N+r]+=h;H[q*N+s]+=h;
                H[p*N+s]-=h;H[q*N+r]-=h;
            }
        }
    }
    return 0;
}
