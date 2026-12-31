// Double precision z buffer for a fixed triangle mesh. No colours or observations are inputs.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
struct Point { double x,y,z; };
constexpr double near_z=.05;

Point project(const Point& a,const double* k){
    return {k[0]*a.x/a.z+k[2],k[1]*a.y/a.z+k[3],1./a.z};
}

Point clip(const Point& a,const Point& b){
    const double u=(near_z-a.z)/(b.z-a.z);
    return {a.x+u*(b.x-a.x),a.y+u*(b.y-a.y),near_z};
}

void raster(Point p,Point q,Point r,int w,int h,double* depth){
    const double x1=q.x-p.x,y1=q.y-p.y,x2=r.x-p.x,y2=r.y-p.y;
    const double det=x1*y2-x2*y1;
    if(std::abs(det)<1.e-14)return;
    const int xmin=static_cast<int>(std::clamp(std::ceil(std::min({p.x,q.x,r.x})),0.,double(w)));
    const int xmax=static_cast<int>(std::clamp(std::floor(std::max({p.x,q.x,r.x})),-1.,double(w-1)));
    const int ymin=static_cast<int>(std::clamp(std::ceil(std::min({p.y,q.y,r.y})),0.,double(h)));
    const int ymax=static_cast<int>(std::clamp(std::floor(std::max({p.y,q.y,r.y})),-1.,double(h-1)));
    for(int y=ymin;y<=ymax;y++){
        for(int x=xmin;x<=xmax;x++){
            const double u=((x-p.x)*y2-(y-p.y)*x2)/det;
            const double v=((y-p.y)*x1-(x-p.x)*y1)/det;
            if(u>=-1.e-11 && v>=-1.e-11 && u+v<=1.+1.e-11){
                const double inv=p.z+u*(q.z-p.z)+v*(r.z-p.z);
                double& current=depth[y*w+x];
                if(inv>current)current=inv;
            }
        }
    }
}
}

extern "C" int cast_depth(int vertices,int triangles,int h,int w,const double* xyz,const int* faces,
                           const double* T,const double* k,double* depth){
    if(vertices<3||triangles<1||h<=0||w<=0||w>8192||h>8192)return 1;
    std::vector<Point> p(vertices);
    for(int i=0;i<vertices;i++){
        const double* a=xyz+3*i;
        const auto row=[&](int j){const double* r=T+4*j;return r[0]*a[0]+r[1]*a[1]+r[2]*a[2]+r[3];};
        p[i]={row(0),row(1),row(2)};
        if(!std::isfinite(p[i].x+p[i].y+p[i].z))return 2;
    }
    std::fill(depth,depth+h*w,0.);
    for(int i=0;i<triangles;i++){
        const int* a=faces+3*i;
        if(std::min({a[0],a[1],a[2]})<0||std::max({a[0],a[1],a[2]})>=vertices)return 3;
        std::array<Point,4> poly{};
        int count=0;
        for(int j=0;j<3;j++){
            const Point& front=p[a[j]];
            const Point& back=p[a[(j+1)%3]];
            if(front.z>=near_z)poly[count++]=project(front,k);
            if((front.z>=near_z)!=(back.z>=near_z))poly[count++]=project(clip(front,back),k);
        }
        for(int j=1;j+1<count;j++)raster(poly[0],poly[j],poly[j+1],w,h,depth);
    }
    for(int i=0;i<h*w;i++)if(depth[i]>0.)depth[i]=1./depth[i];
    return 0;
}
