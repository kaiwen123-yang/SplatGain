// Unsigned point-to-triangle distances in metres. The tree and every test use double precision.
#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {
using Vec=std::array<double,3>;
double square(double a){return a*a;}
double dot(const Vec& a,const Vec& b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
double length(const Vec& a){return dot(a,a);}
Vec sub(const Vec& a,const Vec& b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
Vec scaled(const Vec& a,double s){return {a[0]*s,a[1]*s,a[2]*s};}
Vec cross(const Vec& a,const Vec& b){
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
Vec fetch(const double* p,int i){return {p[3*i],p[3*i+1],p[3*i+2]};}

double edge(const Vec& p,const Vec& a,const Vec& b){
    Vec e=sub(b,a),v=sub(p,a);
    double s=std::clamp(dot(e,v)/std::max(length(e),1.e-30),0.,1.);
    return length(sub(v,scaled(e,s)));
}

struct Face {
    Vec a,b,c,mid;
    Face(Vec x,Vec y,Vec z):a(x),b(y),c(z){
        for(int i=0;i<3;i++)mid[i]=(a[i]+b[i]+c[i])/3.;
    }
    double distance2(const Vec& p)const{
        const auto u=sub(b,a),v=sub(c,a),w=sub(p,a),n=cross(u,v);
        const double n2=length(n);
        if(n2>1.e-25){
            const double s=dot(cross(w,v),n),t=dot(cross(u,w),n);
            if(s>=0. && t>=0. && s+t<=n2)return square(dot(w,n))/n2;
        }
        return std::min({edge(p,a,b),edge(p,b,c),edge(p,c,a)});
    }
};

struct Box {
    Vec lo{},hi{};
    int first=0,end=0,left=-1,right=-1;
    double gap2(const Vec& p)const{
        double val=0.;
        for(int i=0;i<3;i++)val+=square(std::max({lo[i]-p[i],0.,p[i]-hi[i]}));
        return val;
    }
};

struct Tree {
    std::vector<Face> faces;
    std::vector<Box> nodes;
    int build(int a,int b){
        int id=int(nodes.size());
        nodes.emplace_back();
        Box bin{};
        bin.lo=bin.hi=faces[a].a;
        Vec low=faces[a].mid,high=low;
        for(int j=a;j<b;j++){
            const Face& q=faces[j];
            for(int k=0;k<3;k++){
                low[k]=std::min(low[k],q.mid[k]);high[k]=std::max(high[k],q.mid[k]);
                bin.lo[k]=std::min({bin.lo[k],q.a[k],q.b[k],q.c[k]});
                bin.hi[k]=std::max({bin.hi[k],q.a[k],q.b[k],q.c[k]});
            }
        }
        if(b-a>6){
            auto ext=sub(high,low);
            int axis=int(std::max_element(ext.begin(),ext.end())-ext.begin()),m=(a+b)/2;
            std::nth_element(faces.begin()+a,faces.begin()+m,faces.begin()+b,
                [axis](const Face& x,const Face& y){return x.mid[axis]<y.mid[axis];});
            bin.left=build(a,m);
            bin.right=build(m,b);
        }else{
            bin.first=a;bin.end=b;
        }
        nodes[id]=bin;
        return id;
    }
    double nearest(int i,const Vec& p,double best)const{
        const Box& bin=nodes[i];
        if(bin.left<0){
            for(int j=bin.first;j<bin.end;j++)best=std::min(best,faces[j].distance2(p));
            return best;
        }
        int a=bin.left,b=bin.right;
        double lo=nodes[a].gap2(p),hi=nodes[b].gap2(p);
        if(lo>hi){std::swap(lo,hi);std::swap(a,b);}
        if(lo<best)best=nearest(a,p,best);
        if(hi<best)best=nearest(b,p,best);
        return best;
    }
};
}

extern "C" int to_surface(int n,int m,int q,const double* xyz,const int* id,
                           const double* query,double* out,int workers){
    if(n<3||m<1||q<1||workers<1||workers>16)return 1;
    Tree data;
    data.faces.reserve(m);
    for(int j=0;j<m;j++){
        const int* e=id+3*j;
        if(std::min({e[0],e[1],e[2]})<0||std::max({e[0],e[1],e[2]})>=n)return 2;
        data.faces.emplace_back(fetch(xyz,e[0]),fetch(xyz,e[1]),fetch(xyz,e[2]));
    }
    data.build(0,m);
    #pragma omp parallel for num_threads(workers) schedule(dynamic,512)
    for(int i=0;i<q;i++){
        out[i]=std::sqrt(data.nearest(0,fetch(query,i),std::numeric_limits<double>::infinity()));
    }
    return 0;
}
