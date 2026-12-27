// A CPU raster of fixed projected footprints, partitioned by range and source tile.
// Return log survival of the three OLD and three NEW alternatives in front of
// and inside the measured range band. Do not discard occluded alternatives.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
namespace {
constexpr int W=160,H=120,PIX=W*H,TILES=192;
using std::size_t;
using D=py::array_t<double,py::array::c_style>;
using I=py::array_t<int32_t,py::array::c_style>;
struct Segment { int32_t ray,block; std::array<double,12> tau{}; };
struct Hit { int32_t group; int family; double alpha; };
struct Rows { std::vector<Segment> entries; int64_t visible=0; };

void require(bool ok,const char* message){
    if(!ok)throw std::invalid_argument(message);
}
void matrix(const py::array& x,int n,int m){
    require(x.ndim()==2&&x.shape(0)==n&&x.shape(1)==m,"bad table shape");
}
void check(const D& x){
    for(py::ssize_t j=0;j<x.size();j++)
        require(std::isfinite(x.data()[j]),"nonfinite inputs");
}

inline double dot(const double* pose,int d,double x,double y,double z){
    return pose[d]*x+pose[4+d]*y+pose[8+d]*z;
}

py::tuple raster(D field,I index,D poses,D K,D depth,I probes,I neighbours,
                 int groups,int workers,double width){
    require(poses.ndim()==3&&poses.shape(1)==4&&poses.shape(2)==4&&poses.shape(0)>1&&poses.shape(0)<=512,
            "invalid cameras");
    const int views=static_cast<int>(poses.shape(0));
    require(field.ndim()==2&&field.shape(0)>0&&field.shape(0)<=2000000,"invalid field");
    const int n=static_cast<int>(field.shape(0));
    matrix(field,n,8);matrix(K,3,3);matrix(probes,views,PIX);matrix(depth,views,PIX);
    require(index.ndim()==1&&index.shape(0)==n,"invalid ownership");
    require(neighbours.ndim()==2&&neighbours.shape(0)==views&&neighbours.shape(1)>0
              &&neighbours.shape(1)<=16,"bad witness list");
    const int count=static_cast<int>(neighbours.shape(1));
    require(workers>0&&workers<=16&&groups>0&&groups<=count&&count%groups==0&&width>0.&&width<=5.,
            "invalid sampling specification");
    check(field);check(poses);check(K);check(depth);
    const double fx=K.data()[0],fy=K.data()[4],cx=K.data()[2],cy=K.data()[5];
    require(fx>1.&&fy>1.&&fx<1.e4&&fy<1.e4,"invalid optical centre");
    std::vector<std::vector<int>> by_camera(views);
    const int* owner=index.data();
    const double* G=field.data();
    const double* T=poses.data();
    const double* D0=depth.data();
    const int* idx=probes.data();
    const int* near=neighbours.data();
    for(int i=0;i<n;++i){
        const double* g=G+8*i;
        require(owner[i]>=0&&owner[i]<views*TILES*2&&g[6]>0.&&g[6]<=20.&&g[7]>=0.&&g[7]<1.,
                "invalid Gaussian or source address");
        require(std::abs(g[3]*g[3]+g[4]*g[4]+g[5]*g[5]-1.)<1.e-4,"invalid normal");
        by_camera[owner[i]/(2*TILES)].push_back(i);
    }
    std::vector<int> starts(views+1);
    int valid=0;
    for(int t=0;t<views;t++){
        starts[t]=valid;
        std::array<bool,512> seen{};
        for(int r=0;r<count;r++){
            int s=near[t*count+r];
            require(s>=0&&s<views&&s!=t&&!seen[s],"self or repeated witness");
            seen[s]=true;
        }
        for(int i=t*PIX;i<(t+1)*PIX;i++){
            if(idx[i]==-1)continue;
            require(idx[i]==valid&&D0[i]>=.3&&D0[i]<=8.,"probes must be consecutive valid depths");
            valid++;
        }
        require(valid-starts[t]<=4096,"too many samples in one image");
    }
    starts[views]=valid;
    std::vector<Rows> results(views);
    {
        py::gil_scoped_release unlock;
        #pragma omp parallel for schedule(dynamic) num_threads(workers)
        for(int t=0;t<views;++t){
            const double* p=T+16*t;
            auto& frame=results[t];
            std::vector<std::vector<Hit>> hits((starts[t+1]-starts[t])*groups);
            for(int j=0;j<count;++j){
                int source=near[t*count+j];
                for(int i:by_camera[source]){
                    const double* g=G+8*i;
                    double X=g[0]-p[3],Y=g[1]-p[7],Z=g[2]-p[11];
                    double z=dot(p,2,X,Y,Z);
                    if(z<=.05||z>9.)continue;
                    double u=dot(p,0,X,Y,Z)/z,v=dot(p,1,X,Y,Z)/z;
                    const double a=fx*u+cx,b=fy*v+cy;
                    u=std::clamp(u,(-.15*W-cx-.5)/fx,(1.15*W-cx-.5)/fx);
                    v=std::clamp(v,(-.15*H-cy-.5)/fy,(1.15*H-cy-.5)/fy);
                    double nz=dot(p,2,g[3],g[4],g[5]);
                    double rx=dot(p,0,g[3],g[4],g[5])-u*nz;
                    double ry=dot(p,1,g[3],g[4],g[5])-v*nz;
                    double sx=fx*g[6]/z,sy=fy*g[6]/z;
                    double xx=sx*sx*(1.+u*u-.96*rx*rx)+.09/16.;
                    double xy=sx*sy*(u*v-.96*rx*ry);
                    double yy=sy*sy*(1.+v*v-.96*ry*ry)+.09/16.;
                    double det=xx*yy-xy*xy;
                    if(!(det>1.e-12&&xx>0.&&yy>0.))continue;
                    const bool birth=owner[i]%2;
                    double max_peak=birth?.8:g[7];
                    if(max_peak<1./255.)continue;
                    double radius2=2.*std::log(max_peak*255.);
                    double dx=std::sqrt(radius2*xx),dy=std::sqrt(radius2*yy);
                    if(a+dx<0.||b+dy<0.||a-dx>W-1.||b-dy>H-1.)continue;
                    int lo=static_cast<int>(std::ceil(std::max(0.,a-dx)));
                    int hi=static_cast<int>(std::floor(std::min(W-1.,a+dx)));
                    int top=static_cast<int>(std::ceil(std::max(0.,b-dy)));
                    int bottom=static_cast<int>(std::floor(std::min(H-1.,b+dy)));
                    for(int y=top;y<=bottom;++y)for(int x=lo;x<=hi;++x){
                        int k=t*PIX+y*W+x;
                        if(idx[k]<0)continue;
                        double d=D0[k],band=std::min(.1,width*(.025+.008*d*d));
                        if(z>d+band)continue;
                        const double ex=x-a,ey=y-b;
                        double rho=.5*(yy*ex*ex+xx*ey*ey-2.*xy*ex*ey)/det;
                        if(rho>5.55||rho<0.)continue;
                        double alpha=max_peak*std::exp(-rho);
                        if(alpha<1./255.)continue;
                        int ray=(idx[k]-starts[t])*groups+j%groups;
                        int part=(z<d-band?0:6)+(birth?3:0);
                        hits[ray].push_back({owner[i]/2,part,alpha});
                        ++frame.visible;
                    }
                }
            }
            for(int r=0;r<int(hits.size());++r){
                auto& h=hits[r];
                std::stable_sort(h.begin(),h.end(),[](const Hit& a,const Hit& b){return a.group<b.group;});
                int last=-1;
                for(auto& q:h){
                    if(last!=q.group){
                        frame.entries.push_back({starts[t]*groups+r,q.group,{}});
                        last=q.group;
                    }
                    auto& tau=frame.entries.back().tau;
                    const double old[3]={1.,.55,.1},fresh[3]={0.,.25,1.};
                    const double* steps=(q.family%6)?fresh:old;
                    for(int j=0;j<3;j++){
                        double a=std::min(.999,q.alpha*steps[j]);
                        if(a>=1./255.)tau[q.family+j]-=std::log1p(-a);
                    }
                }
            }
        }
    }
    int64_t rows=0,seen=0;
    for(const auto& q:results){rows+=q.entries.size();seen+=q.visible;}
    require(rows<50000000,"ray table too large");
    I rays(rows),blocks(rows);
    py::array_t<float> tau({py::ssize_t(rows),py::ssize_t(2),py::ssize_t(2),py::ssize_t(3)});
    int64_t at=0;
    for(const auto& q:results)for(const auto& item:q.entries){
        rays.mutable_data()[at]=item.ray;
        blocks.mutable_data()[at]=item.block;
        std::copy(item.tau.begin(),item.tau.end(),tau.mutable_data()+at*12);
        at++;
    }
    return py::make_tuple(rays,blocks,tau,seen);
}
}
PYBIND11_MODULE(sg_ray_support,m){
    m.def("raster",&raster,py::arg("field").noconvert(),py::arg("index").noconvert(),
          py::arg("poses").noconvert(),py::arg("K").noconvert(),py::arg("depth").noconvert(),
          py::arg("probes").noconvert(),py::arg("neighbours").noconvert(),
          py::arg("groups"),py::arg("workers"),py::arg("width"));
}
