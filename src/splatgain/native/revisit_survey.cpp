// Optical evidence at actual non-query sensor rays. Group 0: retained old, 1: revisable old, 2: new.
// Different projections for the teacher are passed explicitly by the caller, never inferred here.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "optical_budget.cpp"

namespace py=pybind11;
namespace {
using D=py::array_t<double,py::array::c_style>;
using I=py::array_t<int32_t,py::array::c_style>;
using B=py::array_t<uint8_t,py::array::c_style>;
using F=py::array_t<float,py::array::c_style>;
void ensure(bool ok){if(!ok)throw std::invalid_argument("invalid temporal optical data");}
void finite_data(const D& x){
    for(py::ssize_t k=0;k<x.size();k++)ensure(std::isfinite(x.data()[k]));
}
int inputs(const D& field,const D& poses,const D& calibration,const D& depth,int old,int jobs){
    ensure(field.ndim()==2&&field.shape(1)==9&&old>=1&&old<field.shape(0)&&field.shape(0)<=600000);
    ensure(poses.ndim()==3&&poses.shape(1)==4&&poses.shape(2)==4&&poses.shape(0)>=1&&poses.shape(0)<=64);
    ensure(depth.size()==poses.shape(0)*N&&calibration.size()==4&&jobs>=1&&jobs<=12);
    finite_data(field);finite_data(poses);finite_data(calibration);finite_data(depth);
    ensure(calibration.data()[0]>1.&&calibration.data()[1]>1.);
    for(py::ssize_t i=0;i<field.shape(0);i++){
        auto p=field.data()+9*i;
        ensure(p[6]>0.&&p[7]>0.&&p[8]>=0.&&p[8]<1.&&
               std::abs(p[3]*p[3]+p[4]*p[4]+p[5]*p[5]-1.)<1.e-5);
    }
    return int(poses.shape(0));
}
inline double coord(const double* camera,const double* point,int k){
    return camera[k]*(point[0]-camera[3])+camera[4+k]*(point[1]-camera[7])
         + camera[8+k]*(point[2]-camera[11]);
}
py::tuple screens(D field,D poses,D calibration,D depth,int old,int jobs){
    int m=inputs(field,poses,calibration,depth,old,jobs);
    I votes({old,m});
    B any(old);
    I evidence({old,2});
    auto q=votes.mutable_data();
    auto a=any.mutable_data();
    auto obs=evidence.mutable_data();
    const auto *T=poses.data(),*g=field.data(),*K=calibration.data(),*D0=depth.data();
    {
        py::gil_scoped_release unlock;
        #pragma omp parallel for schedule(static) num_threads(jobs)
        for(int i=0;i<old;i++){
            int clear=0,valid=0;
            const double* x=g+i*9;
            for(int k=0;k<m;k++){
                int j=i*m+k;
                q[j]=-1;
                const double *p=T+16*k;
                double z=coord(p,x,2);
                if(z<.3||z>8.)continue;
                double u=K[0]*coord(p,x,0)/z+K[2],v=K[1]*coord(p,x,1)/z+K[3];
                if(!(u>=.5&&v>=.5&&u<W-1.5&&v<H-1.5))continue;
                int px=int(std::nearbyint(u)),py=int(std::nearbyint(v));
                if(px<1||px>=W-1||py<1||py>=H-1)continue;
                const double* image=D0+k*N;
                double value=image[py*W+px];
                if(!(value>=.30&&value<=8.))continue;
                double band=std::min(.1,.025+.008*z*z);
                if(std::abs(value-z)<=band){valid++;continue;}
                if(value-z<=.1)continue;
                bool free=true;
                for(int y=py-1;y<=py+1;y++)for(int x0=px-1;x0<=px+1;x0++){
                    double d=image[y*W+x0];
                    free&=(d>=.30&&d<=8.&&d-z>.10);
                }
                if(free){
                    q[j]=k*192+16*(py/10)+px/10;
                    clear++;
                }
            }
            obs[2*i]=clear;obs[2*i+1]=valid;
            a[i]=uint8_t(clear>=2&&clear>2*valid);
            if(!a[i])std::fill(q+i*m,q+(i+1)*m,-1);
        }
    }
    return py::make_tuple(votes,any,evidence);
}

F trace(D field,D poses,D calibration,D depth,I emitter,B mask,I probe,int old,
        bool leave_self,int jobs){
    int m=inputs(field,poses,calibration,depth,old,jobs);
    int n=int(field.shape(0));
    ensure(probe.size()==depth.size()&&mask.size()==old&&emitter.size()==n-old);
    auto idx=probe.data(),src=emitter.data();
    int total=0;
    for(int i=0;i<m*N;i++){
        if(idx[i]==-1)continue;
        ensure(idx[i]==total++&&depth.data()[i]>=.30&&depth.data()[i]<=8.);
    }
    for(int i=0;i<n-old;i++)ensure(src[i]>=0&&src[i]<m);
    for(int i=0;i<old;i++)ensure(mask.data()[i]<2);
    ensure(total>0&&total<=m*4096);
    F optical({total,3,3});
    float* A=optical.mutable_data();
    std::fill(A,A+size_t(total)*9,0.f);
    const auto* d=depth.data();
    const auto* K=calibration.data();
    const auto* T=poses.data();
    const auto* g=field.data();
    const auto* pending=mask.data();
    int failed=0;
    {
        py::gil_scoped_release unlock;
        #pragma omp parallel for schedule(static) num_threads(jobs) reduction(+:failed)
        for(int j=0;j<m;j++){
            try{
                std::vector<int> columns[H];
                for(int v=0;v<H;v++)for(int u=0;u<W;u++)if(idx[j*N+v*W+u]>=0)
                    columns[v].push_back(u);
                for(int i=0;i<n;i++){
                    if(leave_self&&i>=old&&src[i-old]==j)continue;
                    int kind=i>=old?2:pending[i];
                    const auto p=project(g+9*i,T+16*j,K);
                    for(int y=p.first_y;y<=p.last_y;y++){
                        const auto& xs=columns[y];
                        auto k=std::lower_bound(xs.begin(),xs.end(),p.first_x);
                        for(;k!=xs.end()&&*k<=p.last_x;++k){
                            int r=j*N+y*W+*k;
                            double u=*k-p.x,v=y-p.y;
                            double e=.5*(p.xx*u*u+2.*p.xy*u*v+p.yy*v*v);
                            if(e>5.55||e<0.)continue;
                            double a=std::min(.999,p.a*std::exp(-e));
                            if(a<1./255.)continue;
                            double band=std::min(.1,.025+.008*d[r]*d[r]);
                            int bin=p.z<d[r]-band?0:p.z>d[r]+band?2:1;
                            A[idx[r]*9+3*kind+bin]+=float(-std::log1p(-a));
                        }
                    }
                }
            }catch(...){failed++;}
        }
    }
    ensure(!failed);
    return optical;
}
}
PYBIND11_MODULE(sg_revisit_survey,m){
    m.def("screens",&screens,py::arg("field").noconvert(),py::arg("poses").noconvert(),
          py::arg("K").noconvert(),py::arg("depth").noconvert(),py::arg("old"),py::arg("jobs"));
    m.def("trace",&trace,py::arg("field").noconvert(),py::arg("poses").noconvert(),
          py::arg("K").noconvert(),py::arg("depth").noconvert(),py::arg("emitter").noconvert(),
          py::arg("mask").noconvert(),py::arg("probe").noconvert(),py::arg("old"),
          py::arg("leave_self"),py::arg("jobs"));
}
