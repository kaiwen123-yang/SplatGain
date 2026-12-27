// Edge-wise normal equations after profiling independent range errors.
// Contains no ground-truth camera or image-loader code.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace py=pybind11;
namespace {
using D=py::array_t<double,py::array::c_style>;
using I=py::array_t<int64_t,py::array::c_style>;

inline double dot(const double a[3],const double b[3]){
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
inline void point(const double *x,const double *T,double *p,double *u,double sigma){
    for(int j=0;j<3;j++){
        const double* row=T+4*j;
        const double v=dot(row,x);
        p[j]=v+row[3];u[j]=sigma*v/x[2];
    }
}
inline void jacobian(double J[3][12],const double p[3],int start,double s){
    for(int i=0;i<3;i++){
        J[i][start+i]=s;
        J[i][start+3+(i+1)%3]=s*p[(i+2)%3];
        J[i][start+3+(i+2)%3]=-s*p[(i+1)%3];
    }
}
void check(bool p){if(!p)throw std::invalid_argument("unusable point-to-point graph");}

D build(D poses,I edge,I offsets,D left,D right,bool range,int threads){
    check(poses.ndim()==3&&poses.shape(1)==4&&poses.shape(2)==4&&poses.shape(0)>=2);
    check(edge.ndim()==2&&edge.shape(1)==2&&edge.shape(0)>0);
    const int n=int(edge.shape(0));
    check(offsets.ndim()==1&&offsets.size()==n+1&&offsets.data()[0]==0);
    check(left.ndim()==2&&right.ndim()==2&&left.shape(1)==3&&right.shape(1)==3&&
          left.shape(0)==right.shape(0)&&left.shape(0)==offsets.data()[n]);
    check(threads>0&&threads<=12);
    const auto* interval=offsets.data();
    const auto* pair=edge.data();
    for(int i=0;i<n;i++){
        check(pair[2*i]>=0&&pair[2*i]<pair[2*i+1]&&pair[2*i+1]<poses.shape(0));
        check(interval[i+1]>interval[i]);
    }
    for(auto ptr:{&poses,&left,&right}){
        for(py::ssize_t i=0;i<ptr->size();i++)check(std::isfinite(ptr->data()[i]));
    }
    for(py::ssize_t i=0;i<left.shape(0);i++){
        check(left.data()[3*i+2]>0.&&right.data()[3*i+2]>0.);
    }
    D result({n,13,13});
    double* answer=result.mutable_data();
    const double *T=poses.data(),*X=left.data(),*Y=right.data();
    {
        py::gil_scoped_release unlocked;
        #pragma omp parallel for schedule(static) num_threads(threads)
        for(int g=0;g<n;g++){
            double A[13][13]={};
            for(int64_t k=interval[g];k<interval[g+1];k++){
                const double *a=X+3*k,*b=Y+3*k;
                double p[3],q[3],u[3],v[3];
                double sx=.0015+.0015*a[2],sy=.0015+.0015*b[2];
                double sig2=sx*sx+sy*sy;
                const double da=range?.008+.0025*a[2]*a[2]:0.;
                const double db=range?.008+.0025*b[2]*b[2]:0.;
                point(a,T+16*pair[2*g],p,u,da);
                point(b,T+16*pair[2*g+1],q,v,db);
                double xx=sig2+dot(u,u),xy=dot(u,v),yy=sig2+dot(v,v);
                double inv=1./(xx*yy-xy*xy);
                double W[3][3];
                for(int i=0;i<3;i++)for(int j=0;j<3;j++)
                    W[i][j]=((i==j?1.:0.)-inv*(u[i]*(yy*u[j]-xy*v[j])
                                              +v[i]*(xx*v[j]-xy*u[j])))/sig2;
                double J[3][12]={};
                jacobian(J,p,0,1.);jacobian(J,q,6,-1.);
                double C[13][3];
                for(int j=0;j<3;j++){
                    for(int i=0;i<12;i++)C[i][j]=J[j][i];
                    C[12][j]=p[j]-q[j];
                }
                for(int i=0;i<13;i++){
                    double w[3]={dot(W[0],C[i]),dot(W[1],C[i]),dot(W[2],C[i])};
                    for(int j=0;j<=i;j++)A[i][j]+=dot(w,C[j]);
                }
            }
            for(int i=0;i<13;i++)for(int j=0;j<13;j++)
                answer[g*169+13*i+j]=A[std::max(i,j)][std::min(i,j)];
        }
    }
    return result;
}
}

PYBIND11_MODULE(sg_profile_pairs,m){
    m.def("build",&build,py::arg("poses").noconvert(),py::arg("edges").noconvert(),
          py::arg("offsets").noconvert(),py::arg("left").noconvert(),py::arg("right").noconvert(),
          py::arg("profile"),py::arg("threads"));
}
