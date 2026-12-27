// Per-match range adjustment and camera normal equations.
// Angles are recorded as normalized image coordinates, not inferred from depth.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace py=pybind11;
namespace {
using D=py::array_t<double,py::array::c_style>;
using I=py::array_t<int64_t,py::array::c_style>;
void verify(bool ok){ if (!ok) throw std::invalid_argument("invalid bearing input"); }
inline double dot(const double* a,const double* b){
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
inline void partials(double J[13][3],const double* p,int start,double s){
    for(int k=0;k<3;k++){
        J[start+k][k]=s;
        J[start+3+(k+1)%3][k]=s*p[(k+2)%3];
        J[start+3+(k+2)%3][k]=-s*p[(k+1)%3];
    }
}
inline double precision(double z,double k,double variance){
    if(z==0.) return 0.;
    if(k==0.) return 1.e12;
    const double w=k*(.003+.002*z*z);
    return variance/(w*w);
}
D normal(D poses,I edges,I starts,D data,D transverse,double range,double radius,
         bool corrected,int threads){
    verify(poses.ndim()==3&&poses.shape(1)==4&&poses.shape(2)==4&&poses.shape(0)>1);
    verify(edges.ndim()==2&&edges.shape(1)==2&&edges.shape(0)>0);
    const int n=static_cast<int>(edges.shape(0));
    verify(starts.ndim()==1&&starts.shape(0)==n+1&&starts.data()[0]==0);
    verify(data.ndim()==3&&data.shape(1)==2&&data.shape(2)==3&&data.shape(0)==starts.data()[n]);
    verify(transverse.ndim()==1&&transverse.shape(0)==data.shape(0));
    verify(range>=0.&&range<=50.&&radius>=0.&&radius<=1.e4&&threads>0&&threads<=12);
    const auto *ij=edges.data(),*offset=starts.data();
    for(int k=0;k<n;k++){
        verify(ij[2*k]>=0&&ij[2*k]<ij[2*k+1]&&ij[2*k+1]<poses.shape(0));
        verify(offset[k+1]>offset[k]);
    }
    for(auto ptr:{&poses,&data,&transverse}){
        for(py::ssize_t k=0;k<ptr->size();k++)verify(std::isfinite(ptr->data()[k]));
    }
    const double* matches=data.data();
    for(int64_t k=0;k<offset[n];k++){
        const double a=matches[6*k+2],b=matches[6*k+5];
        verify(a>=0.&&b>=0.&&std::max(a,b)>0.&&std::max(a,b)<=50.);
        verify(transverse.data()[k]>1.e-7&&transverse.data()[k]<1.);
    }
    D result({n,13,13});
    double *answer=result.mutable_data();
    const double *poses0=poses.data(),*sigma=transverse.data();
    {
        py::gil_scoped_release lock;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for(int g=0;g<n;g++){
            double A[13][13]={};
            const double *T=poses0+16*ij[g*2],*S=poses0+16*ij[g*2+1];
            for(int64_t k=offset[g];k<offset[g+1];k++){
                const double *a=matches+6*k,*b=a+3;
                const double za=a[2]>0.?a[2]:b[2],zb=b[2]>0.?b[2]:a[2];
                double P[3],Q[3],x[3],y[3],J[13][3]={};
                for(int j=0;j<3;j++){
                    const double *r=T+4*j,*s=S+4*j;
                    x[j]=r[0]*a[0]+r[1]*a[1]+r[2];
                    y[j]=-(s[0]*b[0]+s[1]*b[1]+s[2]);
                    P[j]=x[j]*za+r[3];
                    Q[j]=-y[j]*zb+s[3];
                    J[12][j]=P[j]-Q[j];
                }
                const double d=sigma[k]*sigma[k];
                const double xx=dot(x,x)+precision(a[2],range,d);
                const double yy=dot(y,y)+precision(b[2],range,d),xy=dot(x,y);
                const double r=1./(xx*yy-xy*xy);
                if(corrected){
                    const double xe=dot(x,J[12]),ye=dot(y,J[12]);
                    const double dx=-r*(yy*xe-xy*ye),dy=-r*(xx*ye-xy*xe);
                    for(int j=0;j<3;j++){
                        P[j]+=dx*x[j];
                        Q[j]-=dy*y[j];
                    }
                }
                partials(J,P,0,1.);
                partials(J,Q,6,-1.);
                double B[3][3];
                for(int i=0;i<3;i++)for(int j=0;j<3;j++)
                    B[i][j]=((i==j?1.:0.)-r*(x[i]*(yy*x[j]-xy*y[j])+
                                                y[i]*(xx*y[j]-xy*x[j])))/d;
                const double e[3]={dot(B[0],J[12]),dot(B[1],J[12]),dot(B[2],J[12])};
                const double sq=std::max(0.,dot(J[12],e));
                const double w=radius==0.?1.:1./(1.+sq/(radius*radius));
                const double cost=radius==0.?sq:radius*radius*std::log1p(sq/(radius*radius));
                A[12][12]+=cost;
                for(int i=0;i<12;i++){
                    const double v[3]={w*dot(B[0],J[i]),w*dot(B[1],J[i]),w*dot(B[2],J[i])};
                    for(int j=0;j<=i;j++)A[i][j]+=dot(v,J[j]);
                    A[12][i]+=dot(v,J[12]);
                }
            }
            for(int i=0;i<13;i++)for(int j=0;j<13;j++)
                answer[169*g+13*i+j]=A[std::max(i,j)][std::min(i,j)];
        }
    }
    return result;
}
}

PYBIND11_MODULE(sg_bearings,m){
    m.def("normal",&normal,py::arg("poses").noconvert(),py::arg("edges").noconvert(),
          py::arg("starts").noconvert(),py::arg("data").noconvert(),
          py::arg("transverse").noconvert(),py::arg("range"),py::arg("radius"),
          py::arg("corrected"),py::arg("threads"));
}
