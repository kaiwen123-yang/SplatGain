// Byte-limited selection on sampled RGB-D measurements. Only mapped input cameras are accessed.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <queue>
#include <numeric>
#include <limits>
#include "optical_budget.cpp"

namespace py=pybind11;
namespace {
using D=py::array_t<double,py::array::c_style>;
using I=py::array_t<int32_t>;
struct Event {int ray;float a;};
struct Point {
    std::vector<Event> hits;
    double penalty=0.;
};

struct Result {
    std::vector<int> order;
    double value=0.,minimum=std::numeric_limits<double>::infinity();
    int updates=0,forced=0;
};

Result select_points(const std::vector<Point>& fields,const double *weight,int rays,int limit,
                     double scale,bool independent){
    int n=int(fields.size());
    if(limit<1||limit>n||scale<0.)throw std::invalid_argument("bad budget");
    std::vector<double> through(rays,1.);
    auto gain=[&](int id){
        double x=-scale*fields[id].penalty;
        for(auto h:fields[id].hits)x+=weight[h.ray]*through[h.ray]*h.a;
        return x;
    };
    using Key=std::pair<double,int>;
    std::priority_queue<Key> heap;
    for(int id=0;id<n;id++)heap.emplace(gain(id),-id);
    Result result;
    result.order.reserve(limit);
    while(int(result.order.size())<limit){
        auto q=heap.top();heap.pop();
        int id=-q.second;
        double value=gain(id);
        // Previous marginal is an upper bound because the remaining transmittance cannot grow.
        if(!independent&&!heap.empty()&&Key(value,-id)<heap.top()){
            heap.emplace(value,-id);
            result.updates++;
            continue;
        }
        for(auto h:fields[id].hits)through[h.ray]*=(1.-h.a);
        result.order.push_back(id);
        result.value+=value;
        if(value<0.)result.forced++;
        result.minimum=std::min(result.minimum,value);
    }
    return result;
}

py::tuple export_result(const Result& q){
    I ids(q.order.size());
    std::copy(q.order.begin(),q.order.end(),ids.mutable_data());
    return py::make_tuple(ids,q.value,q.minimum,q.updates,q.forced);
}

void check(bool p,const char* msg){if(!p)throw std::invalid_argument(msg);}
void finite(const D& x){
    for(py::ssize_t i=0;i<x.size();i++)check(std::isfinite(x.data()[i]),"nonfinite argument");
}
void valid_weights(const D& w){
    finite(w);
    for(py::ssize_t i=0;i<w.size();i++)check(w.data()[i]>=0.&&w.data()[i]<=8.,"invalid ray weight");
}

py::tuple reference(D support,D penalty,D weight,int k,bool fixed){
    check(support.ndim()==2&&penalty.ndim()==1&&weight.ndim()==1&&
          support.shape(0)==penalty.size()&&support.shape(1)==weight.size(),"matrix dimensions");
    finite(support);finite(penalty);valid_weights(weight);
    int n=int(penalty.size()),v=int(weight.size());
    std::vector<Point> candidates(n);
    for(int i=0;i<n;i++){
        candidates[i].penalty=penalty.data()[i];
        check(candidates[i].penalty>=0.,"invalid cost");
        for(int j=0;j<v;j++){
            double a=support.data()[i*v+j];
            check(a>=0.&&a<=1.,"bad absorption");
            if(a>0.)candidates[i].hits.push_back({j,float(a)});
        }
    }
    return export_result(select_points(candidates,weight.data(),v,k,1.,fixed));
}

py::tuple measured(D field,D poses,D calibration,D z,D weight,int limit,int threads){
    check(field.ndim()==2&&field.shape(1)==9&&field.shape(0)>0&&field.shape(0)<500000,"bad field");
    check(poses.ndim()==3&&poses.shape(1)==4&&poses.shape(2)==4&&poses.shape(0)>0&&poses.shape(0)<=256,
          "bad poses");
    int n=int(field.shape(0)),frames=int(poses.shape(0)),rays=frames*N;
    check(z.size()==rays&&weight.size()==rays&&calibration.size()==4&&threads>=1&&threads<=8&&
          limit>0&&limit<=n,"calibration or schedule");
    finite(field);finite(poses);finite(z);finite(calibration);valid_weights(weight);
    const double* measure=z.data();
    const double* cost=weight.data();
    const double* g=field.data();
    const double* T=poses.data();
    const double* K=calibration.data();
    check(K[0]>1.&&K[0]<1.e4&&K[1]>1.&&K[1]<1.e4,"invalid focal length");
    std::vector<Point> candidates(n);
    std::vector<std::vector<int>> lines(frames*H);
    for(int j=0;j<rays;j++)if(cost[j]>0.){
        check(measure[j]>=.30&&measure[j]<=8.,"probe on unknown depth");
        lines[j/W].push_back(j%W);
    }
    for(int i=0;i<n;i++){
        const double* p=g+9*i;
        check(p[6]>0.&&p[7]>0.&&p[8]>=1./255.&&p[8]<1.,"bad shape or opacity");
        check(std::abs(p[3]*p[3]+p[4]*p[4]+p[5]*p[5]-1.)<1.e-5,"bad normal");
    }
    int failed=0;
    int64_t hit_count=0;
    double total_penalty=0.;
    Result single,cover,aware;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for num_threads(threads) schedule(dynamic,64) reduction(+:hit_count,total_penalty,failed)
        for(int i=0;i<n;i++){
            try{
                auto& item=candidates[i];
                for(int t=0;t<frames;t++){
                    auto p=project(g+9*i,T+16*t,K);
                    for(int y=p.first_y;y<=p.last_y;y++){
                        const auto &xs=lines[t*H+y];
                        auto it=std::lower_bound(xs.begin(),xs.end(),p.first_x);
                        for(;it!=xs.end()&&*it<=p.last_x;it++){
                            int x=*it,r=t*N+y*W+x;
                            double d=measure[r],eps=std::min(.1,.025+.008*d*d);
                            if(p.z>d+eps)continue;
                            double dx=x-p.x,dy=y-p.y;
                            double exponent=.5*(p.xx*dx*dx+2.*p.xy*dx*dy+p.yy*dy*dy);
                            if(exponent>5.55||exponent<0.)continue;
                            double alpha=std::min(.999,p.a*std::exp(-exponent));
                            if(alpha<1./255.)continue;
                            if(p.z<d-eps)item.penalty+=cost[r]*alpha;
                            else item.hits.push_back({r,float(alpha)});
                        }
                    }
                }
                total_penalty+=item.penalty;
                hit_count+=item.hits.size();
            }catch(...){failed++;}
        }
        if(failed)throw std::runtime_error("failed physical footprint projection");
        single=select_points(candidates,cost,rays,limit,1.,true);
        cover=select_points(candidates,cost,rays,limit,0.,false);
        aware=select_points(candidates,cost,rays,limit,1.,false);
    }
    return py::make_tuple(export_result(single),export_result(cover),export_result(aware),hit_count,total_penalty);
}
}

PYBIND11_MODULE(sg_ray_selection,m){
    m.def("reference",&reference,py::arg("support").noconvert(),py::arg("penalty").noconvert(),
          py::arg("weight").noconvert(),py::arg("limit"),py::arg("fixed"));
    m.def("measured",&measured,py::arg("field").noconvert(),py::arg("poses").noconvert(),
          py::arg("K").noconvert(),py::arg("depth").noconvert(),py::arg("weight").noconvert(),
          py::arg("limit"),py::arg("threads"));
}
