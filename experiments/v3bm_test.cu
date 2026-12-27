// GPU checks of sparse expansion, anchoring and adjoint products against explicit FP64 sums.
#include "revision_incidence.cuh"
#include <iostream>
#include <random>
#include <iomanip>
#include <cmath>

using namespace sg;
using namespace sg::revision;

static void check(int f,int width,int step,int page,int pct){
    Incidence incidence;
    int rows=f*width,m=6*(f-1);
    std::mt19937 engine(1721+f);
    std::uniform_real_distribution<float> real(-1.f,1.f);
    std::vector<float> input(size_t(rows)*f*8),a(rows),x(m);
    size_t nonzero=0;
    for(auto& v:a)v=real(engine);
    for(auto& v:x)v=real(engine);
    std::vector<double> left(rows),right(m);
    for(int t=0;t<f;t++)for(int i=0;i<rows;i++){
        if(int(engine()%100)>=pct)continue;
        int s=i/width;
        ++nonzero;
        float *q=input.data()+8*(t*rows+i);
        q[0]=real(engine);q[1]=real(engine);
        for(int h=0;h<6;h++){
            if(t==s)continue;
            q[2+h]=real(engine);
            double g=q[2+h];
            if(s){left[i]+=g*x[(s-1)*6+h];right[(s-1)*6+h]+=g*a[i];}
            if(t){left[i]-=g*x[(t-1)*6+h];right[(t-1)*6+h]-=g*a[i];}
        }
    }
    incidence.start(f,width,step);
    Buffer<float> work(size_t(8)*std::max(step*rows,page*f));
    for(int first=0;first<f;first+=step){
        int active=std::min(step,f-first);
        CUDA(cudaMemcpy(work.ptr,input.data()+8*first*rows,active*rows*8*sizeof(float),cudaMemcpyHostToDevice));
        incidence.record(work.ptr,first,active);
    }
    incidence.seal();
    ensure(incidence.count==nonzero,"lost or replicated incidence");
    for(int j=0;j<rows;j+=page){
        int n=std::min(page,rows-j);
        incidence.unfold(j,n,work.ptr);
        std::vector<float> recovered(size_t(f)*n*8);
        CUDA(cudaMemcpy(recovered.data(),work.ptr,recovered.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for(int t=0;t<f;t++)for(int i=0;i<n*8;++i)
            ensure(recovered[8*t*n+i]==input[8*(t*rows+j)+i],"changed folded value");
    }
    Buffer<float> small(m),large(rows);
    std::vector<float> g(rows),h(m);
    small.put(x.data());
    incidence.product<false>(small.ptr,large.ptr);
    large.get(g.data());
    large.put(a.data());
    incidence.product<true>(large.ptr,small.ptr);
    small.get(h.data());
    double err=0.,dual=0.;
    for(int i=0;i<rows;i++){
        err=std::max(err,std::abs(left[i]-g[i])/(1.+std::abs(left[i])));
        dual+=double(g[i])*a[i];
    }
    for(int i=0;i<m;i++){
        err=std::max(err,std::abs(right[i]-h[i])/(1.+std::abs(right[i])));
        dual-=double(h[i])*x[i];
    }
    ensure(err<2.e-7&&std::abs(dual)<.001,"product differs from reference");
    incidence.release();
    std::cout<<std::setprecision(12)<<f<<","<<width<<","<<step<<","<<page<<","<<pct<<","<<nonzero
             <<","<<err<<","<<std::abs(dual)<<"\n";
}
int main(){
    try{
        std::cout<<"frames,width,batch,window,percent,rows,max_scaled_error,adjoint_difference\n";
        check(2,32,2,55,0);
        check(3,22,2,5,100);
        check(17,384,6,2048,27);
        check(79,128,6,6144,11);
        check(169,384,6,6144,15);
        ensure(allocated==0,"outstanding buffers");
        return 0;
    }catch(const std::exception& e){
        std::cerr<<e.what()<<"\n";
        return 1;
    }
}
