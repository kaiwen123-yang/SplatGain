// Anchor-view visibility and exact directional derivatives with respect to
// log optical thickness. Same projected covariance and q <= 64 cutoff as tiled.cu.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

extern "C" int occlusion(int w,int h,int n,const double* data,const int64_t* ids,
                         const int32_t* from,const int32_t* to,const double* measured,
                         double* local,double* edge,double* visible) {
    constexpr int K=48;
    if(w!=160 || h!=120 || n<0) return -1;
    try {
        std::vector<int> order(n);
        std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int a,int b){
            return data[10*a+2]==data[10*b+2] ? ids[a]<ids[b] : data[10*a+2]<data[10*b+2];
        });
        const int pixels=w*h;
        std::vector<double> trans(pixels,1.),sum(size_t(pixels)*K,0.),front(size_t(pixels)*K,0.);
        std::vector<uint64_t> active(pixels,0);
        for(int i:order){
            const double* p=data+10*i;
            const double det=p[3]*p[5]-p[4]*p[4], z=p[2];
            const int a=from[i],b=to[i];
            if(!(det>0.) || p[6]<0 || p[6]>=1 || a< -1 || a>=K || b< -1 || b>=K) return -2;
            const double dx=8*std::sqrt(p[3]),dy=8*std::sqrt(p[5]);
            if(p[0]+dx<0 || p[0]-dx>w-1 || p[1]+dy<0 || p[1]-dy>h-1) continue;
            int x0=std::ceil(std::max(0.,p[0]-dx)), x1=std::floor(std::min(double(w-1),p[0]+dx));
            int y0=std::ceil(std::max(0.,p[1]-dy)), y1=std::floor(std::min(double(h-1),p[1]+dy));
            const double A=p[5]/det,B=-p[4]/det,C=p[3]/det;
            for(int v=y0;v<=y1;++v) for(int u=x0;u<=x1;++u){
                const double x=u-p[0],y=v-p[1];
                const double q=x*(A*x+B*y)+y*(B*x+C*y);
                if(q>64.) continue;
                const int r=v*w+u;
                const double alpha=p[6]*std::exp(-.5*q),weight=trans[r]*alpha,t=measured[r];
                const int state=(t<.12||t>8.)?3:(z<t-.1?0:(z>t+.1?2:1));
                if(b>=0){
                    visible[b]+=weight;
                    for(uint64_t bits=active[r];bits;bits&=bits-1){
                        const int k=__builtin_ctzll(bits);
                        edge[2*(k*K+b)]+=weight*sum[r*K+k];
                        if(state==1 || state==2) edge[2*(k*K+b)+1]+=weight*front[r*K+k];
                    }
                }
                if(a>=0){
                    const double tau=-std::log1p(-alpha);
                    local[8*a+state]+=weight;
                    local[8*a+4+state]+=trans[r]*tau;
                    active[r]|=uint64_t(1)<<a;
                    sum[r*K+a]+=tau;
                    if(state==0) front[r*K+a]+=tau;
                }
                trans[r]*=1.-alpha;
            }
        }
        return 0;
    } catch(...){return -3;}
}
