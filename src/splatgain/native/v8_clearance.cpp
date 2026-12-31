// A streaming writing-view test of a centre and its projected tangent axes.
// Inputs and outputs are supplied by the caller. Never read test images here.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
inline bool visible(float x, float y, int w, int h) {
    return x >= .5f && y >= .5f && x < w - 1.5f && y < h - 1.5f;
}

inline float measurement(uint16_t raw) {
    return raw >= 1500 && raw <= 40000 ? raw * .0002f : 0.f;
}
}

extern "C" int inspect_clearance(int frames, int points, int h, int w, const float* K,
        const float* poses, const uint16_t* depth, const uint8_t* rgb, const float* gauss,
        float* result, int workers) {
    if (!poses || !depth || !rgb || !K || !gauss || !result ||
        frames < 1 || frames > 2048 || points < 1 || points > 2000000 ||
        h < 5 || w < 5 || h > 4096 || w > 4096 ||
        static_cast<int64_t>(frames) * h * w > 600000000LL ||
        workers < 1 || workers > 24 || !(K[0]>0.f && K[1]>0.f))
        return -1;
    #pragma omp parallel for num_threads(workers) schedule(static)
    for (int i=0; i<points; ++i) {
        const float* g=gauss+14*i;
        const float r=g[3], x=g[4], y=g[5], z=g[6];
        // Unit tangent axes in world coordinates, quaternion in (w,x,y,z) order.
        float axis[2][3] = {{1-2*(y*y+z*z),2*(x*y+r*z),2*(x*z-r*y)},
                           {2*(x*y-r*z),1-2*(x*x+z*z),2*(y*z+r*x)}};
        float v[16] = {};
        for (int j=0; j<frames; ++j) {
            const auto* P = poses+12*j;
            const float d = P[8]*g[0]+P[9]*g[1]+P[10]*g[2]+P[11];
            if (!(d>.2f && d<8.15f)) continue;
            const float ux=(P[0]*g[0]+P[1]*g[1]+P[2]*g[2]+P[3])/d;
            const float uy=(P[4]*g[0]+P[5]*g[1]+P[6]*g[2]+P[7])/d;
            const float cx=ux*K[0]+K[2], cy=uy*K[1]+K[3];
            if (!visible(cx,cy,w,h)) continue;
            const int a=static_cast<int>(cx+.5f), b=static_cast<int>(cy+.5f), k=(j*h+b)*w+a;
            float target=measurement(depth[k]);
            if (target==0.f) continue;
            const float diff=target-d, eps=std::min(.14f,.024f+.006f*d*d);
            if (diff < -eps) {
                v[2]+=1.f;
                continue; // The point may be hidden by a valid foreground.
            }
            if (diff>eps) {
                v[1]+=1.f;
                int stable=0;
                for (const int e: {-1,1,-w,w}) stable += measurement(depth[k+e])>d+eps;
                if (stable==4) v[3]+=1.f;
                continue;
            }
            v[0]+=1.f;
            const float coeff=1.f/(1.f+diff*diff/(eps*eps)+2.f*((cx-a)*(cx-a)+(cy-b)*(cy-b)));
            v[4]+=coeff;
            for (int c=0; c<3; ++c) {
                v[5+c]+=coeff*rgb[3*k+c]/255.f;
                v[8+c]+=coeff*diff*(P[c]*ux+P[4+c]*uy+P[8+c]);
            }
            v[15]+=coeff*std::abs(diff);
            for (int m=0; m<2; ++m) {
                const auto* p=axis[m];
                const float dx=P[0]*p[0]+P[1]*p[1]+P[2]*p[2];
                const float dy=P[4]*p[0]+P[5]*p[1]+P[6]*p[2];
                const float dz=P[8]*p[0]+P[9]*p[1]+P[10]*p[2];
                // Project the two *physical* ends. Sloped surfaces may have different axial depths.
                for (const float sign: {-1.f,1.f}) {
                    const float length=sign*1.7f*g[7+m];
                    const float q=d+length*dz;
                    if (!(q>.2f)) continue;
                    const float u=(d*ux+length*dx)*K[0]/q+K[2];
                    const float l=(d*uy+length*dy)*K[1]/q+K[3];
                    if (!visible(u,l,w,h)) continue;
                    const float t=measurement(depth[(j*h+int(l+.5f))*w+int(u+.5f)]);
                    if (t<=0.f || t<q-eps) continue;
                    v[11+2*m]+=1.f;
                    v[12+2*m]+=t>q+std::max(eps,.065f);
                }
            }
        }
        std::copy(v,v+16,result+i*16);
    }
    return 0;
}
