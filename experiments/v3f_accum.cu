#include <cuda_runtime.h>
#include <limits.h>
// Two passes: closest depth residual, then smallest persistent ID on exact ties.
template<bool second> __global__ void project_min(const float3* c,int n,const float* zref,const double* p,int w,int h,unsigned long long* err,int* ids){
 const int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i>=n)return;
 const float3 q=c[i];
 const double a=double(q.x)-p[3],b=double(q.y)-p[7],d=double(q.z)-p[11];
 const double z=fma(d,p[10],fma(b,p[6],a*p[2]));
 if(!(z>.05 && z<=8.050001)) return;
 const double x=fma(d,p[8],fma(b,p[4],a*p[0]));
 const double y=fma(d,p[9],fma(b,p[5],a*p[1]));
 const int u=__double2int_rn(fma(z,p[14],x*p[12])/z);
 const int v=__double2int_rn(fma(z,p[15],y*p[13])/z);
 if(u<0||u>=w||v<0||v>=h)return;
 const int j=v*w+u;
 const float ref=zref[j];
 const double e=fabs(z-double(ref));
 if(!(ref>=.12f&&ref<=8.f&&e<=.05))return;
 const unsigned long long k=__double_as_longlong(e);
 if(second){if(err[j]==k)atomicMin(ids+j,i);}else atomicMin(err+j,k);
}
extern "C" int match(const float3* c,int n,const float* z,const double* p,int w,int h,unsigned long long* err,int* ids){
 if(!n)return 0;
 project_min<false><<<(n+255)/256,256>>>(c,n,z,p,w,h,err,ids);
 project_min<true><<<(n+255)/256,256>>>(c,n,z,p,w,h,err,ids);
 return (int)cudaDeviceSynchronize();
}

// Find the same nearest visible centre as map_cloud before passing the reduced
// set to its original NumPy sort and sampling code. Coordinates are VGA.
template<bool second>
__global__ void feedback(const float3* centers,const int* hits,int n,
                         const double* p,unsigned long long* zmin,int* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n || hits[i]<2) return;
    const float3 q=centers[i];
    const double a=double(q.x)-p[3],b=double(q.y)-p[7],d=double(q.z)-p[11];
    const double z=fma(d,p[10],fma(b,p[6],a*p[2]));
    if(!(z>.1)) return;
    const double x=fma(d,p[8],fma(b,p[4],a*p[0]));
    const double y=fma(d,p[9],fma(b,p[5],a*p[1]));
    const double u=x*p[12]/z+p[14],v=y*p[13]/z+p[15];
    if(!(u>=2 && v>=2 && u<638 && v<478)) return;
    int bin=int(v/4.)*160+int(u/4.);
    unsigned long long bits=__double_as_longlong(z);
    if(second){if(zmin[bin]==bits)atomicMin(out+bin,i);}
    else atomicMin(zmin+bin,bits);
}
extern "C" int feedback_ids(const float3* c,const int* h,int n,const double* p,
                            unsigned long long* zmin,int* out){
    if(n<=0)return 0;
    feedback<false><<<(n+255)/256,256>>>(c,h,n,p,zmin,out);
    feedback<true><<<(n+255)/256,256>>>(c,h,n,p,zmin,out);
    return cudaDeviceSynchronize();
}
