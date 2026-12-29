// Measure both halves of each ray independently. Only differentiate the foreground
// thickness; the two conditional barycentres and the rear support are remeasured.
#include <cuda_runtime.h>

template<bool DERIVATIVE>
__global__ void trace(int B,int W,int H,int t,int count,const int* off,const int* ids,
                      const float* mu,const float* co,const float* depth,const float* op,
                      const float* cut,float* output,const float* load,float* du,float* dc,float* da) {
    int b=blockIdx.z,x=blockIdx.x*t+threadIdx.x,y=blockIdx.y*t+threadIdx.y;
    if(x>=W||y>=H)return;
    int p=(b*H+y)*W+x;
    float bound=cut[p];
    if(bound<=0.f)return;
    float slope=DERIVATIVE?load[p]:0.f;
    if(DERIVATIVE&&slope==0.f)return;
    int j=(b*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    int begin=off[j],end=j+1<B*gridDim.y*gridDim.x?off[j+1]:count;
    float tau=0.f,fo=1.f,ba=1.f,zf=0.f,zb=0.f;
    for(int s=begin;s<end;s++){
        int i=ids[s];
        float z=depth[i];
        if(DERIVATIVE&&z>=bound)continue;
        float u=mu[i*2]-x-.5f,v=mu[i*2+1]-y-.5f;
        float r=.5f*(co[3*i]*u*u+co[3*i+2]*v*v)+co[3*i+1]*u*v;
        if(r<0.f||r>5.55f)continue;
        float a=op[i]*__expf(-r);
        if(a<1.f/255.f)continue;
        if(DERIVATIVE){
            if(a>=.999f)continue;
            float val=slope*(a/(1.f-a));
            atomicAdd(da+i,val/op[i]);
            atomicAdd(du+2*i,-val*(co[3*i]*u+co[3*i+1]*v));
            atomicAdd(du+2*i+1,-val*(co[3*i+1]*u+co[3*i+2]*v));
            atomicAdd(dc+3*i,-.5f*val*u*u);
            atomicAdd(dc+3*i+1,-val*u*v);
            atomicAdd(dc+3*i+2,-.5f*val*v*v);
        }else{
            a=fminf(.999f,a);
            if(z<bound){
                tau-=log1pf(-a);
                zf+=fo*a*z;
                fo*=1.f-a;
            }else{
                zb+=ba*a*z;
                ba*=1.f-a;
            }
        }
    }
    if(!DERIVATIVE){
        output[4*p]=tau;
        output[4*p+1]=zf/fmaxf(1.e-7f,1.f-fo);
        output[4*p+2]=1.f-ba;
        output[4*p+3]=zb/fmaxf(1.e-7f,1.f-ba);
    }
}

extern "C" int splat_bounds(int B,int W,int H,int t,int count,int grad,const int* off,const int* ids,
                 const float* mu,const float* co,const float* z,const float* op,const float* cut,
                 float* result,const float* loading,float* du,float* dc,float* da,cudaStream_t stream) {
    dim3 grid((W+t-1)/t,(H+t-1)/t,B);
    if(grad)trace<true><<<grid,dim3(t,t),0,stream>>>(B,W,H,t,count,off,ids,mu,co,z,op,cut,
                                                           result,loading,du,dc,da);
    else trace<false><<<grid,dim3(t,t),0,stream>>>(B,W,H,t,count,off,ids,mu,co,z,op,cut,
                                                           result,loading,du,dc,da);
    return (int)cudaGetLastError();
}
