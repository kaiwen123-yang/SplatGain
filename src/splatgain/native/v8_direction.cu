// Consume the same per-camera optical derivatives as the checked reference implementation.
#define SG_PER_CAMERA
#include "v8_adjoint.cu"

namespace {
__global__ void accumulate_moments(int n,int views,const float* p,const float* centres,
                                    const float4* sums,float* values){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float v[28];
    #pragma unroll
    for(int j=0;j<28;++j)v[j]=values[j*n+i];
    for(int j=0;j<views;++j){
        const float4 b=sums[j*n+i];
        if(b.w==0.f)continue;
        const float x=centres[3*j]-p[3*i],y=centres[3*j+1]-p[3*i+1],z=centres[3*j+2]-p[3*i+2];
        const float r=rsqrtf(fmaxf(x*x+y*y+z*z,1.e-18f));
        const float d[4]={1.f,x*r,y*r,z*r};
        #pragma unroll
        for(int k=0;k<4;++k){
            #pragma unroll
            for(int a=0;a<4;++a)v[7*k+a]+=d[k]*(b.w*d[a]);
            v[7*k+4]+=d[k]*b.x;
            v[7*k+5]+=d[k]*b.y;
            v[7*k+6]+=d[k]*b.z;
        }
    }
    #pragma unroll
    for(int j=0;j<28;++j)values[j*n+i]=v[j];
}

__device__ inline double clip(double x,double a,double b){
    return fmax(a,fmin(b,x));
}

__device__ inline double norm3(double a,double b,double c){
    return sqrt(a*a+b*b+c*c);
}

__device__ inline double cost4(const double* m,int channel,double u,double b,double c,double d){
    const double x[4]={u,b,c,d};
    double sum=0.;
    #pragma unroll
    for(int a=0;a<4;++a){
        double z=-2.*m[7*a+4+channel];
        #pragma unroll
        for(int k=0;k<4;++k)z+=m[7*a+k]*x[k];
        sum+=x[a]*z;
    }
    return sum;
}

// Use double precision only in the small 3 by 3 systems, once per atom.
__global__ void solve_moments(int n,int channels,const float* colour,const float* values,
                                unsigned char* rgb,signed char* codes,int* failures){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    double m[28];
    #pragma unroll
    for(int k=0;k<28;++k)m[k]=values[k*n+i];
    const double mass=m[0];
    double old[3];
    int constant[3];
    double flat=0.;
    for(int k=0;k<3;k++){
        old[k]=colour[3*i+k];
        constant[k]=__double2int_rn(255.*clip(old[k]+.95*m[4+k]/(1.005*mass+.025),0.,1.));
        flat+=cost4(m,k,constant[k]/255.-old[k],0.,0.,0.);
    }
    for(int k=0;k<3;k++)rgb[3*i+k]=flat<0.?constant[k]:__double2int_rn(255.*old[k]);
    if(!channels || mass<1.e-10)return;
    double u[3],h[9];
    for(int a=0;a<3;a++)u[a]=m[a+1]/mass;
    for(int a=0;a<3;a++)for(int b=0;b<3;b++)
        h[3*a+b]=.5*(m[(a+1)*7+b+1]+m[(b+1)*7+a+1])-mass*u[a]*u[b]+(a==b?.04*mass+.025:0.);
    const double l0=sqrt(h[0]),l1=h[3]/l0,l2=h[6]/l0;
    const double l3=sqrt(h[4]-l1*l1),l4=(h[7]-l1*l2)/l3,l5=sqrt(h[8]-l2*l2-l4*l4);
    if(!isfinite(l5) || !(l0>0. && l3>0. && l5>0.)){atomicAdd(failures,1);return;}
    double R[9]={},alpha[3]={1.,1.,1.},dc[3],amp[3]={};
    for(int c=0;c<channels;c++){
        double g[3]={};
        for(int a=0;a<3;a++){
            for(int b=0;b<3;b++)if(channels==1||b==c)
                g[a]+=(m[(a+1)*7+4+b]-u[a]*m[4+b])*(channels==1?1./3.:1.);
        }
        const double y0=g[0]/l0,y1=(g[1]-l1*y0)/l3,y2=(g[2]-l2*y0-l4*y1)/l5;
        const double z=y2/l5,y=(y1-l4*z)/l3,x=(y0-l1*y-l2*z)/l0;
        R[c]=clip(.95*x,-127./512.,127./512.);
        R[3+c]=clip(.95*y,-127./512.,127./512.);
        R[6+c]=clip(.95*z,-127./512.,127./512.);
        amp[c]=norm3(R[c],R[3+c],R[6+c]);
    }
    for(int c=0;c<3;c++){
        const int k=channels==1?0:c;
        dc[c]=.95*m[4+c]/(1.005*mass+.025)-(u[0]*R[k]+u[1]*R[3+k]+u[2]*R[6+k]);
        if(dc[c]+amp[k]>0.)alpha[k]=fmin(alpha[k],(1.-old[c])/fmax(1.e-10,dc[c]+amp[k]));
        if(amp[k]-dc[c]>0.)alpha[k]=fmin(alpha[k],old[c]/fmax(1.e-10,amp[k]-dc[c]));
    }
    int intercept[3];
    double limits[3]={512.,512.,512.};
    for(int c=0;c<3;c++){
        const int k=channels==1?0:c;
        intercept[c]=__double2int_rn(255.*clip(old[c]+alpha[k]*dc[c],0.,1.));
        limits[k]=fmin(limits[k],fmin(double(intercept[c]),255.-intercept[c])*(512./255.));
    }
    for(int k=0;k<channels;k++){
        for(int j=0;j<3;j++)R[3*j+k]=__double2int_rn(R[3*j+k]*512.*alpha[k]);
        const double scale=fmin(1.,limits[k]/fmax(1.,norm3(R[k],R[3+k],R[6+k])));
        for(int j=0;j<3;j++)R[3*j+k]=trunc(R[3*j+k]*scale);
    }
    double total=0.;
    for(int c=0;c<3;c++){
        const int k=channels==1?0:c;
        total+=cost4(m,c,intercept[c]/255.-old[c],R[k]/512.,R[3+k]/512.,R[6+k]/512.);
    }
    if(!isfinite(total)){atomicAdd(failures,1);return;}
    if(total<fmin(0.,flat)){
        for(int c=0;c<3;c++)rgb[3*i+c]=intercept[c];
        for(int j=0;j<3;j++)for(int c=0;c<channels;c++)codes[(i*3+j)*channels+c]=int(R[3*j+c]);
    }
}
}

extern "C" int collect_views(cudaStream_t stream,int n,int views,const float* p,const float* t,
                             const float4* sums,float* values){
    if(n<1||n>INT32_MAX/28||views<1||views>INT32_MAX/n)return -1;
    accumulate_moments<<<(n+127)/128,128,0,stream>>>(n,views,p,t,sums,values);
    return int(cudaGetLastError());
}

extern "C" int solve_views(cudaStream_t stream,int n,int d,const float* colour,const float* values,
                           unsigned char* rgb,signed char* slopes,int* failures){
    if(n<1 || n>INT32_MAX/28 || (d!=0 && d!=1 && d!=3))return -1;
    solve_moments<<<(n+127)/128,128,0,stream>>>(n,d,colour,values,rgb,slopes,failures);
    return int(cudaGetLastError());
}
