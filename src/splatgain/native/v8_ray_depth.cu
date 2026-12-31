// Alternative depth readouts of a fixed map. The only inputs are a field and the read camera.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {
constexpr int width_tile=16;
constexpr int count_tile=width_tile*width_tile;
constexpr int columns=10;

struct Views {
    const float *world_from_view;
    const float *k;
};

struct Stamp {
    float2 mean;
    float3 Q;
    float opacity,z;
    int id;
};

__device__ inline float3 minus3(float3 x,float3 y){
    return make_float3(x.x-y.x,x.y-y.y,x.z-y.z);
}

__device__ inline float3 cross3(float3 a,float3 b){
    return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}

__device__ inline float3 local(float3 v,const float *g){
    const float3 q=make_float3(g[4],g[5],g[6]);
    const float3 a=cross3(q,v), b=cross3(q,a);
    const float factor=2.f/fmaxf(g[3]*g[3]+q.x*q.x+q.y*q.y+q.z*q.z,1.e-20f);
    return make_float3((v.x+factor*(b.x-g[3]*a.x))/g[7],
                       (v.y+factor*(b.y-g[3]*a.y))/g[8],
                       (v.z+factor*(b.z-g[3]*a.z))/g[9]);
}

// Along an unnormalised optical ray the minimizer of the ellipsoid distance
// is an axial depth. It may be behind the eye on a grazing, inaccurate ellipsoid.
__device__ inline float intersection(const float *g,float3 centre,float3 ray,float fallback){
    const float3 d=local(ray,g);
    const float3 u=local(minus3(make_float3(g[0],g[1],g[2]),centre),g);
    const float z=(d.x*u.x+d.y*u.y+d.z*u.z)/(d.x*d.x+d.y*d.y+d.z*d.z);
    return isfinite(z)&&z>.05f ? z : fallback;
}

struct Sweep {
    float start=0.f,mass=0.f,moment=0.f,tilt=0.f;
    float best=0.f,z=0.f,intersect=0.f;
    __device__ void finish(){
        if(mass>best){
            best=mass;
            z=moment/mass;
            intersect=tilt/mass;
        }
    }
    __device__ void add(float depth,float centre,float weight,float band){
        if(depth-start>band){
            finish();
            mass=0.f;
            moment=0.f;
            tilt=0.f;
            start=depth;
        }
        if(mass==0.f) start=depth;
        mass+=weight;
        moment+=weight*depth;
        tilt+=weight*centre;
    }
};

__global__ void trace(Views v,int w,int h,int n,int total,const float *g,
                      const float2 *means,const float3 *conic,const float *depth,
                      const int *begins,const int *ids,const float *coverage,float *out){
    const int camera=blockIdx.z, k=threadIdx.x;
    const int x=blockIdx.x*width_tile+k%width_tile, y=blockIdx.y*width_tile+k/width_tile;
    const int tile=(camera*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    const int last=tile+1==gridDim.x*gridDim.y*gridDim.z?total:begins[tile+1];
    const bool inside=x<w&&y<h;
    const int pixel=(camera*h+y)*w+x;
    const float alpha=inside?coverage[pixel]:0.f;
    const float *p=v.world_from_view+camera*16;
    const float a=(x+.5f-v.k[2])/v.k[0], b=(y+.5f-v.k[5])/v.k[4];
    const float3 o=make_float3(p[3],p[7],p[11]);
    const float3 ray=make_float3(p[0]*a+p[1]*b+p[2],p[4]*a+p[5]*b+p[6],p[8]*a+p[9]*b+p[10]);
    float T=1.f,z=0.f,z3=0.f,median=0.f,med3=0.f,strong=0.f,peak=0.f;
    bool active=alpha>=.5f;
    Sweep broad,thin,tempered;
    __shared__ Stamp atoms[count_tile];
    for(int base=begins[tile];base<last;base+=count_tile){
        if(!__syncthreads_count(active))break;
        if(base+k<last){
            int index=ids[base+k], id=index-camera*n;
            atoms[k]=Stamp{means[index],conic[index],g[id*14+10],depth[index],id};
        }
        __syncthreads();
        int count=min(count_tile,last-base);
        for(int j=0;j<count&&active;++j){
            const Stamp q=atoms[j];
            const float du=x+.5f-q.mean.x,dv=y+.5f-q.mean.y;
            const float power=.5f*(q.Q.x*du*du+q.Q.z*dv*dv)+q.Q.y*du*dv;
            float opacity=fminf(.999f,q.opacity*__expf(-power));
            if(power<0.f||opacity<1.f/255.f)continue;
            const float after=T*(1.f-opacity);
            if(after<=1.e-4f){ active=false; break; }
            const float weight=T*opacity;
            const float centre=intersection(g+14*q.id,o,ray,q.z);
            z+=weight*q.z;
            z3+=weight*centre;
            if(median==0.f&&1.f-after>=.5f*alpha){median=q.z;med3=centre;}
            if(weight>peak){peak=weight;strong=q.z;}
            broad.add(q.z,centre,weight,.14f);
            thin.add(q.z,centre,weight,.055f);
            tempered.add(q.z,centre,sqrtf(T)-sqrtf(after),.14f);
            T=after;
        }
    }
    if(!inside||alpha<.5f)return;
    broad.finish();
    thin.finish();
    tempered.finish();
    float *dst=out+pixel*columns;
    dst[0]=z/alpha;
    dst[1]=z3/alpha;
    dst[2]=median;
    dst[3]=med3;
    dst[4]=strong;
    dst[5]=broad.z;
    dst[6]=broad.intersect;
    dst[7]=thin.intersect;
    dst[8]=tempered.intersect;
    dst[9]=1.f-T;
}
} // namespace

extern "C" int ray_depth(cudaStream_t stream,int frames,int w,int h,int points,int count,
                          const float *g,const float *poses,const float *K,
                          const float2 *mean,const float3 *Q,const float *depth,
                          const int *begins,const int *order,const float *alpha,float *output){
    if(frames<=0||frames>1024||w<=0||h<=0||points<=0||count<0||
        int64_t(frames)*w*h*columns>=INT32_MAX||int64_t(frames)*points>INT32_MAX||
        int64_t(points)*14>=INT32_MAX)return -1;
    if(!count)return 0;
    const dim3 grid((w+15)/16,(h+15)/16,frames);
    trace<<<grid,count_tile,0,stream>>>(Views{poses,K},w,h,points,count,g,mean,Q,depth,begins,order,alpha,output);
    return int(cudaGetLastError());
}
