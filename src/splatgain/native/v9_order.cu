// Reuse the same ray coordinates, primitives and sorted gsplat tiles.
#include "v8_ray_depth.cu"
namespace {
__global__ void compare_order(Views v,int w,int h,int n,int total,const float *g,
                      const float2 *means,const float3 *conic,const float *depth,
                      const int *begins,const int *ids,const float *range,float *out){
    const int camera=blockIdx.z, k=threadIdx.x;
    const int x=blockIdx.x*width_tile+k%width_tile,y=blockIdx.y*width_tile+k/width_tile;
    const int tile=(camera*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    const int last=tile+1==gridDim.x*gridDim.y*gridDim.z?total:begins[tile+1];
    const bool inside=x<w&&y<h;
    const int pixel=(camera*h+y)*w+x;
    const float reference=inside?range[pixel]:0.f;
    const float *p=v.world_from_view+camera*16;
    const float a=(x+.5f-v.k[2])/v.k[0], b=(y+.5f-v.k[5])/v.k[4];
    const float3 o=make_float3(p[3],p[7],p[11]);
    const float3 ray=make_float3(p[0]*a+p[1]*b+p[2],p[4]*a+p[5]*b+p[6],p[8]*a+p[9]*b+p[10]);
    float T=1.f,mass=0.f,all=0.f,front=0.f,linear=0.f,back=0.f,rFront=0.f,rFlat=0.f;
    float variance=0.f;
    int num=0;
    bool active=reference>0.f;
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
            const float shift=q.z-reference;
            if(shift<-.10f)continue;
            if(shift>.10f){active=false;break;}
            const float du=x+.5f-q.mean.x,dv=y+.5f-q.mean.y;
            const float power=.5f*(q.Q.x*du*du+q.Q.z*dv*dv)+q.Q.y*du*dv;
            float alpha=fminf(.999f,q.opacity*__expf(-power));
            if(power<0.f||alpha<1.f/255.f)continue;
            const float direct=T*alpha;
            const float tilt=fminf(.10f,fmaxf(-.10f,intersection(g+14*q.id,o,ray,q.z)-reference));
            mass+=direct;
            front+=direct*shift;
            rFront+=direct*tilt;
            back=back*(1.f-alpha)+alpha*shift;
            all+=alpha;
            linear+=alpha*shift;
            rFlat+=alpha*tilt;
            variance+=alpha*shift*shift;
            T*=1.f-alpha;
            ++num;
        }
    }
    if(!inside||!num)return;
    float *dst=out+pixel*8;
    dst[0]=front/mass;
    dst[1]=linear/all;
    dst[2]=back/mass;
    dst[3]=rFront/mass;
    dst[4]=rFlat/all;
    dst[5]=fmaxf(0.f,variance/all-dst[1]*dst[1]);
    dst[6]=float(num);
    dst[7]=mass;
}
}
extern "C" int sg_order(cudaStream_t stream,int frames,int w,int h,int points,int count,
                          const float *g,const float *poses,const float *K,
                          const float2 *mean,const float3 *Q,const float *depth,
                          const int *begins,const int *order,const float *range,float *output){
    if(frames<=0||frames>1024||w<=0||h<=0||points<=0||count<0||
        int64_t(frames)*w*h*8>=INT32_MAX||int64_t(frames)*points>INT32_MAX||
        int64_t(points)*14>=INT32_MAX)return -1;
    if(!count)return 0;
    const dim3 grid((w+15)/16,(h+15)/16,frames);
    compare_order<<<grid,count_tile,0,stream>>>(Views{poses,K},w,h,points,count,g,mean,Q,depth,begins,order,range,output);
    return int(cudaGetLastError());
}
