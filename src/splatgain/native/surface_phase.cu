// Integrate calibrated sensor phases at a FIXED field before making one optical change.
// The reporting renderer is separate from this file.
#include "visibility.cuh"
#include "consensus.cuh"
#include <cstdio>

namespace sg {
__global__ void average_optical(Optical* q,int n,float w){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    auto &s=q[i];
    s.gradient.x*=w;s.gradient.y*=w;
    s.metric=s.metric*w;
    s.rgb.x*=w;s.rgb.y*=w;s.rgb.z*=w;s.rgb.w*=w;
}
__global__ void average_colour(float4* q,int n,float w){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    q[i].x*=w;q[i].y*=w;q[i].z*=w;q[i].w*=w;
}
}

extern "C" int phase_step(float* g,const float* transform,const float* calibrations,
               const unsigned char* rgb,const uint16_t* depth,int count,int frames,int phases,
               int group,int kind,float step,char* error,size_t capacity){
    using namespace sg;
    static_assert(sizeof(Gaussian)==11*sizeof(float));
    try{
        ensure(count>=1&&count<=2000000&&frames>=1&&frames<=512,"invalid map");
        ensure(phases>0&&phases<=32&&group>=1&&phases%group==0,"invalid within-step group");
        ensure((kind==0||kind==1)&&step>0.f&&step<=2.f,"invalid phase model");
        std::vector<Cam> cameras(frames);
        for(int i=0;i<frames;i++){
            for(int j=0;j<9;j++)cameras[i].a[j]=transform[i*12+j];
            cameras[i].t=v3(transform[i*12+9],transform[i*12+10],transform[i*12+11]);
        }
        Buffer<Cam> views(frames);views.put(cameras.data());
        Buffer<Gaussian> field(count);field.put(reinterpret_cast<Gaussian*>(g));
        Buffer<Gaussian> prior(kind==0?count:0);
        Buffer<float3> prior_colour(kind==1?count:0);
        if(kind==0)CUDA(cudaMemcpy(prior.ptr,field.ptr,count*sizeof(Gaussian),cudaMemcpyDeviceToDevice));
        else get_prior<<<blocks(count),BLOCK>>>(field.ptr,prior_colour.ptr,count);
        Buffer<Optical> opt(kind==0?count:0);
        Buffer<float4> col(kind==1?count:0);
        Visibility vis;
        vis.mask=3;vis.rate=step;vis.band=2.f;
        Consensus color{1,2,.4f};
        size_t image=size_t(frames)*PIXELS;
        Buffer<RGB> pixels(image);
        Buffer<uint16_t> sensor(image);
        for(int k=0;k<phases;k++){
            if(k%group==0){
                if(kind==0)opt.zero();else col.zero();
            }
            pixels.put(reinterpret_cast<const RGB*>(rgb)+image*k);
            sensor.put(depth+image*k);
            const float* p=calibrations+4*k;
            KMat K{p[0],p[1],p[2],p[3]};
            visit_views(field,views.ptr,frames,K,1,[](int){},
              [&](Projected* P,int* ids,int2* ranges,int start,int m){
                  if(kind==0)
                      visibility_evidence<<<m*AREA,TILE*TILE>>>(field.ptr,P,ids,ranges,pixels.ptr+start*PIXELS,
                                   sensor.ptr+start*PIXELS,opt.ptr,count,vis);
                  else
                      color_equations<<<m*AREA,TILE*TILE>>>(field.ptr,P,ids,ranges,pixels.ptr+start*PIXELS,
                                   sensor.ptr+start*PIXELS,col.ptr,count,color);
              },[](int){});
            if((k+1)%group==0){
                if(kind==0){
                    average_optical<<<blocks(count),BLOCK>>>(opt.ptr,count,1.f/group);
                    change_optics<<<blocks(count),BLOCK>>>(field.ptr,prior.ptr,opt.ptr,count,vis);
                }else{
                    average_colour<<<blocks(count),BLOCK>>>(col.ptr,count,1.f/group);
                    apply_colour<<<blocks(count),BLOCK>>>(field.ptr,prior_colour.ptr,col.ptr,count);
                }
                CUDA(cudaGetLastError());
            }
        }
        field.get(reinterpret_cast<Gaussian*>(g));
        return 0;
    }catch(const std::exception& e){
        std::snprintf(error,capacity,"%s",e.what());
        return 1;
    }
}
