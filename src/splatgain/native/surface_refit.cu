// Stand-alone ABI for reusing the same optical objective on a frozen source graph.
// The original camera poses, intrinsics, sensor samples and field must be supplied.
#include "visibility.cuh"
#include "consensus.cuh"
#include <cstring>
#include <cstdio>

static_assert(sizeof(sg::Gaussian)==11*sizeof(float));

extern "C" int surface_refit(float* g,const float* pose,const float* cal,const unsigned char* rgb,
                             const uint16_t* depth,int points,int frames,const float* actions,
                             char* error,size_t capacity){
    using namespace sg;
    try{
        ensure(points>0&&points<=2000000&&frames>0&&frames<=1024,"bad dimensions");
        Visibility vis;
        vis.steps=int(actions[0]);vis.weight=actions[1];vis.photo=actions[2];vis.rate=actions[3];
        vis.expand=actions[4];vis.band=actions[5];vis.mask=int(actions[6]);
        int tint_steps=int(actions[7]);
        Consensus c{int(actions[8]),int(actions[9]),actions[10]};
        ensure(vis.steps>=0&&vis.steps<=32&&vis.band>0.f&&vis.expand>0.f&&vis.mask>=0&&vis.mask<4&&
               tint_steps>=0&&tint_steps<=16&&c.steps>=0&&c.steps<=32&&c.mode>=0&&c.mode<=2&&
               c.strength>=0.f&&c.strength<=10.f,"invalid commands");
        KMat K{cal[0],cal[1],cal[2],cal[3]};
        std::vector<Cam> poses(frames);
        for(int i=0;i<frames;i++){
            for(int j=0;j<9;j++)poses[i].a[j]=pose[i*12+j];
            poses[i].t=v3(pose[i*12+9],pose[i*12+10],pose[i*12+11]);
        }
        for(int i=0;i<points;i++){
            ensure(g[11*i+6]>0.f&&g[11*i+7]>=0.f&&g[11*i+7]<=1.f,"invalid kernel");
            g[11*i+6]*=vis.expand;
        }
        Buffer<Gaussian> field(points);field.put(reinterpret_cast<Gaussian*>(g));
        Buffer<Cam> cameras(frames);cameras.put(poses.data());
        Buffer<RGB> colors(frames*PIXELS);colors.put(reinterpret_cast<const RGB*>(rgb));
        Buffer<uint16_t> measurements(frames*PIXELS);measurements.put(depth);
        visibility_fit(field,cameras.ptr,colors.ptr,measurements.ptr,frames,K,vis);
        tint(field,cameras.ptr,colors.ptr,frames,K,tint_steps);
        consensus(field,cameras.ptr,colors.ptr,measurements.ptr,frames,K,c);
        field.get(reinterpret_cast<Gaussian*>(g));
        return 0;
    }catch(const std::exception& e){
        std::snprintf(error,capacity,"%s",e.what());return 1;
    }
}
