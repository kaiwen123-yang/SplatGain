#include "k_attention.cuh"
#include <cstdio>
extern "C" size_t k_forward(const char* file,int count,const float *attr,const float *views,const float *eq,
                             float *decision,float *init,float *raw,float *old,float *newborn,float *camera){
    using namespace sg::aperture;
    try{
        sg::ensure(count>=1&&count<=128,"unexpected packet count");
        sg::peak=0;
        Engine e;
        Weights w(file);
        for(int j=0;j<count;j++){
            e.run(w,attr+N*j*ATTR,views+N*j*OBS*CUES,eq+N*j*ROW);
            auto copy=[&](float* dst,const float *src,int length){
                CUDA(cudaMemcpyAsync(dst+size_t(j)*length,src,length*sizeof(float),cudaMemcpyDeviceToDevice));
            };
            copy(decision,e.decision.ptr,N*7);
            copy(init,e.first.ptr,N*20);
            copy(raw,e.final.ptr,N*20);
            copy(old,e.solver.old.ptr,G*8);
            copy(newborn,e.solver.birth.ptr,N);
            copy(camera,e.solver.cam.ptr->v,6);
        }
        CUDA(cudaDeviceSynchronize());
        return sg::peak;
    }catch(const std::exception& e){
        std::fprintf(stderr,"%s\n",e.what());
        return 0;
    }
}
