#include "k_solve.cuh"
#include <cstdio>
extern "C" int k_equations(float *data,float *state,float *message,float *old,float *birth,float *camera,int deleted){
    using namespace sg::aperture;
    try {
        Solve solve;
        solve(data,state,deleted!=0);
        CUDA(cudaMemcpy(message,solve.message.ptr,N*MSG*sizeof(float),cudaMemcpyDeviceToDevice));
        CUDA(cudaMemcpy(old,solve.old.ptr,G*8*sizeof(float),cudaMemcpyDeviceToDevice));
        CUDA(cudaMemcpy(birth,solve.birth.ptr,N*sizeof(float),cudaMemcpyDeviceToDevice));
        CUDA(cudaMemcpy(camera,solve.cam.ptr,6*sizeof(float),cudaMemcpyDeviceToDevice));
        CUDA(cudaDeviceSynchronize());
        return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
