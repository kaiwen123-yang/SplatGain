#pragma once
#include "types.cuh"
#include <memory>
#include <climits>

// An allocated entry is one nonzero (target camera, source action) block.
// Its eight FP32 coefficients remain exactly those of source_factors.cu.
// The last six form the signed edge (source, target); a shared rigid step cancels.
namespace sg::revision {
struct Link {
    int key;
    float x[8];
};
static_assert(sizeof(Link)==36);

__global__ void compact_rows(const float* in,int len,int base,Link* out,int* used){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=len)return;
    Link row;
    row.key=base+j;
    bool keep=false;
    #pragma unroll
    for(int k=0;k<8;k++){
        row.x[k]=in[8*j+k];
        keep|=row.x[k]!=0.f;
    }
    if(keep)out[atomicAdd(used,1)]=row;
}

__global__ void expand_rows(const Link* in,int len,int n,int lo,int count,float* dest){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=len)return;
    int action=in[j].key%n-lo;
    if(action<0||action>=count)return;
    int target=in[j].key/n;
    size_t loc=size_t(target*count+action)*8;
    #pragma unroll
    for(int k=0;k<8;k++)dest[loc+k]=in[j].x[k];
}

// D and d were consumed during whitening. Only the six moment coefficients
// are needed in these two products. Accumulate in FP64 before the FP32 solve.
template<bool Transposed>
__global__ void incidence_product(const Link* in,int len,int n,int slots,const float *value,double *out){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=len)return;
    int key=in[j].key;
    int action=key%n, source=action/slots,target=key/n;
    if(source==target)return;
    double sum=0.;
    #pragma unroll
    for(int k=0;k<6;k++){
        int s=(source-1)*6+k,t=(target-1)*6+k;
        double x=in[j].x[2+k];
        if constexpr(Transposed){
            double v=x*value[action];
            if(source)atomicAdd(out+s,v);
            if(target)atomicAdd(out+t,-v);
        }else{
            sum+=x*((source?double(value[s]):0.)-(target?double(value[t]):0.));
        }
    }
    if constexpr(!Transposed)atomicAdd(out+action,sum);
}

__global__ void cast_sum(const double *sum,float* value,int len){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<len)value[j]=float(sum[j]);
}

struct Incidence {
    int frames=0,slots=0,actions=0;
    size_t count=0;
    Buffer<Link> temporary;
    Buffer<int> number;
    Buffer<double> sum;
    std::vector<std::unique_ptr<Buffer<Link>>> part;

    void start(int cameras,int width,int batch){
        ensure(cameras>=2&&width>0&&cameras<=INT_MAX/cameras/width&&part.empty(),"bad incidence shape");
        frames=cameras;slots=width;actions=frames*slots;
        temporary.reset(size_t(batch)*actions);
        number.reset(1);
    }
    void record(const float* input,int first,int views){
        int size=views*actions;
        ensure(first>=0&&first+views<=frames&&size>0&&size_t(size)<=temporary.count,"bad incidence extent");
        number.zero();
        compact_rows<<<blocks(size),BLOCK>>>(input,size,first*actions,temporary.ptr,number.ptr);
        CUDA(cudaGetLastError());
        int used=0;
        number.get(&used);
        ensure(used>=0&&used<=size,"invalid nonzero count");
        if(used){
            auto piece=std::make_unique<Buffer<Link>>(used);
            CUDA(cudaMemcpy(piece->ptr,temporary.ptr,size_t(used)*sizeof(Link),cudaMemcpyDeviceToDevice));
            part.push_back(std::move(piece));
            count+=used;
        }
    }
    void seal(){
        temporary.clear();number.clear();
        sum.reset(std::max(actions,(frames-1)*6));
        ensure(count<=size_t(frames)*actions,"bad stored count");
    }
    void unfold(int begin,int width,float* dest)const{
        ensure(begin>=0&&width>0&&begin+width<=actions,"invalid unfolded columns");
        CUDA(cudaMemset(dest,0,sizeof(float)*size_t(width)*frames*8));
        for(auto& p:part)
            expand_rows<<<blocks(int(p->count)),BLOCK>>>(p->ptr,int(p->count),actions,begin,width,dest);
        CUDA(cudaGetLastError());
    }
    template<bool transpose>void product(const float* value,float* result){
        int len=transpose?(frames-1)*6:actions;
        CUDA(cudaMemset(sum.ptr,0,sizeof(double)*len));
        for(auto& p:part)
            incidence_product<transpose><<<blocks(int(p->count)),BLOCK>>>(p->ptr,int(p->count),actions,
                                                                        slots,value,sum.ptr);
        cast_sum<<<blocks(len),BLOCK>>>(sum.ptr,result,len);
        CUDA(cudaGetLastError());
    }
    void release(){
        part.clear();sum.clear();
    }
};
} // namespace sg::revision
