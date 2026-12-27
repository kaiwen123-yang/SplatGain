#pragma once
// Inference for the two three-block halves of Revision. The camera/ray solve runs between them.
// FP32 residuals and normalization, BF16 activations and affine weights, FP32 GEMM accumulation.
#include "io.hpp"
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cublas_v2.h>

namespace sg::revision {
using BF=__nv_bfloat16;
constexpr int D=768,HEADS=12,TOK=192,HDIM=64,CHUNK=12;
static_assert(HEADS*HDIM==D);
inline void blas(cublasStatus_t status){
    if(status!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("BLAS failure "+std::to_string(int(status)));
}
struct Linear { const BF *w{};const float *b{};int cols=0,rows=0; };
struct Normal { const float *w{},*b{}; };
struct Layer { Normal before{},middle{}; Linear qkv{},project{},wide{},narrow{}; };
struct Branch { Linear entry{},head{};Normal first{},last{}; };
struct Metadata {
    char magic[8];
    uint32_t message,kind,seed,features,layers,parameters;
    Hash training,payload;
};
static_assert(sizeof(Metadata)==96);

struct Model {
    Buffer<uint8_t> weights;
    Metadata meta{};
    Hash file{};
    Layer layer[6];
    Branch part[2];
    Model()=default;
    explicit Model(const fs::path& p){load_weights(p);}
    void load_weights(const fs::path& path){
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        ensure(f.good()&&f.tellg()>=long(sizeof(meta))&&f.tellg()<90000000,"invalid network size");
        std::vector<uint8_t> raw(static_cast<size_t>(f.tellg()));
        f.seekg(0);
        ensure(bool(f.read(reinterpret_cast<char*>(raw.data()),raw.size())),"incomplete weight file");
        std::memcpy(&meta,raw.data(),sizeof(meta));
        ensure(std::memcmp(meta.magic,"SGTX0001",8)==0&&meta.features==70&&meta.layers==6,
               "wrong network header");
        ensure((meta.message==29&&meta.parameters==42624786&&meta.kind<4)||
               (meta.message==66&&meta.parameters==42653202&&meta.kind<6),"wrong network size or mode");
        file=checksum(raw.data(),raw.size());
        size_t length=raw.size()-sizeof(meta),offset=0;
        ensure(checksum(raw.data()+sizeof(meta),length)==meta.payload,"invalid payload checksum");
        weights.reset(length);weights.put(raw.data()+sizeof(meta));
        auto take=[&](size_t count){
            ensure(offset+count<=length,"truncated layer");
            auto p=weights.ptr+offset;offset+=count;return p;
        };
        auto affine=[&](int input,int output){
            auto w=reinterpret_cast<const BF*>(take(size_t(input)*output*sizeof(BF)));
            auto b=reinterpret_cast<const float*>(take(output*sizeof(float)));
            return Linear{w,b,input,output};
        };
        auto norm=[&](){
            auto w=reinterpret_cast<const float*>(take(D*sizeof(float)));
            auto b=reinterpret_cast<const float*>(take(D*sizeof(float)));
            return Normal{w,b};
        };
        for(int j=0;j<2;j++){
            part[j].entry=affine(j?meta.message:70,D);
            part[j].first=norm();
        }
        for(auto &q:layer){
            q.before=norm();q.qkv=affine(D,3*D);q.project=affine(D,D);
            q.middle=norm();q.wide=affine(D,4*D);q.narrow=affine(4*D,D);
        }
        for(auto &q:part){q.last=norm();q.head=affine(D,9);}
        ensure(offset==length,"extra network bytes");
    }
};

__device__ inline BF halfword(float v){return __float2bfloat16_rn(v);}
__device__ inline float rounded(float x){return __bfloat162float(halfword(x));}
__device__ inline float value(BF x){return __bfloat162float(x);}
__global__ void convert_bf(const float *src,BF *dst,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)dst[i]=halfword(src[i]);
}
__global__ void activate(float *raw,const float *bias,int width,int n,float *skip,BF *gelu){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float x=rounded(raw[i]+bias[i%width]);
    if(gelu)gelu[i]=halfword(.5f*x*(1.f+erff(.7071067811865475f*x)));
    else if(skip)skip[i]+=x;
    else raw[i]=x;
}
// Each block owns a complete 768-channel token, three values per thread.
__global__ void normalize(const float *in,Normal norm,float *residue,BF *out,bool add){
    __shared__ float temp[256];
    int t=threadIdx.x,base=blockIdx.x*D;
    float x[3];
    #pragma unroll
    for(int j=0;j<3;j++)x[j]=in[base+256*j+t];
    temp[t]=x[0]+x[1]+x[2];__syncthreads();
    for(int k=128;k;k>>=1){
        if(t<k)temp[t]+=temp[t+k];
        __syncthreads();
    }
    float m=temp[0]/D;__syncthreads();
    temp[t]=square(x[0]-m)+square(x[1]-m)+square(x[2]-m);__syncthreads();
    for(int k=128;k;k>>=1){
        if(t<k)temp[t]+=temp[t+k];
        __syncthreads();
    }
    float inv=rsqrtf(temp[0]/D+1.e-5f);
    #pragma unroll
    for(int j=0;j<3;j++){
        int col=t+256*j;
        float y=(x[j]-m)*inv*norm.w[col]+norm.b[col];
        if(out)out[base+col]=halfword(y);
        else residue[base+col]=y+(add?residue[base+col]:0.f);
    }
}

__global__ void arrange(const float *affine,const float *bias,BF *dest,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count*3*D)return;
    int row=i/(3*D),lane=i%(3*D),col=lane%D,version=lane/D;
    int address=((row/TOK*HEADS+col/HDIM)*TOK+row%TOK)*HDIM+col%HDIM;
    dest[version*count*D+address]=halfword(affine[i]+bias[lane]);
}
__global__ void together(const BF *src,BF *out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int row=i/D,col=i%D;
    int k=((row/TOK*HEADS+col/HDIM)*TOK+row%TOK)*HDIM+col%HDIM;
    out[i]=src[k];
}
__global__ void probability(const float *dot_product,BF *result){
    __shared__ float tmp[256];
    int t=threadIdx.x;
    int i=blockIdx.x*TOK+t;
    float x=t<TOK?dot_product[i]:-CUDART_INF_F;
    tmp[t]=x;__syncthreads();
    for(int k=128;k;k>>=1){
        if(t<k)tmp[t]=fmaxf(tmp[t],tmp[t+k]);
        __syncthreads();
    }
    float e=expf(x-tmp[0]);__syncthreads();
    tmp[t]=e;__syncthreads();
    for(int k=128;k;k>>=1){
        if(t<k)tmp[t]+=tmp[t+k];
        __syncthreads();
    }
    if(t<TOK)result[i]=halfword(e/tmp[0]);
}

__global__ void average_pool(const BF *qkv,BF *out,int rows){
    __shared__ float tmp[256];
    int t=threadIdx.x;
    int head=blockIdx.x/HDIM,chan=blockIdx.x%HDIM;
    int slot=(head*TOK+t)*HDIM+chan;
    float q=0.f,k=0.f,v=0.f;
    if(t<TOK){
        q=rounded(1.f/(1.f+expf(-value(qkv[slot]))));
        k=rounded(1.f/(1.f+expf(-value(qkv[slot+rows*D]))));
        v=value(qkv[slot+2*rows*D]);
    }
    tmp[t]=rounded(k*v);__syncthreads();
    for(int j=128;j;j>>=1){
        if(t<j)tmp[t]+=tmp[t+j];
        __syncthreads();
    }
    if(t<TOK)out[slot]=halfword(rounded(q*v)+rounded(tmp[0]/TOK));
}
__global__ void head_value(float *src,const float *bias,float *out,int n){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)out[i]=4.f*tanhf(.25f*rounded(src[i]+bias[i%9]));
}

struct Engine {
    cublasHandle_t h{};
    int batch;
    Buffer<float> raw,score;
    Buffer<BF> values,qkv,ffn,prob;
    explicit Engine(int limit=CHUNK):batch(std::min(limit,CHUNK)){
        ensure(batch>0,"empty attention batch");
        int n=batch*TOK;
        raw.reset(4*n*D);
        score.reset(n*HEADS*TOK);
        values.reset(n*D);qkv.reset(3*n*D);ffn.reset(4*n*D);prob.reset(n*HEADS*TOK);
        blas(cublasCreate(&h));
    }
    ~Engine(){if(h)cublasDestroy(h);}
    void multiply(const Linear &op,BF *x,int n){
        const float one=1.f,zero=0.f;
        blas(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,op.rows,n,op.cols,&one,
                          op.w,CUDA_R_16BF,op.cols,x,CUDA_R_16BF,op.cols,&zero,
                          raw.ptr,CUDA_R_32F,op.rows,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    void attend(int n,bool pool){
        if(pool)average_pool<<<n/TOK*D,256>>>(qkv.ptr,ffn.ptr,n);
        else{
            int groups=n/TOK*HEADS;
            const float scale=.125f,zero=0.f,one=1.f;
            const long long channels=TOK*HDIM,area=TOK*TOK;
            blas(cublasGemmStridedBatchedEx(h,CUBLAS_OP_T,CUBLAS_OP_N,TOK,TOK,HDIM,&scale,
                  qkv.ptr+n*D,CUDA_R_16BF,HDIM,channels,qkv.ptr,CUDA_R_16BF,HDIM,channels,&zero,
                  score.ptr,CUDA_R_32F,TOK,area,groups,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            probability<<<groups*TOK,256>>>(score.ptr,prob.ptr);
            blas(cublasGemmStridedBatchedEx(h,CUBLAS_OP_N,CUBLAS_OP_N,HDIM,TOK,TOK,&one,
                  qkv.ptr+n*D*2,CUDA_R_16BF,HDIM,channels,prob.ptr,CUDA_R_16BF,TOK,area,&zero,
                  ffn.ptr,CUDA_R_16BF,HDIM,channels,groups,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        together<<<blocks(n*D),BLOCK>>>(ffn.ptr,values.ptr,n*D);
    }
    // Inputs, hidden state and logits are device arrays, never read from a file inside forward.
    void run(const Model& model,int part,const float *x,float *state,float *logits,int frames,
             float *capture=nullptr){
        ensure((part==0||part==1)&&frames>=1&&frames<=512,"unexpected branch or frame count");
        auto& branch=model.part[part];
        for(int start=0;start<frames;start+=batch){
            int n=std::min(frames-start,batch)*TOK;
            float* hidden=state+size_t(start)*TOK*D;
            int dim=branch.entry.cols;
            convert_bf<<<blocks(n*dim),BLOCK>>>(x+size_t(start)*TOK*dim,values.ptr,n*dim);
            multiply(branch.entry,values.ptr,n);
            activate<<<blocks(n*D),BLOCK>>>(raw.ptr,branch.entry.b,D,n*D,nullptr,nullptr);
            normalize<<<n,256>>>(raw.ptr,branch.first,hidden,nullptr,part!=0);
            for(int idx=part*3;idx<part*3+3;idx++){
                const auto &unit=model.layer[idx];
                normalize<<<n,256>>>(hidden,unit.before,nullptr,values.ptr,false);
                multiply(unit.qkv,values.ptr,n);
                arrange<<<blocks(3*n*D),BLOCK>>>(raw.ptr,unit.qkv.b,qkv.ptr,n);
                attend(n,model.meta.kind==2);
                multiply(unit.project,values.ptr,n);
                activate<<<blocks(n*D),BLOCK>>>(raw.ptr,unit.project.b,D,n*D,hidden,nullptr);
                normalize<<<n,256>>>(hidden,unit.middle,nullptr,values.ptr,false);
                multiply(unit.wide,values.ptr,n);
                activate<<<blocks(n*4*D),BLOCK>>>(raw.ptr,unit.wide.b,4*D,n*4*D,nullptr,ffn.ptr);
                multiply(unit.narrow,ffn.ptr,n);
                activate<<<blocks(n*D),BLOCK>>>(raw.ptr,unit.narrow.b,D,n*D,hidden,nullptr);
                if(capture)CUDA(cudaMemcpy(capture+size_t(idx*frames+start)*TOK*D,
                                         hidden,size_t(n)*D*sizeof(float),cudaMemcpyDeviceToHost));
            }
            normalize<<<n,256>>>(hidden,branch.last,nullptr,values.ptr,false);
            multiply(branch.head,values.ptr,n);
            head_value<<<blocks(n*9),BLOCK>>>(raw.ptr,branch.head.b,logits+size_t(start)*TOK*9,n*9);
            CUDA(cudaGetLastError());
        }
    }
};
} // namespace sg::revision
