#pragma once
// K has 64-token tiles. Only the scalar utilities and affine workspace are shared with the old 192-token model.
#include "revision_attention.cuh"
#include "k_solve.cuh"
namespace sg::aperture {
namespace rev=sg::revision;
using rev::BF;
using rev::D;
using rev::HEADS;
using rev::HDIM;
using rev::halfword;
using rev::rounded;
using rev::value;
using rev::Linear;
using rev::Normal;
using rev::Layer;
static_assert(T==64 && D==768 && N==2048);

struct Header {
    char magic[8];
    uint32_t mode,seed,parameters,layers;
    Hash source,digest;
};
static_assert(sizeof(Header)==88);
struct Weights {
    Header h{};
    Buffer<uint8_t> bytes;
    Hash hash{};
    const float *position;
    Linear embed[2],choose[2],entry,first,refine,feedback[2],last[2];
    Normal initial,branch[2],middle;
    Layer layers[6];
    explicit Weights(const fs::path& file){
        std::ifstream in(file,std::ios::binary|std::ios::ate);
        ensure(in.good()&&in.tellg()>long(sizeof(Header))&&in.tellg()<90000000,"invalid K file length");
        std::vector<uint8_t> data(static_cast<size_t>(in.tellg()));
        in.seekg(0);
        ensure(bool(in.read(reinterpret_cast<char*>(data.data()),data.size())),"short K file");
        std::memcpy(&h,data.data(),sizeof(h));
        ensure(!std::memcmp(h.magic,"SGKNET01",8)&&h.parameters==43021359&&h.layers==6&&
            h.mode<=4&&(h.seed==11||h.seed==29||h.seed==47),"wrong K network");
        hash=checksum(data.data(),data.size());
        size_t size=data.size()-sizeof(h),offset=0;
        ensure(checksum(data.data()+sizeof(h),size)==h.digest,"bad K payload");
        bytes.reset(size);bytes.put(data.data()+sizeof(h));
        auto take=[&](size_t n){
            ensure(offset+n<=size&&n%4==0,"K payload alignment or length failure");
            auto address=bytes.ptr+offset;offset+=n;
            return address;
        };
        auto linear=[&](int d,int p){
            auto w=reinterpret_cast<const BF*>(take(size_t(d)*p*2));
            auto b=reinterpret_cast<const float*>(take(p*4));
            return Linear{w,b,d,p};
        };
        auto norm=[&](){
            auto w=reinterpret_cast<const float*>(take(D*4));
            auto b=reinterpret_cast<const float*>(take(D*4));
            return Normal{w,b};
        };
        position=reinterpret_cast<const float*>(take(T*D*4));
        embed[0]=linear(CUES,128);embed[1]=linear(128,192);
        choose[0]=linear(ATTR,128);choose[1]=linear(128,64);
        entry=linear(185,D);initial=norm();
        for(auto &l:layers){
            l.before=norm();l.qkv=linear(D,3*D);l.project=linear(D,D);
            l.middle=norm();l.wide=linear(D,4*D);l.narrow=linear(4*D,D);
        }
        branch[0]=norm();first=linear(D,20);
        branch[1]=norm();refine=linear(D,20);
        feedback[0]=linear(48,256);feedback[1]=linear(256,D);middle=norm();
        last[0]=linear(48,128);last[1]=linear(128,7);
        ensure(offset==size,"unused K parameters");
    }
};

__global__ void nonlinear(const float* real,const float* bias,BF* out,int size,int columns){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size){float x=rounded(real[i]+bias[i%columns]);out[i]=halfword(x*sig(x));}
}
__global__ void add_bias(const float *real,const float* bias,float *dst,int size,int columns){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size)dst[i]=rounded(real[i]+bias[i%columns]);
}
__global__ void attend_views(const float* features,const float* cues,const float* query,
                    const float* context,BF* packed,bool pool){
    // Each warp handles one query and one of four optical heads.
    int h=blockIdx.x*4+threadIdx.y;
    int i=h/4,head=h%4,t=threadIdx.x;
    if(head==0){
        packed[185*i+t]=halfword(features[ATTR*i+t]);
        if(t+32<ATTR)packed[185*i+t+32]=halfword(features[ATTR*i+t+32]);
    }
    float qq=query[i*64+head*16+t/2];
    float result=0.f,m=-1.e6f,total=0.f;
    for(int j=0;j<OBS;j++){
        int k=(i*OBS+j);
        const float* sample=context+k*192;
        float key=sample[head*16+t/2];
        float gate=sig(qq+key);
        float product=(t%2==0)?qq*key:0.f;
        #pragma unroll
        for(int shift=16;shift>0;shift>>=1)product+=__shfl_xor_sync(0xffffffff,product,shift);
        if(cues[k*CUES]>.5f){
            float score=pool?0.f:.25f*product;
            float next=fmaxf(m,score),old=expf(m-next),a=expf(score-next);
            total=total*old+a;
            result=result*old+a*gate*sample[64+head*32+t];
            m=next;
        }
    }
    packed[185*i+ATTR+head*32+t]=halfword(total>0.f?result/total:0.f);
}
__global__ void order64(const float *raw,const float *bias,BF *qkv){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N*3*D)return;
    int j=i/(3*D),g=i%(3*D),x=g%D,kind=g/D;
    int k=((j/T*HEADS+x/HDIM)*T+j%T)*HDIM+x%HDIM;
    qkv[kind*N*D+k]=halfword(raw[i]+bias[g]);
}
__global__ void reorder64(const BF *src,BF *dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N*D)return;
    int j=i/D,x=i%D;
    int k=((j/T*HEADS+x/HDIM)*T+j%T)*HDIM+x%HDIM;
    dst[i]=src[k];
}
__global__ void softmax64(const float *score,BF *prob){
    __shared__ float x[T];
    int j=blockIdx.x*T+threadIdx.x,t=threadIdx.x;
    float v=score[j];x[t]=v;__syncthreads();
    for(int k=32;k;k/=2){
        if(t<k)x[t]=fmaxf(x[t],x[t+k]);
        __syncthreads();
    }
    float r=expf(v-x[0]);__syncthreads();
    x[t]=r;__syncthreads();
    for(int k=32;k;k/=2){
        if(t<k)x[t]+=x[t+k];
        __syncthreads();
    }
    prob[j]=halfword(r/x[0]);
}
__global__ void pool64(const BF *qkv,BF *out){
    __shared__ float x[T];
    int t=threadIdx.x;
    int k=(blockIdx.x/HDIM*T+t)*HDIM+blockIdx.x%HDIM;
    float q=rounded(sig(value(qkv[k])));
    float a=rounded(sig(value(qkv[N*D+k])));
    float v=value(qkv[2*N*D+k]);
    x[t]=rounded(a*v);__syncthreads();
    for(int k0=32;k0;k0/=2){
        if(t<k0)x[t]+=x[t+k0];
        __syncthreads();
    }
    out[k]=halfword(rounded(q*v)+rounded(x[0]/T));
}
__global__ void sum(const float *x,float *dest,float scale,int length){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<N*D)dest[i]+=scale*x[i%length];
}
__global__ void concatenate(const float* logits,const float *message,BF *dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N*48)return;
    int k=i/48,m=i%48;
    dst[i]=halfword(m<20?logits[20*k+m]:message[k*28+m-20]);
}
__global__ void output(const float* real,const float* bias,const float* prior,float* dst,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N*count)return;
    int row=i/count,j=i%count;
    dst[i]=(prior?prior[row*20+j]:0.f)+rounded(real[i]+bias[j]);
}

struct Engine {
    rev::Engine w{11};
    Solve solver;
    Buffer<float> hidden{N*D},features{N*OBS*192},q{N*64},first{N*20},final{N*20},decision{N*7};
    void feed(const Linear *part,BF* x,int rows){
        w.multiply(part[0],x,rows);
        int n=rows*part[0].rows;
        nonlinear<<<blocks(n),BLOCK>>>(w.raw.ptr,part[0].b,w.ffn.ptr,n,part[0].rows);
        w.multiply(part[1],w.ffn.ptr,rows);
    }
    void layer(const Layer& l,bool pool){
        auto mm=[&](const Linear& op){w.multiply(op,w.values.ptr,N);};
        rev::normalize<<<N,256>>>(hidden.ptr,l.before,nullptr,w.values.ptr,false);
        mm(l.qkv);
        order64<<<blocks(N*3*D),BLOCK>>>(w.raw.ptr,l.qkv.b,w.qkv.ptr);
        if(pool)pool64<<<G*D,T>>>(w.qkv.ptr,w.ffn.ptr);
        else{
            constexpr int groups=G*HEADS;
            constexpr long long channels=T*HDIM,area=T*T;
            const float scale=.125f,one=1.f,zero=0.f;
            rev::blas(cublasGemmStridedBatchedEx(w.h,CUBLAS_OP_T,CUBLAS_OP_N,T,T,HDIM,&scale,
                  w.qkv.ptr+N*D,CUDA_R_16BF,HDIM,channels,w.qkv.ptr,CUDA_R_16BF,HDIM,channels,
                  &zero,w.score.ptr,CUDA_R_32F,T,area,groups,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            softmax64<<<groups*T,T>>>(w.score.ptr,w.prob.ptr);
            rev::blas(cublasGemmStridedBatchedEx(w.h,CUBLAS_OP_N,CUBLAS_OP_N,HDIM,T,T,&one,
                  w.qkv.ptr+2*N*D,CUDA_R_16BF,HDIM,channels,w.prob.ptr,CUDA_R_16BF,T,area,
                  &zero,w.ffn.ptr,CUDA_R_16BF,HDIM,channels,groups,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        reorder64<<<blocks(N*D),BLOCK>>>(w.ffn.ptr,w.values.ptr);
        mm(l.project);
        rev::activate<<<blocks(N*D),BLOCK>>>(w.raw.ptr,l.project.b,D,N*D,hidden.ptr,nullptr);
        rev::normalize<<<N,256>>>(hidden.ptr,l.middle,nullptr,w.values.ptr,false);
        mm(l.wide);
        rev::activate<<<blocks(N*4*D),BLOCK>>>(w.raw.ptr,l.wide.b,4*D,N*4*D,nullptr,w.ffn.ptr);
        w.multiply(l.narrow,w.ffn.ptr,N);
        rev::activate<<<blocks(N*D),BLOCK>>>(w.raw.ptr,l.narrow.b,D,N*D,hidden.ptr,nullptr);
    }
    void run(const Weights& model,const float* physical,const float* views,const float* optical){
        const bool pool=model.h.mode==1||model.h.mode==3;
        const bool outer=model.h.mode==2||model.h.mode==3;
        const bool deleted=model.h.mode!=4;
        rev::convert_bf<<<blocks(N*OBS*CUES),BLOCK>>>(views,w.values.ptr,N*OBS*CUES);
        feed(model.embed,w.values.ptr,N*OBS);
        add_bias<<<blocks(N*OBS*192),BLOCK>>>(w.raw.ptr,model.embed[1].b,features.ptr,N*OBS*192,192);
        rev::convert_bf<<<blocks(N*ATTR),BLOCK>>>(physical,w.values.ptr,N*ATTR);
        feed(model.choose,w.values.ptr,N);
        add_bias<<<blocks(N*64),BLOCK>>>(w.raw.ptr,model.choose[1].b,q.ptr,N*64,64);
        attend_views<<<N,dim3(32,4)>>>(physical,views,q.ptr,features.ptr,w.values.ptr,pool);
        w.multiply(model.entry,w.values.ptr,N);
        add_bias<<<blocks(N*D),BLOCK>>>(w.raw.ptr,model.entry.b,w.raw.ptr,N*D,D);
        rev::normalize<<<N,256>>>(w.raw.ptr,model.initial,hidden.ptr,nullptr,false);
        sum<<<blocks(N*D),BLOCK>>>(model.position,hidden.ptr,1.f,T*D);
        for(int j=0;j<3;j++)layer(model.layers[j],pool);
        rev::normalize<<<N,256>>>(hidden.ptr,model.branch[0],nullptr,w.values.ptr,false);
        w.multiply(model.first,w.values.ptr,N);
        output<<<blocks(N*20),BLOCK>>>(w.raw.ptr,model.first.b,nullptr,first.ptr,20);
        if(outer)solver.message.zero();
        else solver(optical,first.ptr,deleted);
        concatenate<<<blocks(N*48),BLOCK>>>(first.ptr,solver.message.ptr,w.values.ptr);
        feed(model.feedback,w.values.ptr,N);
        add_bias<<<blocks(N*D),BLOCK>>>(w.raw.ptr,model.feedback[1].b,w.raw.ptr,N*D,D);
        rev::normalize<<<N,256>>>(w.raw.ptr,model.middle,features.ptr,nullptr,false);
        sum<<<blocks(N*D),BLOCK>>>(features.ptr,hidden.ptr,.58f,N*D);
        for(int j=3;j<6;j++)layer(model.layers[j],pool);
        rev::normalize<<<N,256>>>(hidden.ptr,model.branch[1],nullptr,w.values.ptr,false);
        w.multiply(model.refine,w.values.ptr,N);
        output<<<blocks(N*20),BLOCK>>>(w.raw.ptr,model.refine.b,first.ptr,final.ptr,20);
        solver(optical,final.ptr,deleted);
        concatenate<<<blocks(N*48),BLOCK>>>(final.ptr,solver.message.ptr,w.values.ptr);
        feed(model.last,w.values.ptr,N);
        output<<<blocks(N*7),BLOCK>>>(w.raw.ptr,model.last[1].b,final.ptr,decision.ptr,7);
        CUDA(cudaGetLastError());
    }
};

} // namespace sg::aperture
