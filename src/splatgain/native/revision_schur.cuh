#pragma once
#include "revision_attention.cuh"
#include "revision_source.cuh"
#include <cusolverDn.h>

// Global elimination on source and target cameras. The first 6-DoF block is fixed exactly.
// U^T is in column-major order. R^T=L^{-1}U^T overwrites it in place.
namespace sg::revision {
struct Local {
    float d0,d1,g0,g1,aa,ab,bb,scale;
};

__global__ void camera_blocks(const float *pairs,float *H,float *rhs,int frames){
    int m=(frames-1)*6;
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=m*m)return;
    int r=k%m,c=k/m,s=1+r/6,t=1+c/6,a=r%6,b=c%6;
    int i=max(a,b),j=min(a,b),off=i*(i+1)/2+j;
    if(s==t){
        double value=0.,linear=0.;
        for(int q=0;q<frames;q++)if(q!=s){
            auto left=pairs+27*(s*frames+q);
            auto right=pairs+27*(q*frames+s);
            value+=double(left[off])+right[off];
            if(a==b)linear+=double(right[21+a])-left[21+a];
        }
        if(r==c){
            value+=1.+.09*fmax(0.,value);
            rhs[r]=float(linear);
        }
        H[k]=float(value);
    }else H[k]=-pairs[27*(s*frames+t)+off]-pairs[27*(t*frames+s)+off];
}

__global__ void source_matrix(const float *edits,float *columns,int n,int m,int begin=0){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n*m)return;
    int action=k/m,t=1+(k%m)/6,j=k%m%6;
    float x=0.f;
    if(t==(begin+action)/SLOTS){
        for(int v=0;v<=m/6;v++)if(v!=t)x+=edits[(v*n+action)*8+2+j];
    }else x=-edits[(t*n+action)*8+2+j];
    columns[k]=x;
}

__global__ void source_cost(const float *edits,float *terms,float *raw,float *diag,int frames,int n){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    double d=0.,g=0.;
    for(int t=0;t<frames;t++){
        d+=edits[(t*n+j)*8];g+=edits[(t*n+j)*8+1];
    }
    float D=fmaxf(0.f,float(d)),reg=1.f+.09f*D;
    diag[j]=D+reg;
    raw[j]=float(g);
    terms[j]=float(g)-((j&1)?.25f*reg:0.f);
}

__global__ void local_blocks(const float *R,const float *terms,const float *raw,const float *diag,
                             float *features,Local *out,int m){
    __shared__ float3 acc[128];
    int j=blockIdx.x,i=threadIdx.x;
    float3 sum=zero();
    const float *row=R+2*j*m;
    for(int q=i;q<m;q+=128){
        float a=row[q],b=row[m+q];
        sum=sum+v3(a*a,a*b,b*b);
    }
    acc[i]=sum;__syncthreads();
    for(int k=64;k;k>>=1){
        if(i<k)acc[i]=acc[i]+acc[i+k];
        __syncthreads();
    }
    if(i)return;
    auto v=acc[0];
    float *f=features+j*70+60;
    for(int h=0;h<2;h++){
        f[h]=log1pf(diag[j*2+h]);
        f[h+2]=asinhf(terms[j*2+h]);
        f[h+4]=asinhf(raw[j*2+h]);
    }
    f[6]=asinhf(v.x);f[7]=f[8]=asinhf(v.y);f[9]=asinhf(v.z);
    out[j]={diag[2*j],diag[2*j+1],terms[2*j],terms[2*j+1],
            v.x,v.y,v.z,.05f*(diag[2*j]+diag[2*j+1])+.25f};
}

HD float old_level(int k){return .45f*(k/3);}
HD float new_level(int k){return k%3==0?-.25f:(k%3==1?0.f:.75f);}
HD float energy(const Local& q,int k,bool coupled,float x,float y){
    float s=old_level(k),t=new_level(k);
    float first=q.d0-(coupled?q.aa:0.f);
    float second=q.d1-(coupled?q.bb:0.f);
    return .5f*(s*s*first+t*t*second)-(coupled?q.ab*s*t:0.f)-(q.g0+x)*s-(q.g1+y)*t;
}
HD bool allowed(const int *count,int k){
    return (k/3==0||count[0]>0)&&(k%3==0||count[1]>0);
}

__global__ void preference(const Local *cells,const int *count,const float *logits,
                           float *action,float *prob,int total,bool coupled){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total)return;
    Local q=cells[i];
    float best=-CUDART_INF_F,v[9];
    float baseline=energy(q,0,coupled,0.f,0.f);
    #pragma unroll
    for(int k=0;k<9;k++){
        float p=(energy(q,k,coupled,0.f,0.f)-baseline)/q.scale;
        v[k]=allowed(count+2*i,k)?(logits[i*9+k]-p)/.4f:-CUDART_INF_F;
        best=fmaxf(best,v[k]);
    }
    float w=0.f,s=0.f,t=0.f;
    #pragma unroll
    for(int k=0;k<9;k++){
        v[k]=expf(v[k]-best);
        w+=v[k];s+=v[k]*old_level(k);t+=v[k]*new_level(k);
    }
    action[2*i]=s/w;action[2*i+1]=t/w;
    for(int k=0;k<9;k++)prob[i*9+k]=v[k]/w;
}

__global__ void camera_message(const Local *cells,const float *choice,const float *prob,
                               float *drive,float *messages,int total,int dim,bool coupled,
                               bool response,bool silence){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total)return;
    Local q=cells[i];
    float s=choice[2*i],t=choice[2*i+1];
    float x=drive[2*i]-q.aa*s-q.ab*t;
    float y=drive[2*i+1]-q.ab*s-q.bb*t;
    // Both halves of the physical response are used by the final joint solve.
    drive[2*i]=x;drive[2*i+1]=y;
    float *m=messages+i*dim;
    if(silence){for(int j=0;j<dim;j++)m[j]=0.f;return;}
    float original=energy(q,0,coupled,0.f,0.f);
    for(int j=0;j<9;j++){
        m[j]=prob[9*i+j];
        m[11+j]=asinhf((energy(q,j,coupled,0.f,0.f)-original)/q.scale);
        float delta=-(x*old_level(j)+y*(new_level(j)+.25f))/q.scale;
        m[20+j]=response?asinhf(32.f*delta):0.f;
    }
    m[9]=s;m[10]=t;
}

__global__ void submit(const Local *cells,const int *counts,const float *first,const float *last,
                       const float *drive,const float *price,float *choice,float *margin,int total){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total)return;
    Local q=cells[i];
    float best=-CUDART_INF_F,next=-CUDART_INF_F;
    int selected=0;
    float base=energy(q,0,true,drive[2*i],drive[2*i+1]);
    #pragma unroll
    for(int j=0;j<9;j++)if(allowed(counts+2*i,j)){
        int k=i*9+j;
        float prior=first[k]+last[k]+(price?6.f*price[k]:0.f);
        float e=energy(q,j,true,drive[2*i],drive[2*i+1]);
        float score=prior-(e-base)/q.scale;
        if(score>best){next=best;best=score;selected=j;}
        else next=fmaxf(next,score);
    }
    choice[2*i]=old_level(selected);
    choice[2*i+1]=new_level(selected);
    margin[i]=isfinite(next)?best-next:1.e9f;
}

inline void solve_ok(cusolverStatus_t code){
    if(code!=CUSOLVER_STATUS_SUCCESS)throw std::runtime_error("solver error "+std::to_string(int(code)));
}
struct SolverHandle {
    cusolverDnHandle_t handle{};
    SolverHandle(){solve_ok(cusolverDnCreate(&handle));}
    ~SolverHandle(){if(handle)cusolverDnDestroy(handle);}
};

struct Board {
    int frames,tiles,m,n,window;
    std::vector<float> saved;
    Buffer<float> lower,right,columns,drive,action,prob,work,margin,twist;
    Buffer<Local> local;
    const int *counts;
    cublasHandle_t blas_handle;
    Incidence *matrix=nullptr;
    explicit Board(Catalogue &catalogue,cublasHandle_t h)
       :frames(catalogue.frames),tiles(frames*GROUPS),m((frames-1)*6),n(2*tiles),lower(m*m),
        window(catalogue.paged?std::min(n,6144):n),
        right(m),columns(size_t(window)*m),drive(n),action(n),prob(tiles*9),work(m),margin(tiles),
        twist(m+6),local(tiles),counts(catalogue.counts.ptr),blas_handle(h){
        if(catalogue.packed)matrix=&catalogue.incidence;
        const float one=1.f,negative=-1.f;
        SolverHandle solver;
        camera_blocks<<<blocks(m*m),BLOCK>>>(catalogue.pairs.ptr,lower.ptr,right.ptr,frames);
        Buffer<float> terms(window),raw(window),diag(window);
        CUDA(cudaGetLastError());
        catalogue.pairs.clear();
        Buffer<int> status(1);
        int size=0;
        solve_ok(cusolverDnSpotrf_bufferSize(solver.handle,CUBLAS_FILL_MODE_LOWER,m,lower.ptr,m,&size));
        Buffer<float> scratch(size);
        solve_ok(cusolverDnSpotrf(solver.handle,CUBLAS_FILL_MODE_LOWER,m,lower.ptr,m,
                                  scratch.ptr,size,status.ptr));
        int info=0;
        status.get(&info);
        ensure(info==0,"camera precision is not positive definite");
        blas(cublasStrsv(h,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,CUBLAS_DIAG_NON_UNIT,
                          m,lower.ptr,m,right.ptr,1));
        if(catalogue.paged){
            if(!matrix){
                ensure(catalogue.backing.size()==size_t(n)*frames*8,"missing host action rows");
                if(window<n)saved.resize(size_t(n)*m);
            }
            catalogue.edit.reset(size_t(window)*frames*8);
        }
        for(int begin=0;begin<n;begin+=window){
            int count=std::min(window,n-begin);
            ensure((begin%2)==0&&(count%2)==0,"split action pair");
            if(matrix)matrix->unfold(begin,count,catalogue.edit.ptr);
            else if(catalogue.paged){
                size_t width=sizeof(float)*8*count;
                CUDA(cudaMemcpy2D(catalogue.edit.ptr,width,catalogue.backing.data()+8*begin,
                                  sizeof(float)*8*n,width,frames,cudaMemcpyHostToDevice));
            }
            source_matrix<<<blocks(count*m),BLOCK>>>(catalogue.edit.ptr,columns.ptr,count,m,begin);
            source_cost<<<blocks(count),BLOCK>>>(catalogue.edit.ptr,terms.ptr,raw.ptr,diag.ptr,frames,count);
            CUDA(cudaGetLastError());
            blas(cublasStrsm(h,CUBLAS_SIDE_LEFT,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,CUBLAS_DIAG_NON_UNIT,
                              m,count,&one,lower.ptr,m,columns.ptr,m));
            blas(cublasSgemv(h,CUBLAS_OP_T,m,count,&negative,columns.ptr,m,right.ptr,1,&one,terms.ptr,1));
            local_blocks<<<count/2,128>>>(columns.ptr,terms.ptr,raw.ptr,diag.ptr,
                                            catalogue.features.ptr+(begin/2)*70,local.ptr+begin/2,m);
            CUDA(cudaGetLastError());
            if(!matrix&&window<n)CUDA(cudaMemcpy(saved.data()+size_t(m)*begin,columns.ptr,
                                        size_t(count)*m*sizeof(float),cudaMemcpyDeviceToHost));
        }
        catalogue.edit.clear();
        if(matrix)columns.clear();
        std::vector<float>().swap(catalogue.backing);
    }

    template<class Operation> void traverse(Operation op){
        for(int begin=0;begin<n;begin+=window){
            int count=std::min(window,n-begin);
            if(window<n)CUDA(cudaMemcpy(columns.ptr,saved.data()+size_t(m)*begin,
                                        size_t(count)*m*sizeof(float),cudaMemcpyHostToDevice));
            op(begin,count);
        }
    }

    void middle(const Metadata &meta,const float *first,float *messages,bool mute){
        const float one=1.f,zero=0.f;
        bool initial=meta.message!=29||meta.kind!=1;
        preference<<<blocks(tiles),BLOCK>>>(local.ptr,counts,first,action.ptr,prob.ptr,tiles,initial);
        if(matrix){
            matrix->product<true>(action.ptr,work.ptr);
            blas(cublasStrsv(blas_handle,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,CUBLAS_DIAG_NON_UNIT,
                             m,lower.ptr,m,work.ptr,1));
            blas(cublasStrsv(blas_handle,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_T,CUBLAS_DIAG_NON_UNIT,
                             m,lower.ptr,m,work.ptr,1));
            matrix->product<false>(work.ptr,drive.ptr);
        }else{
        traverse([&](int start,int count){
            blas(cublasSgemv(blas_handle,CUBLAS_OP_N,m,count,&one,columns.ptr,m,
                              action.ptr+start,1,start?&one:&zero,work.ptr,1));
        });
        traverse([&](int start,int count){
            blas(cublasSgemv(blas_handle,CUBLAS_OP_T,m,count,&one,columns.ptr,m,
                              work.ptr,1,&zero,drive.ptr+start,1));
        });
        }
        bool send=meta.kind!=1&&meta.kind!=5;
        camera_message<<<blocks(tiles),BLOCK>>>(local.ptr,action.ptr,prob.ptr,drive.ptr,messages,tiles,
                 meta.message,initial,send,mute||meta.kind==3);
        CUDA(cudaGetLastError());
    }
    void finish(const float *first,const float *last,const float *price=nullptr){
        submit<<<blocks(tiles),BLOCK>>>(local.ptr,counts,first,last,drive.ptr,price,action.ptr,margin.ptr,tiles);
        CUDA(cudaGetLastError());
        const float one=1.f,negative=-1.f;
        CUDA(cudaMemset(twist.ptr,0,6*sizeof(float)));
        CUDA(cudaMemcpy(twist.ptr+6,right.ptr,m*sizeof(float),cudaMemcpyDeviceToDevice));
        if(matrix){
            matrix->product<true>(action.ptr,work.ptr);
            blas(cublasStrsv(blas_handle,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,CUBLAS_DIAG_NON_UNIT,
                             m,lower.ptr,m,work.ptr,1));
            blas(cublasSaxpy(blas_handle,m,&negative,work.ptr,1,twist.ptr+6,1));
            matrix->release();
        }else traverse([&](int start,int count){
            blas(cublasSgemv(blas_handle,CUBLAS_OP_N,m,count,&negative,columns.ptr,m,action.ptr+start,1,
                              &one,twist.ptr+6,1));
        });
        blas(cublasStrsv(blas_handle,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_T,CUBLAS_DIAG_NON_UNIT,
                          m,lower.ptr,m,twist.ptr+6,1));
    }
};
} // namespace sg::revision
