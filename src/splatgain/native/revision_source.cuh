#pragma once
// Native source catalogue. A split between proposals and decisions keeps all candidates identical.
#include "io.hpp"
#include "geometry.cuh"
#include "source_factors.cu"
#include "revision_incidence.cuh"
#ifdef SG_DETAIL
#include "v4_detail.cuh"
#endif
#include <chrono>

namespace sg::revision {
using Clock=std::chrono::steady_clock;
inline double interval(Clock::time_point a){return std::chrono::duration<double>(Clock::now()-a).count();}
constexpr int GROUPS=192;

__global__ void observe(const Gaussian *g,const Projected *p,const int *ids,const int2 *ranges,
                        int n,float2 *image){
    int c=blockIdx.x;
    int x=c%COLS*TILE+threadIdx.x%TILE;
    int y=c%AREA/COLS*TILE+threadIdx.x/TILE;
    float T=1.f,Z=0.f;
    for(int j=ranges[c].x;j<ranges[c].y;j++){
        int k=ids[j];
        float u=opacity(p[k],g[k%n].alpha,x,y);
        if(u<1.f/255.f)continue;
        float after=T*(1.f-u);
        if(after<.0001f)break;
        Z+=T*u*p[k].depth;T=after;
    }
    image[c/AREA*PIXELS+y*W+x]=make_float2(Z/fmaxf(1.f-T,1.e-10f),1.f-T);
}

#ifdef SG_DETAIL
// Re-render the complement of the entire proposed edit set. An edit cannot be its
// own witness, nor may two simultaneous edits claim each other as a backup.
__global__ void check_reserve(const Gaussian* field,const int* owner,const Cam* cams,
                              const Surface* sensor,const float2* remaining,KMat K,
                              int n,int count,float* ratio){
    int i=blockIdx.x*BLOCK+threadIdx.x;
    if(i>=count||ratio[i]>=1.f)return;
    int src=owner[i]/384,seen=0,safe=0;
    for(int j=0;j<min(n,10);++j){
        int a=cams[src].near[j];
        float3 p=inverse_rotate(cams[a],field[i].p-cams[a].t);
        int loc=pixel(K,p);
        if(loc<0||loc%W==0||loc%W==W-1||loc<W||loc>=PIXELS-W)continue;
        int k=a*PIXELS+loc;
        float z=sensor[k].z;
        if(z<=0||fabsf(z-p.z)>.06f)continue;
        ++seen;
        bool covered=true;
        for(int j=0;j<5;j++){
            int b=k+(j==0?0:j==1?1:j==2?-1:j==3?W:-W);
            float target=sensor[b].z;
            if(target<=0||fabsf(target-p.z)>.06f)continue;
            auto q=remaining[b];
            if(q.y<.5f||fabsf(q.x-target)>.06f)covered=false;
        }
        if(covered)++safe;
    }
    if(safe<2||safe*4<seen*3)ratio[i]=1.f;
}

inline void preserve(Detail& detail,std::vector<Gaussian>& field,const std::vector<int>& owner,
                     const Cam* cams,const Surface* sensor,KMat K,int n,int old){
    std::vector<Gaussian> keep(field.begin(),field.begin()+old);
    for(int i=0;i<old;++i)if(detail.limits[i]<1.f)keep[i].alpha=0.f;
    Buffer<Gaussian> retained(old);retained.put(keep.data());
    Buffer<float2> backup(n*PIXELS);backup.zero();
    auto render=[&](Projected* p,int* ids,int2* ranges,int first,int batch){
        observe<<<batch*AREA,TILE*TILE>>>(retained.ptr,p,ids,ranges,old,backup.ptr+first*PIXELS);
    };
    visit_views<16>(retained,cams,n,K,1,[](int){},render,[](int){});
    Buffer<int> origin(owner.size());origin.put(owner.data());
    Buffer<float> ratios(field.size());ratios.put(detail.limits.data());
    Buffer<Gaussian> original(field.size());original.put(field.data());
    check_reserve<<<blocks(int(field.size())),BLOCK>>>(original.ptr,origin.ptr,cams,sensor,backup.ptr,K,
                                                     n,int(field.size()),ratios.ptr);
    CUDA(cudaGetLastError());ratios.get(detail.limits.data());
    detail.restricted=0;
    for(size_t i=0;i<field.size();++i)if(detail.limits[i]<1.f){
        field[i].width*=detail.limits[i];
        ++detail.restricted;
    }
}
#endif

__global__ void sample_features(const RGB* colors,const Surface *s,float *observation,float *edges,int n){
    int i=blockIdx.x*BLOCK+threadIdx.x;
    if(i>=n)return;
    int x=i%W,y=i%PIXELS/W;
    float lo=s[i].z,hi=lo;
    for(int v=-1;v<=1;v++)for(int u=-1;u<=1;u++){
        if(x+u<0||y+v<0||x+u>=W||y+v>=H)continue;
        float z=s[i+v*W+u].z;
        lo=fminf(lo,z);hi=fmaxf(hi,z);
    }
    edges[i]=fminf(1.f,(hi-lo)/.3f);
    float3 c=convert(colors[i]);
    observation[4*i]=c.x;observation[4*i+1]=c.y;observation[4*i+2]=c.z;
    observation[4*i+3]=s[i].z;
}

HD int source_id(int t,int x,int y){return t*SLOTS+2*((y/10)*16+(x/10));}
HD int tile_pixel(int tile,int pos){return (tile/16*10+pos/10)*W+tile%16*10+pos%10;}

__global__ void reserve(const float2 *already,const Surface *s,const Cam *poses,const RGB *rgb,
                        const float *edge,KMat K,int stride,Gaussian *out,int *where){
    int t=blockIdx.x/GROUPS,b=blockIdx.x%GROUPS,j=threadIdx.x;
    __shared__ float score[128];
    __shared__ int arg[128];
    score[j]=-1.f;arg[j]=j;
    if(j<100){
        int local=tile_pixel(b,j),id=t*PIXELS+local;
        int x=local%W,y=local/W;
        bool in_use=(x%stride==(t+y/stride)%stride&&y%stride==(t/stride+x/stride)%stride);
        float z=s[id].z;
        if(z>0.f&&!in_use){
            float2 q=already[id];
            float missing=clamp(q.y*(q.x-z)/fminf(.15f,.025f+.008f*z*z),0.f,5.f);
            score[j]=missing+3.f*(1.f-clamp(q.y,0.f,1.f))+.4f*edge[id];
        }
    }
    __syncthreads();
    for(int r=64;r;r>>=1){
        if(j<r&&(score[j+r]>score[j]||(score[j+r]==score[j]&&arg[j+r]<arg[j]))){
            score[j]=score[j+r];arg[j]=arg[j+r];
        }
        __syncthreads();
    }
    if(j==0){
        int at=blockIdx.x;
        out[at].width=0.f;where[at]=-1;
        if(score[0]<.45f)return;
        int pixel=tile_pixel(b,arg[0]),id=t*PIXELS+pixel;
        auto pose=poses[t];
        float z=s[id].z;
        float3 center=rotate(pose,ray(K,pixel)*z)+pose.t;
        float3 N=rotate(pose,s[id].normal);
        N=N/sqrtf(fmaxf(1.e-18f,dot(N,N)));
        out[at]={center,N,.94f*z/sqrtf(K.fx*K.fy),.2f,convert(rgb[id])};
        where[at]=id;
    }
}

__global__ void summaries(const float* truth,const float *edges,const Surface *surf,
                          const float* pred,float *features){
    __shared__ float lo[15][128],sq[15][128];
    const int t=blockIdx.x/GROUPS,b=blockIdx.x%GROUPS,j=threadIdx.x;
    if(j<100){
        int k=t*PIXELS+tile_pixel(b,j);
        const auto &s=surf[k];
        float v[15]={truth[4*k],truth[4*k+1],truth[4*k+2],s.normal.x,s.normal.y,s.normal.z,
                     edges[k],float(s.smooth),.25f*s.z,float(s.z>0.f),pred[5*k],pred[5*k+1],
                     pred[5*k+2],pred[5*k+3],pred[5*k+4]};
        #pragma unroll
        for(int q=0;q<15;q++){lo[q][j]=v[q];sq[q][j]=v[q]*v[q];}
    }else{
        #pragma unroll
        for(int q=0;q<15;q++){lo[q][j]=0.f;sq[q][j]=0.f;}
    }
    __syncthreads();
    for(int r=64;r;r>>=1){
        if(j<r){
            #pragma unroll
            for(int q=0;q<15;q++){lo[q][j]+=lo[q][j+r];sq[q][j]+=sq[q][j+r];}
        }
        __syncthreads();
    }
    if(j<15){
        float avg=lo[j][0]*.01f;
        features[blockIdx.x*70+j]=avg;
        features[blockIdx.x*70+j+15]=sqrtf(fmaxf(0.f,sq[j][0]*.01f-avg*avg));
    }
}

__global__ void votes(const Gaussian *g,const int *owner,const Cam *cams,const float *observations,
                      const float *edge,KMat K,int n,int frames,int *counts,float *features){
    int i=blockIdx.x*BLOCK+threadIdx.x;
    if(i>=n)return;
    int tag=owner[i],src=tag/SLOTS;
    const auto& v=g[i];
    float values[14]={};
    int used=0;
    for(int j=0;j<min(frames,MAX_VIEWS)&&used<12;++j){
        int k=cams[src].near[j];
        if(k==src)continue;
        used++;
        float3 p=inverse_rotate(cams[k],v.p-cams[k].t);
        int l=pixel(K,p);
        if(l<0)continue;
        values[0]+=1.f;
        int idx=k*PIXELS+l;
        auto r=observations+4*idx;
        float z=r[3];
        if(z<=0.f)continue;
        float difference=(z-p.z)/fminf(.15f,.025f+.008f*z*z);
        float agree=expf(-.5f*difference*difference),sharp=edge[idx];
        values[1]+=1.f;
        values[2]+=agree;
        values[3]+=sharp*agree;
        values[4]+=float(difference>1.6f);
        values[5]+=float(difference>1.6f)*sharp;
        values[6]+=float(difference < -1.6f);
        values[7]+=agree*(fabsf(v.rgb.x-r[0])+fabsf(v.rgb.y-r[1])+fabsf(v.rgb.z-r[2]))/3.f;
        values[8]=fmaxf(values[8],agree);
    }
    values[9]=v.width*50.f;
    values[10]=v.alpha;values[11]=v.rgb.x;values[12]=v.rgb.y;values[13]=v.rgb.z;
    atomicAdd(counts+tag,1);
    float *start=features+tag/2*70+30+15*(tag%2);
    #pragma unroll
    for(int j=0;j<14;j++)atomicAdd(start+j,j<8?values[j]/used:values[j]);
}

__global__ void means(float *features,const int *counts,int slots){
    int id=blockIdx.x*BLOCK+threadIdx.x;
    if(id>=slots)return;
    float *x=features+id/2*70+30+15*(id%2);
    int n=counts[id];
    if(n>0)for(int j=0;j<14;j++)x[j]/=n;
    x[14]=float(n)/8.f;
}

struct Catalogue {
#ifdef SG_DETAIL
    Detail detail;
#endif
    int frames=0,old=0,stride=4;
    KMat K{};
    std::vector<Gaussian> field;
    std::vector<int> owner,observed;
    Buffer<float> pairs,edit,features;
    // Optional host backing. Only one batch of target-camera rows is live on the GPU.
    std::vector<float> backing;
    bool paged=false,packed=false;
    Incidence incidence;
    Buffer<int> counts;
    double geometric_s=0.,selection_s=0.,factors_s=0.;
    void generate(const RGBD& data,int spacing,KMat calibration,bool reference_pixel=true,bool limited=false,bool compressed=false){
        packed=compressed;
        paged=limited||compressed;
        frames=int(data.cam.size());K=calibration;stride=spacing;
        ensure(frames>=2&&frames<=256&&stride>=3&&stride<=5&&field.empty(),"bad native field size");
        auto begin=Clock::now();
        int n=frames,npx=n*PIXELS;
        int cols=(W+stride-1)/stride,sites=cols*((H+stride-1)/stride);
        Buffer<uint16_t> depth(npx);depth.put(data.depth.data());
        Buffer<Cam> poses(n);poses.put(data.cam.data());
        Buffer<RGB> colors(npx);colors.put(data.colors.data());
        Buffer<Surface> surf(npx);
        Buffer<float> nearest(npx),edge(packed?0:npx),input(packed?0:4*npx);
        geometry<<<blocks(npx),BLOCK>>>(depth.ptr,surf.ptr,nearest.ptr,npx,K);
        if(!packed)sample_features<<<blocks(npx),BLOCK>>>(colors.ptr,surf.ptr,input.ptr,edge.ptr,npx);
        CUDA(cudaGetLastError());
        depth.clear();
        {
            Buffer<Moment> moments(npx);
            Buffer<double> system(n*COEF);system.zero();
            equations<<<dim3(blocks(PIXELS),n),BLOCK>>>(surf.ptr,colors.ptr,poses.ptr,moments.ptr,system.ptr,K);
            Buffer<Twist> step(n);
            solve_camera<<<blocks(n),BLOCK>>>(system.ptr,step.ptr,n);
            Buffer<float4> book(npx);book.zero();
            revise<<<blocks(npx),BLOCK>>>(surf.ptr,poses.ptr,moments.ptr,step.ptr,book.ptr,K,npx);
            Buffer<Gaussian> dense(sites*n);
            candidates<<<blocks(sites*n),BLOCK>>>(surf.ptr,poses.ptr,colors.ptr,moments.ptr,step.ptr,book.ptr,
                              nearest.ptr,dense.ptr,K,n,stride,sites);
            CUDA(cudaGetLastError());
            std::vector<Gaussian> raw(dense.count);
            dense.get(raw.data());
            for(int j=0;j<int(raw.size());++j)if(raw[j].width>0.f){
                int t=j/sites,row=j%sites/cols,col=j%cols;
                int x=col*stride+(t+row)%stride,y=row*stride+(t/stride+col)%stride;
                ensure(x<W&&y<H,"invalid lattice");
                owner.push_back(source_id(t,x,y));field.push_back(raw[j]);observed.push_back(t*PIXELS+y*W+x);
            }
        }
        nearest.clear();
        if(packed){
            edge.reset(npx);input.reset(4*npx);
            sample_features<<<blocks(npx),BLOCK>>>(colors.ptr,surf.ptr,input.ptr,edge.ptr,npx);
            CUDA(cudaGetLastError());
        }
        old=int(field.size());
        ensure(old>0,"no previous surface");
        geometric_s=interval(begin);
        auto prepare=Clock::now();
        {
            Buffer<float2> projection(npx);projection.zero();
            Buffer<Gaussian> initial(old);initial.put(field.data());
            auto consume=[&](Projected *p,int *ids,int2 *ranges,int start,int m){
                observe<<<m*AREA,TILE*TILE>>>(initial.ptr,p,ids,ranges,old,projection.ptr+start*PIXELS);
            };
            // The proposer uses .09 at its own raster size. Only the physical
            // derivative and optical fits use the full-resolution floor /16.
            if(reference_pixel)visit_views<1>(initial,poses.ptr,n,K,1,[](int){},consume,[](int){});
            else visit_views<16>(initial,poses.ptr,n,K,1,[](int){},consume,[](int){});
            Buffer<Gaussian> extra(n*GROUPS);
            Buffer<int> index(n*GROUPS);
            reserve<<<n*GROUPS,128>>>(projection.ptr,surf.ptr,poses.ptr,colors.ptr,edge.ptr,K,stride,extra.ptr,index.ptr);
#ifdef SG_DETAIL
            if(detail.active()){
                detail.propose(poses.ptr,K,n,projection.ptr,extra.ptr,index.ptr);
            }
#endif
            CUDA(cudaGetLastError());
            std::vector<int> positions(index.count);
            std::vector<Gaussian> additions(extra.count);
            index.get(positions.data());extra.get(additions.data());
#ifdef SG_DETAIL_LEAN
            detail.gather(additions);
#endif
            for(int j=0;j<n*GROUPS;++j)if(positions[j]>=0){
                ensure(additions[j].width>0.f,"invalid candidate");
                field.push_back(additions[j]);owner.push_back(2*j+1);observed.push_back(positions[j]);
            }
        }
        colors.clear();
#ifdef SG_DETAIL
        if(detail.active())detail.explain(field,owner,poses.ptr,n,old);
        if(detail.policy==5)preserve(detail,field,owner,poses.ptr,surf.ptr,K,n,old);
#endif
        selection_s=interval(prepare);
        auto factor=Clock::now();
        int points=int(field.size());
        Buffer<Gaussian> scene(points);scene.put(field.data());
        Buffer<int> tags(points);tags.put(owner.data());
        pairs.reset(size_t(n)*n*27);pairs.zero();
        if(paged){
            if(packed)incidence.start(n,SLOTS,std::min(n,VIEWS));
            else backing.resize(size_t(n)*n*SLOTS*8);
            edit.reset(size_t(std::min(n,VIEWS))*n*SLOTS*8);
        }else{
            edit.reset(size_t(n)*n*SLOTS*8);
            edit.zero();
        }
        int area=packed?std::min(n,VIEWS)*PIXELS:npx;
        Buffer<float> predicted(size_t(area)*5);predicted.zero();
        if(packed){features.reset(n*GROUPS*70);features.zero();}
        visit_views(scene,poses.ptr,n,K,1,[](int){},
            [&](Projected *p,int *ids,int2 *ranges,int start,int m){
                size_t off=size_t(start)*n*SLOTS*8;
                if(paged)edit.zero();
                if(packed)predicted.zero();
                linearize<<<m*AREA,TILE*TILE>>>(scene.ptr,poses.ptr+start,tags.ptr,p,ids,ranges,
                       input.ptr+size_t(start)*4*PIXELS,pairs.ptr+size_t(start)*n*27,
                       edit.ptr+(paged?0:off),predicted.ptr+(packed?0:size_t(start)*5*PIXELS),K,points,n,start);
                if(packed){
                    int off_px=start*PIXELS;
                    summaries<<<m*GROUPS,128>>>(input.ptr+4*off_px,edge.ptr+off_px,surf.ptr+off_px,
                                             predicted.ptr,features.ptr+(start*GROUPS)*70);
                    CUDA(cudaGetLastError());
                    incidence.record(edit.ptr,start,m);
                }else if(paged)CUDA(cudaMemcpy(backing.data()+off,edit.ptr,sizeof(float)*m*n*SLOTS*8,
                                          cudaMemcpyDeviceToHost));
            },[](int){});
        if(paged)edit.clear();
        if(packed)incidence.seal();
        else{
            features.reset(n*GROUPS*70);features.zero();
            summaries<<<n*GROUPS,128>>>(input.ptr,edge.ptr,surf.ptr,predicted.ptr,features.ptr);
        }
        counts.reset(n*SLOTS);counts.zero();
        votes<<<blocks(points),BLOCK>>>(scene.ptr,tags.ptr,poses.ptr,input.ptr,edge.ptr,K,points,n,counts.ptr,features.ptr);
        means<<<blocks(n*SLOTS),BLOCK>>>(features.ptr,counts.ptr,n*SLOTS);
        CUDA(cudaGetLastError());
        CUDA(cudaDeviceSynchronize());
        factors_s=interval(factor);
    }
};
} // namespace sg::revision
