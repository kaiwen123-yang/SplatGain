#pragma once
// Write-only optical evidence at the actual 160 by 120 mapping grid.
#include "k_attention.cuh"
#include "colour.cuh"
#include "../v7_virtual.cu"
namespace sg::aperture {
constexpr int ADJ=14;
static_assert(TILE*TILE==T);
struct Support { __half x[9]; };
struct Point {float p[16],rear[3];int id;};
struct Edit {float strength,weight;};

__device__ inline float grey(RGB p){
    return (.25f*p.r+.55f*p.g+.20f*p.b)/255.f;
}
__device__ inline float difference(float3 u,float3 v){
    return (fabsf(u.x-v.x)+fabsf(u.y-v.y)+fabsf(u.z-v.z))/3.f;
}
__global__ void convert_depth(const uint16_t* src,float* dst,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)dst[i]=depth(src[i]);
}
__global__ void background(int count,int begin,const float* p,const Key* rows,
         const int* near,const RGB* rgb,float4* extra){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=count)return;
    int frame=k/PIXELS,pixel=k%PIXELS;
    const float *v=p+k*16;
    float z=v[5];
    float3 color=zero();int hits=0;
    for(int j=0;z>0.f&&j<ADJ;j++){
        int slot=frame*ADJ+j;
        Key r=rows[slot*PIXELS+pixel];
        if(r!=~Key(0)&&fabsf(float(r>>32)*1.e-5f-z)<fminf(.055f,.011f+.004f*z*z)){
            int at=near[(begin+frame)*ADJ+j]*PIXELS+int(r&0xffffffffull);
            color=color+convert(rgb[at]);++hits;
        }
    }
    if(hits>0)color=color/float(hits);
    float risk=hits>=2?difference(color,convert(rgb[begin*PIXELS+k])):-1.f;
    extra[k]=make_float4(color.x,color.y,color.z,risk);
}
__global__ void witnesses(int count,const float* d,const RGB *rgb,const float* p,const float4* aux,Support* info){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=count)return;
    int x=k%W,y=(k/W)%H;
    const float *v=p+k*16;
    float max_error=0.f,max_z=0.f;
    bool missing=false;
    for(int j=-7;j<=7;j++){
        int r=y+j;if(r<0||r>=H)continue;
        for(int i=-7;i<=7;i++){
            if(x+i<0||x+i>=W)continue;
            int a=k+j*W+i;
            float z=d[a];
            max_z=fmaxf(max_z,z);
            if(abs(i)<=5&&abs(j)<=5&&z<.30f)missing=true;
            if(abs(i)<=4&&abs(j)<=4)max_error=fmaxf(max_error,aux[a].w);
        }
    }
    float db=aux[k].w;
    float dc=difference(convert(rgb[k]),v3(v[13],v[14],v[15]));
    float level=sig((.065f-db)/.018f);
    float relative=clamp(db/(max_error+.018f),0.f,1.f);
    float prefer=level*(.68f*sig((.49f-relative)/.12f)+.32f*sig((dc-v[11]-db+.01f)/.025f));
    float values[9]={v[2],float(db>=0.f),float(missing),float(max_z>v[2]+.1f),
                      db,dc,max_error,prefer,fmaxf(0.f,max_error-db)};
    for(int j=0;j<9;j++)info[k].x[j]=__float2half_rn(values[j]);
}
__global__ void active_tiles(const float *field,float *quality,int begin){
    int tile=blockIdx.x,view=tile/AREA;
    int x=tile%COLS*TILE+threadIdx.x%TILE,y=(tile%AREA)/COLS*TILE+threadIdx.x/TILE;
    const float *p=field+(view*PIXELS+y*W+x)*16;
    bool pair=p[2]>.3f&&p[5]>p[2]+.1f;
    float energy=.50f+fminf(p[11]*10.f,1.f)+.25f*(p[10]>.01f&&p[3]>1.f)+.1f*fminf(p[6],6.f);
    __shared__ float scores[T];
    int j=threadIdx.x;
    scores[j]=pair?energy:0.f;__syncthreads();
    for(int step=T/2;step;step/=2){
        if(j<step)scores[j]+=scores[j+step];
        __syncthreads();
    }
    if(!j){
        unsigned a=unsigned(tile%AREA)*1664525u+unsigned(begin+view+37)*1013904223u;
        float r=float(a&65535u)/65536.f;
        quality[tile]=((scores[0]>0.f?.35f:0.f)+scores[0]/T)*(.6f+.4f*r)+.0001f*r;
    }
}
__global__ void select_tiles(const float* quality,const float* p,const float4* aux,Point* out){
    int b=blockIdx.x,t=threadIdx.x;
    __shared__ float score[512];
    __shared__ int idx[512],chosen[G];
    float val=t<AREA?quality[b*AREA+t]:-1.f;
    for(int k=0;k<G;k++){
        score[t]=val;idx[t]=t;__syncthreads();
        for(int step=256;step;step/=2){
            if(t<step&&(score[t+step]>score[t]||(score[t+step]==score[t]&&idx[t+step]<idx[t]))){
                score[t]=score[t+step];idx[t]=idx[t+step];
            }
            __syncthreads();
        }
        if(idx[0]==t)val=-1.f;
        if(!t)chosen[k]=idx[0];
        __syncthreads();
    }
    for(int i=t;i<N;i+=512){
        int tile=chosen[i/T];
        int id=(tile/COLS*TILE+i%T/TILE)*W+tile%COLS*TILE+i%TILE;
        int a=b*PIXELS+id;
        Point &v=out[b*N+i];v.id=id;
        for(int k=0;k<16;k++)v.p[k]=p[16*a+k];
        v.rear[0]=aux[a].x;v.rear[1]=aux[a].y;v.rear[2]=aux[a].z;
    }
}
__global__ void cues_k(int frame,const Cam *poses,const int* near,const Point* sites,KMat K,
                          const Support* info,const float* depth,const RGB* rgb,float* output){
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=N*OBS)return;
    int i=index/OBS;int j=near[frame*ADJ+index%OBS];
    const Point& site=sites[i];
    const Cam& a=poses[frame];
    const Cam& b=poses[j];
    float *result=output+index*CUES;
    float3 u=ray(K,site.id);
    float3 local=inverse_rotate(b,a.t-b.t),dir=inverse_rotate(b,rotate(a,u));
    float uv[2][2];bool both=true;
    for(int l=0;l<2;l++){
        float z=site.p[l?5:2];
        float3 v=local+dir*z;
        float x=K.fx*v.x/fmaxf(.05f,v.z)+K.cx,y=K.fy*v.y/fmaxf(.05f,v.z)+K.cy;
        bool ok=x>=3.f&&x<W-4&&y>=3.f&&y<H-4&&v.z>.2f&&z>.2f;
        uv[l][0]=x;uv[l][1]=y;
        float *dst=result+l*27;
        if(!ok){
            for(int k=0;k<27;k++)dst[k]=0.f;
            both=false;continue;
        }
        int col=__float2int_rn(x),r=__float2int_rn(y),at=j*PIXELS+r*W+col;
        float d=depth[at];
        bool valid=d>=.30f&&d<=8.f;
        float3 c=convert(rgb[at]);
        const Support& s=info[at];
        bool active=__half2float(s.x[1])>.5f&&fabsf(__half2float(s.x[0])-v.z)<.065f;
        dst[0]=1.f;dst[1]=valid;dst[2]=valid?asinhf(40.f*(d-v.z)):0.f;
        dst[3]=valid&&d-v.z>.1f;dst[4]=valid&&v.z-d>.1f;
        dst[5]=difference(c,v3(site.p[13],site.p[14],site.p[15]));
        dst[6]=active;dst[7]=__half2float(s.x[2]);dst[8]=__half2float(s.x[3]);
        dst[9]=c.x;dst[10]=c.y;dst[11]=c.z;
        float center=grey(rgb[at]);
        constexpr int offset[8]={-2,2,-2*W,2*W,-3,3,-3*W,3*W};
        for(int k=0;k<8;k++)dst[12+k]=grey(rgb[at+offset[k]])-center;
        for(int k=0;k<5;k++)dst[20+k]=active?__half2float(s.x[4+k]):0.f;
        dst[25]=(x-col)*2.f;dst[26]=(y-r)*2.f;
    }
    for(int k=0;k<2;k++)result[54+k]=both?asinhf((uv[1][k]-uv[0][k])*.125f):0.f;
    float3 diff=inverse_rotate(a,b.t-a.t);
    result[56]=asinhf(4.f*diff.x);result[57]=asinhf(4.f*diff.y);result[58]=asinhf(4.f*diff.z);
}
struct Observations {
    Buffer<Cam> poses;
    Buffer<RGB> rgb;
    Buffer<float> metres;
    Buffer<int> adj;
    Buffer<Point> picked;
    Buffer<Support> support;
    KMat K;
    explicit Observations(const RGBD& input,KMat k):K(k){
        int n=int(input.cam.size()),size=n*PIXELS;
        ensure(n>ADJ&&n<=256,"native K requires 15 to 256 writes");
        poses.reset(n);poses.put(input.cam.data());
        rgb.reset(size);rgb.put(input.colors.data());
        metres.reset(size);
        Buffer<uint16_t> raw(size);raw.put(input.depth.data());
        convert_depth<<<blocks(size),BLOCK>>>(raw.ptr,metres.ptr,size);
        adj.reset(n*ADJ);
        std::vector<int> ids;std::vector<float> transform;
        std::vector<float3> eyes;std::vector<int> left;
        for(int i=0;i<n;i++){
            const Cam& a=input.cam[i];
            eyes.push_back(a.t);left.push_back(i);
            std::vector<std::pair<float,int>> cost;
            for(int j=0;j<n;j++)if(j!=i){
                const Cam& b=input.cam[j];
                float exposure=1.f-(a.a[2]*b.a[2]+a.a[5]*b.a[5]+a.a[8]*b.a[8]);
                float3 diff=b.t-a.t;
                cost.emplace_back(sqrtf(dot(diff,diff))+1.2f*exposure,j);
            }
            std::partial_sort(cost.begin(),cost.begin()+ADJ,cost.end());
            for(int l=0;l<ADJ;l++){
                int j=cost[l].second;
                const Cam& b=input.cam[j];
                ids.push_back(j);
                for(int c=0;c<4;c++){
                    float3 r=c==3?b.t-a.t:v3(b.a[c],b.a[c+3],b.a[c+6]);
                    float3 v=inverse_rotate(a,r);
                    transform.insert(transform.end(),{v.x,v.y,v.z});
                }
            }
        }
        adj.put(ids.data());
        Buffer<float> rigid(transform.size());rigid.put(transform.data());
        Buffer<int> ref(n);ref.put(left.data());
        Buffer<float3> centers(n);centers.put(eyes.data());
        Buffer<float> calibration(4);
        static_assert(sizeof(KMat)==4*sizeof(float));
        calibration.put(&K.fx);
        picked.reset(N*n);support.reset(size);
        constexpr int M=5;
        Buffer<Key> visits(size_t(PIXELS)*ADJ*M);
        Buffer<float> layers(size_t(PIXELS)*M*16),score(AREA*M);
        Buffer<float4> aux(PIXELS*M);
        for(int start=0;start<n;start+=M){
            int B=std::min(M,n-start),count=B*PIXELS;
            CUDA(cudaMemset(visits.ptr,0xff,count*ADJ*sizeof(Key)));
            layers.zero();
            int status=::virtual_views(B,H,W,ADJ,adj.ptr+start*ADJ,rigid.ptr+start*ADJ*12,
               calibration.ptr,metres.ptr,reinterpret_cast<unsigned char*>(rgb.ptr),ref.ptr+start,
               reinterpret_cast<float*>(centers.ptr),visits.ptr,layers.ptr,nullptr);
            ensure(status==0,"virtual projection error");
            background<<<blocks(count),BLOCK>>>(count,start,layers.ptr,visits.ptr,adj.ptr,rgb.ptr,aux.ptr);
            witnesses<<<blocks(count),BLOCK>>>(count,metres.ptr+start*PIXELS,rgb.ptr+start*PIXELS,layers.ptr,
                  aux.ptr,support.ptr+start*PIXELS);
            active_tiles<<<B*AREA,T>>>(layers.ptr,score.ptr,start);
            select_tiles<<<B,512>>>(score.ptr,layers.ptr,aux.ptr,picked.ptr+start*N);
            CUDA(cudaGetLastError());
        }
    }
};
} // namespace sg::aperture
