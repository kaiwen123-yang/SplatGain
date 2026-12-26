// Local upper model on the *same* ordered splats. A source camera moves every Gaussian it emitted.
#include "colour.cuh"
#include <cstring>
#include <cstdio>

namespace sg {
constexpr int SLOTS=384;
static_assert(sizeof(Gaussian)==11*sizeof(float));

struct LogResponse {
    float3 dp,dn;
};

// Differentiate the finite elliptical kernel, including dSigma and the off-screen derivative clamp.
__device__ inline LogResponse differential(const Projected& p,const Gaussian& g,const Cam& camera,
                                           KMat K,int pixel_x,int pixel_y){
    float dx=pixel_x-p.x,dy=pixel_y-p.y;
    float kx=p.A*dx+p.B*dy,ky=p.B*dx+p.C*dy;
    float u=(p.x-K.cx)/K.fx,v=(p.y-K.cy)/K.fy;
    float ux=clamp(u,(-.15f*W-K.cx-.5f)/K.fx,(1.15f*W-K.cx-.5f)/K.fx);
    float vy=clamp(v,(-.15f*H-K.cy-.5f)/K.fy,(1.15f*H-K.cy-.5f)/K.fy);
    float zx=ux==u?1.f:0.f,zy=vy==v?1.f:0.f;
    float lx=K.fx*kx/p.depth,ly=K.fy*ky/p.depth;
    float3 ell=v3(lx,ly,-lx*ux-ly*vy);
    float3 n=inverse_rotate(camera,g.n);
    float inner=dot(n,ell);
    float3 w=(ell-n*(.96f*inner))*square(g.width);
    float3 grad=v3(lx,ly,-lx*u-ly*v);
    grad=grad+v3(-lx*w.z*zx,-ly*w.z*zy,
          -lx*w.x-ly*w.y+(-ell.z+lx*ux*zx+ly*vy*zy)*w.z)/p.depth;
    return {rotate(camera,grad),rotate(camera,ell)*(-.96f*square(g.width)*inner)};
}

__device__ inline void twist_components(const float3& v,const float3& w,float a[6]){
    a[0]=.04f*v.x;a[1]=.04f*v.y;a[2]=.04f*v.z;
    a[3]=.02f*w.x;a[4]=.02f*w.y;a[5]=.02f*w.z;
}

// Camera row [21 unique Hessian terms, 6 negative gradients] for each ordered source-view pair.
// Edit row [diagonal, negative gradient, 6 signed cross terms] for each view and source tile action.
__global__ void linearize(const Gaussian *fields,const Cam *cameras,const int *owner,
            const Projected *model,const int *ids,const int2 *ranges,const float *input,
            float *pairTerms,float *editTerms,float *pred,KMat K,int n,int frames,int first){
    int cell=blockIdx.x;
    int x=(cell%COLS)*TILE+threadIdx.x%TILE;
    int y=(cell%AREA/COLS)*TILE+threadIdx.x/TILE;
    int target=cell/AREA;
    int pix=target*PIXELS+y*W+x;
    const float *ref=input+4*pix;
    float measured=ref[3];
    int2 list=ranges[cell];
    float3 C=zero();
    float trans=1.f,z=0.f;
    int last=list.x;
    for(int j=list.x;j<list.y;++j){
        int k=ids[j];
        const Gaussian &g=fields[k%n];
        float a=opacity(model[k],g.alpha,x,y);
        if(a<1.f/255.f)continue;
        float next=trans*(1.f-a);
        if(next<.0001f)break;
        C=C+g.rgb*(trans*a);
        z+=trans*a*(model[k].depth-measured);
        trans=next;
        last=j+1;
    }
    C=C+v3(.05f,.05f,.05f)*trans;
    float *prediction=pred+5*pix;
    prediction[0]=C.x;prediction[1]=C.y;prediction[2]=C.z;
    prediction[3]=z;prediction[4]=trans;
    if(!(measured>=.30f&&measured<=8.f)||trans>.999999f)return;
    float3 c=C-v3(ref[0],ref[1],ref[2]);
    float wc=1.f/(.15f*.15f+.25f*dot(c,c));
    float sigma=fminf(.15f,.025f+.008f*square(measured));
    float wz=1.f/(square(sigma)+.25f*square(z));
    float wp=4.f;
    const Cam& camera=cameras[target];
    float3 forward=rotate(camera,v3(0.f,0.f,1.f));
    float3 prefix=zero();
    float prev=1.f,pz=0.f;
    for(int j=list.x;j<last;++j){
        int k=ids[j],idx=k%n;
        const auto& g=fields[idx];
        const auto& p=model[k];
        float a=opacity(p,g.alpha,x,y);
        if(a<1.f/255.f)continue;
        int id=owner[idx],source=id/SLOTS;
        float mass=prev*a;
        float rel=p.depth-measured;
        float ratio=a/(1.f-a);
        float3 bc=(g.rgb*prev+prefix-C)*ratio;
        float bz=(prev*rel+pz-z)*ratio;
        float bt=-trans*ratio;
        float inv=(1.f-trans)/mass;
        float bb=wc*dot(bc,bc)+wz*bz*bz+wp*bt*bt;
        float br=wc*dot(bc,c)+wz*bz*z+wp*bt*trans;
        float scale=(id&1)?4.f:-1.f;
        float *edit=editTerms+(target*frames*SLOTS+id)*8;
        atomicAdd(edit,inv*bb*scale*scale);
        atomicAdd(edit+1,-scale*br);
        if(source!=first+target){
            LogResponse f=differential(p,g,camera,K,x,y);
            float L[6],Z[6];
            twist_components(f.dp,cross(g.p,f.dp)+cross(g.n,f.dn),L);
            twist_components(forward,cross(g.p,forward),Z);
            float *q=pairTerms+(target*frames+source)*27;
            float bz2=wz*mass*bz,zz=wz*mass*mass;
            int off=0;
            #pragma unroll
            for(int h=0;h<6;++h){
                float u=bb*L[h]+bz2*Z[h];
                float w=bz2*L[h]+zz*Z[h];
                atomicAdd(edit+2+h,inv*scale*u);
                atomicAdd(q+21+h,-(br*L[h]+wz*z*mass*Z[h]));
                #pragma unroll
                for(int l=0;l<=h;++l)atomicAdd(q+(off++),inv*(u*L[l]+w*Z[l]));
            }
        }
        pz+=mass*rel;
        prefix=prefix+g.rgb*mass;
        prev*=1.f-a;
    }
}

void compute(const Gaussian* gaussians,const int* owner,const Cam* cameras,
             const float* input,int n,int frames,KMat K,float* pairs,float* actions,float* prediction){
    Buffer<Gaussian> field(n);field.put(gaussians);
    Buffer<Cam> poses(frames);poses.put(cameras);
    Buffer<int> groups(n);groups.put(owner);
    Buffer<float> pixels(size_t(frames)*PIXELS*4);pixels.put(input);
    int batch=std::min({VIEWS,frames,INT_MAX/(n*AREA)});
    ensure(batch>=1,"field too large");
    Buffer<Projected> proj(n*batch);
    Buffer<int> counts(n*batch+1),offsets(n*batch+1);
    Buffer<int2> ranges(AREA*batch);
    Buffer<uint64_t> key,ordered;
    Buffer<int> indices,sorted;
    Buffer<float> hess(batch*frames*27),update(batch*frames*SLOTS*8),pred(batch*PIXELS*5);
    size_t scan_bytes=0;
    CUDA(cub::DeviceScan::ExclusiveSum(nullptr,scan_bytes,counts.ptr,offsets.ptr,n*batch+1));
    Buffer<unsigned char> scan(scan_bytes),workspace;
    for(int start=0;start<frames;start+=batch){
        int m=std::min(batch,frames-start);
        int points=n*m;
        footprint<<<blocks(points),BLOCK>>>(field.ptr,poses.ptr+start,proj.ptr,counts.ptr,K,n,points);
        CUDA(cudaMemset(counts.ptr+points,0,sizeof(int)));
        CUDA(cub::DeviceScan::ExclusiveSum(scan.ptr,scan_bytes,counts.ptr,offsets.ptr,points+1));
        int sz=0;
        CUDA(cudaMemcpy(&sz,offsets.ptr+points,sizeof(int),cudaMemcpyDeviceToHost));
        ensure(sz>=0&&sz<=90000000,"invalid tile count");
        ranges.zero();hess.zero();update.zero();
        if(sz){
            if(size_t(sz)>key.count){
                size_t reserve=size_t(sz)+size_t(sz)/4+1024;
                key.reset(reserve);ordered.reset(reserve);indices.reset(reserve);sorted.reset(reserve);
            }
            enumerate<<<blocks(points),BLOCK>>>(proj.ptr,offsets.ptr,key.ptr,indices.ptr,n,points);
            size_t bytes=0;
            CUDA(cub::DeviceRadixSort::SortPairs(nullptr,bytes,key.ptr,ordered.ptr,indices.ptr,sorted.ptr,sz,0,44));
            if(bytes>workspace.count)workspace.reset(bytes);
            CUDA(cub::DeviceRadixSort::SortPairs(workspace.ptr,bytes,key.ptr,ordered.ptr,indices.ptr,sorted.ptr,sz,0,44));
            segments<<<blocks(sz),BLOCK>>>(ordered.ptr,sz,ranges.ptr);
        }
        linearize<<<m*AREA,TILE*TILE>>>(field.ptr,poses.ptr+start,groups.ptr,proj.ptr,sorted.ptr,ranges.ptr,
               pixels.ptr+4*start*PIXELS,hess.ptr,update.ptr,pred.ptr,K,n,frames,start);
        CUDA(cudaGetLastError());
        CUDA(cudaMemcpy(pairs+size_t(start)*frames*27,hess.ptr,size_t(m)*frames*27*sizeof(float),cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(actions+size_t(start)*frames*SLOTS*8,update.ptr,size_t(m)*frames*SLOTS*8*sizeof(float),cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(prediction+size_t(start)*PIXELS*5,pred.ptr,size_t(m)*PIXELS*5*sizeof(float),cudaMemcpyDeviceToHost));
    }
}
} // namespace sg

extern "C" int source_factors(const float *g,const int *owner,const float *cam,const float *sensor,
                       const float *k,int points,int count,float *pairs,float *actions,float *pred,
                       char *error,size_t len) {
    try{
        sg::ensure(count>0&&count<=512&&points>0&&points<=2000000,"incorrect camera or field count");
        std::vector<sg::Cam> poses(count);
        for(int i=0;i<count;++i){
            for(int j=0;j<9;++j)poses[i].a[j]=cam[i*12+j];
            poses[i].t=sg::v3(cam[i*12+9],cam[i*12+10],cam[i*12+11]);
        }
        for(int i=0;i<points;i++){
            sg::ensure(owner[i]>=0&&owner[i]<count*sg::SLOTS,"unknown source index");
            sg::ensure(g[i*11+6]>0.f&&g[i*11+7]>=0.f&&g[i*11+7]<.999f,"invalid kernel or alpha");
        }
        sg::KMat K={k[0],k[1],k[2],k[3]};
        sg::compute(reinterpret_cast<const sg::Gaussian*>(g),owner,poses.data(),sensor,points,count,K,pairs,actions,pred);
        return 0;
    }catch(const std::exception &e){std::snprintf(error,len,"%s",e.what());return 1;}
}
