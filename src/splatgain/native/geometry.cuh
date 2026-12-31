#pragma once
#include "types.cuh"

namespace sg {
__global__ void geometry(const uint16_t *z,Surface *out,float *nearest,int count,KMat K){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count)return;
    int i=id%PIXELS,u=i%W,v=i/W;
    float lo=1.e10f,hi=0.f,d=depth(z[id]);
    for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
        if(u+dx<0||u+dx>=W||v+dy<0||v+dy>=H) continue;
        float value=depth(z[id+dy*W+dx]);
        lo=fminf(lo,value);hi=fmaxf(hi,value);
    }
    nearest[id]=lo;
    Surface s={v3(0,0,1),d,0};
    if(u>0&&v>0&&u<W-1&&v<H-1&&lo>0.f&&hi-lo<.04f+.03f*d){
        float3 a=ray(K,i+1)*depth(z[id+1])-ray(K,i-1)*depth(z[id-1]);
        float3 b=ray(K,i+W)*depth(z[id+W])-ray(K,i-W)*depth(z[id-W]);
        float3 n=cross(a,b);
        n=n/sqrtf(fmaxf(1.e-24f,dot(n,n)));
        if(dot(ray(K,i),n)>.15f){s.normal=n;s.smooth=1;}
    }
    out[id]=s;
}

__global__ void equations(const Surface *surf,const RGB *c,const Cam *poses,
                          Moment *stored,double *matrix,KMat K
#ifdef SG_COMPACT_SEED
                          ,int start
#endif
                          ){
#ifdef SG_COMPACT_SEED
    const int t=start+blockIdx.y,i=blockIdx.x*BLOCK+threadIdx.x;
#else
    const int t=blockIdx.y,i=blockIdx.x*BLOCK+threadIdx.x;
#endif
    const int index=t*PIXELS+i;
    const Cam &here=poses[t];
    __shared__ double sums[COEF][BLOCK];
    for(int j=0;j<COEF;j++) sums[j][threadIdx.x]=0.;
    if(i<PIXELS){
        const Surface s=surf[index];
        Moment m={};
        if(s.z>0.f){
            const float3 rgb=convert(c[index]);
            const float3 x=ray(K,i)*s.z;
            const float3 X=rotate(here,x)+here.t;
            const float3 N=rotate(here,s.normal);
            const float tol=fminf(.15f,.025f+.009f*s.z*s.z);
            float F=0.f;
            for(int k=0;k<4;k++){
                int prior=here.prior[k];
                if(prior<0)continue;
                const Cam &ref=poses[prior];
                float3 q=inverse_rotate(ref,X-ref.t);
                int j=pixel(K,q);
                if(j<0)continue;
                int adr=prior*PIXELS+j;
                Surface other=surf[adr];
                if(!(other.z>0.f)||fabsf(other.z-q.z)>2*tol)continue;
                float3 delta=rgb-convert(c[adr]);
                float colour=(fabsf(delta.x)+fabsf(delta.y)+fabsf(delta.z))/3.f;
                if(colour>=.36f)continue;
                float3 prev=rotate(ref,ray(K,j)*other.z)+ref.t;
                float err=dot(prev-X,N);
                float alignment=fminf(1.f,fabsf(dot(N,rotate(ref,other.normal))));
                float reliability=(s.smooth&&other.smooth)? .25f+.75f*square(alignment):.55f;
                float energy=square(err/tol)+.15f*square(colour/.12f);
                float a=reliability*expf(-.5f*energy);
                m.weights[k]=a;m.ids[k]=adr;m.mass+=a;F+=a*err;
            }
            m.mean=F/fmaxf(m.mass,1.e-8f);
            float q=m.mass*1.8f/(m.mass+1.8f*(m.mass+1.f));
            float3 w=cross(x,s.normal);
            float J[6]={s.normal.x,s.normal.y,s.normal.z,w.x,w.y,w.z};
            int ptr=0;
            for(int r=0;r<6;r++){
                for(int b=0;b<=r;b++) sums[ptr++][threadIdx.x]=double(J[r])*q*J[b];
                sums[LOWER+r][threadIdx.x]=double(J[r])*q*m.mean;
            }
            sums[27][threadIdx.x]=1.;
        }
#ifdef SG_COMPACT_SEED
        stored[index-start*PIXELS]=m;
#else
        stored[index]=m;
#endif
    }
    __syncthreads();
    for(int dist=BLOCK/2;dist;dist/=2){
        if(threadIdx.x<dist) for(int j=0;j<COEF;j++)
            sums[j][threadIdx.x]+=sums[j][threadIdx.x+dist];
        __syncthreads();
    }
    if(threadIdx.x<COEF) atomicAdd(matrix+t*COEF+threadIdx.x,sums[threadIdx.x][0]);
}

__global__ void solve_camera(const double *matrix,Twist *deltas,int frames) {
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=frames)return;
    const double* values=matrix+t*COEF;
    double A[6][6],v[6];
    int k=0;
    for(int r=0;r<6;r++){
        for(int b=0;b<=r;b++) A[b][r]=A[r][b]=values[k++];
        A[r][r]+=fmax(1.,values[27])*.22*(r<3?1.:6.);
        v[r]=values[LOWER+r];
    }
    // The positive prior makes the six-dimensional system positive definite.
    for(int a=0;a<6;a++){
        double inverse=1./A[a][a];
        for(int i=a+1;i<6;i++){
            double scale=A[i][a]*inverse;
            for(int j=a+1;j<6;j++)A[i][j]-=scale*A[a][j];
            v[i]-=scale*v[a];
        }
    }
    for(int i=5;i>=0;i--){
        for(int j=i+1;j<6;j++)v[i]-=A[i][j]*v[j];
        v[i]/=A[i][i];
    }
    deltas[t]={v3(v[0],v[1],v[2]),v3(v[3],v[4],v[5])};
}

__device__ inline float translation(const Twist &q,float3 x,float3 n) {
    return dot(n,q.v)+dot(cross(x,n),q.w);
}

#ifdef SG_COMPACT_SEED
// Inverse of the sampling rule in candidates(). Never redirect a message to a neighbouring site.
__device__ inline int sampled_slot(int target,int stride,int cells){
    int frame=target/PIXELS, pixel_id=target%PIXELS;
    int v=pixel_id/W, u=pixel_id%W, row=v/stride, col=u/stride;
    if(u%stride!=(frame+row)%stride || v%stride!=(frame/stride+col)%stride)return -1;
    return frame*cells+row*((W+stride-1)/stride)+col;
}
#endif

__global__ void revise(const Surface *surf,const Cam *poses,const Moment *data,
                       const Twist *twists,float4 *book,KMat K,int count
#ifdef SG_COMPACT_SEED
                       ,int start,int stride,int cells,Moment *compressed
#endif
                       ){
#ifdef SG_COMPACT_SEED
    const int local=blockIdx.x*BLOCK+threadIdx.x;
    if(local>=count)return;
    const int id=start*PIXELS+local;
    const Moment &m=data[local];
    const int slot=sampled_slot(id,stride,cells);
    if(slot>=0)compressed[slot]=m;
#else
    const int id=blockIdx.x*BLOCK+threadIdx.x;
    if(id>=count)return;
    const Moment &m=data[id];
#endif
    if(!(m.mass>0.f))return;
    const int t=id/PIXELS;
    const Surface s=surf[id];
    float3 x=ray(K,id%PIXELS)*s.z;
    float delta=translation(twists[t],x,s.normal);
    float old=(2.8f*m.mean*m.mass+1.8f*delta)/(m.mass+1.8f*(m.mass+1.f));
    float3 shift=rotate(poses[t],s.normal)*(old-m.mean);
    for(int k=0;k<4;k++)if(m.weights[k]>0.f){
        float share=m.weights[k]/fmaxf(m.mass,1.e-8f);
#ifdef SG_COMPACT_SEED
        int destination=sampled_slot(m.ids[k],stride,cells);
        if(destination<0)continue;
        float4 *p=book+destination;
#else
        float4 *p=book+m.ids[k];
#endif
        atomicAdd(&p->x,share*shift.x);atomicAdd(&p->y,share*shift.y);
        atomicAdd(&p->z,share*shift.z);atomicAdd(&p->w,share);
    }
}

__global__ void candidates(const Surface *surf,const Cam *poses,const RGB *colors,
                const Moment *data,const Twist *twists,const float4 *book,
                const float *nearest,Gaussian *out,KMat K,int frames,int stride,int cells){
    int id=blockIdx.x*BLOCK+threadIdx.x;
    if(id>=frames*cells)return;
    int t=id/cells,b=id%cells,cols=(W+stride-1)/stride;
    int row=b/cols,col=b%cols;
    int u=col*stride+((t+row)%stride),v=row*stride+((t/stride+col)%stride);
    out[id].width=0.f;
    if(u>=W||v>=H)return;
    int j=v*W+u,at=t*PIXELS+j;
    Surface s=surf[at];
    if(!(s.z>0.f))return;
    const Cam &pose=poses[t];
#ifdef SG_COMPACT_SEED
    const Moment &m=data[id];
#else
    const Moment &m=data[at];
#endif
    const Twist &xi=twists[t];
    float3 x=ray(K,j)*s.z;
    float delta=translation(xi,x,s.normal);
    float incoming=1.8f*m.mass*(m.mean-delta)/(m.mass+1.8f*(m.mass+1.f));
    float3 y=x+xi.v+cross(xi.w,x)+s.normal*incoming;
#ifdef SG_COMPACT_SEED
    float4 evidence=book[id];
#else
    float4 evidence=book[at];
#endif
    float3 history=v3(evidence.x,evidence.y,evidence.z)/(1.f+evidence.w);
    history=history/sqrtf(1.f+dot(history,history)/square(.025f));
    float3 X=rotate(pose,y)+pose.t+history;
    float3 N=rotate(pose,s.normal);
    N=N/sqrtf(fmaxf(dot(N,N),1.e-12f));
    float3 rgb=convert(colors[at]);
    for(int a=0;a<4;a++) if(m.weights[a]>0.f)
        rgb=rgb+convert(colors[m.ids[a]])*m.weights[a];
    rgb=rgb/(1.f+m.mass);
    float alpha=1.f/(1.f+expf(.4f*log1pf(m.mass)-1.45f));
    float size=s.z/sqrtf(K.fx*K.fy);
    float density=0.f,support=0.f,clear=0.f;
    for(int k=0;k<min(frames,MAX_VIEWS);k++){
        int label=pose.near[k];
        const Cam &ref=poses[label];
        float3 r=X-ref.t;
        float3 h=inverse_rotate(ref,r);
        int p=pixel(K,h);
        if(p<0)continue;
        const int a=label*PIXELS+p;
        const float depth=surf[a].z;
        if(depth<=0.f)continue;
        float radius=fminf(.15f,.025f+.008f*h.z*h.z);
        float gap=fabsf(depth-h.z)/radius;
        if(gap<2.5f){
            float agree=expf(-.5f*gap*gap);
            support+=agree;
            density+=agree*fminf(fabsf(dot(r,N)/h.z),1.6f)*square(K.fx/h.z);
        }
        clear+=(nearest[a]-h.z>1.6f*radius);
    }
    density*=size*size;
    float term=alpha,li=term;
    for(int k=2;k<25;k++){term*=alpha;li+=term/float(k*k);}
    float width=2.f*stride/sqrtf(6.28318530718f*fmaxf(density,1.f)*fmaxf(li,.05f));
    width=clamp(width,.36f,.82f*stride)*size;
    alpha*=fmaxf(.05f,(1.f+support)/(1.f+support+2.f*clear));
    out[id]={X,N,width,alpha,rgb};
}
} // namespace sg
