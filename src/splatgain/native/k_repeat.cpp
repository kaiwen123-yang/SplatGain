// Independent CPU replay of low-resolution writing evidence, with no extra GPU buffers.
// One float row per delivered primitive. The input depth grid and pose order are unmodified.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

extern "C" int repeat_support(int frames,int points,int H,int W,const float* intrinsic,
           const float* pose,const uint16_t* depth,const uint8_t* rgb,const float* g,
           float* record,int threads) {
    if(frames<2||frames>256||points<1||points>1500000||H<5||W<5||
       static_cast<long long>(frames)*W*H>500000000LL||threads<1||threads>24||
       !intrinsic||!pose||!depth||!rgb||!g||!record)return -1;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<points;++i){
        const float* atom=g+i*14;
        float total[12]={};
        for(int j=0;j<frames;++j){
            const float* P=pose+j*12;
            float px=P[0]*atom[0]+P[1]*atom[1]+P[2]*atom[2]+P[3];
            float py=P[4]*atom[0]+P[5]*atom[1]+P[6]*atom[2]+P[7];
            float z=P[8]*atom[0]+P[9]*atom[1]+P[10]*atom[2]+P[11];
            if(!(z>.25f&&z<=8.05f))continue;
            float x=intrinsic[0]*px/z+intrinsic[2],y=intrinsic[1]*py/z+intrinsic[3];
            if(!(x>=.5f&&y>=.5f&&x<W-1.5f&&y<H-1.5f))continue;
            int u=int(x+.5f),v=int(y+.5f),k=(j*H+v)*W+u;
            int m=depth[k];
            if(m<1500||m>40000)continue;
            float d=.0002f*m-z;
            float s=std::min(.06f,.012f+.004f*z*z);
            float* r=total+3*(2*j>=frames);
            if(std::abs(d)<s){
                ++r[0];
                float w=1.f/(1.f+4.f*((x-u)*(x-u)+(y-v)*(y-v)));
                total[6]+=w;
                for(int c=0;c<3;++c)total[7+c]+=w*(rgb[3*k+c]/255.f);
                if(std::abs(d)<.0175f)total[10]+=1.f;
            }else if(d>.10f){
                ++r[1];
                // Through-surface evidence is vetoed if any adjacent pixel could still support the point.
                bool clear=true;
                for(int yy=-1;yy<=1&&clear;++yy)for(int xx=-1;xx<=1;++xx){
                    int q=depth[k+yy*W+xx];
                    if(q<1500||q>40000||.0002f*q<=z+.07f){clear=false;break;}
                }
                if(clear)++r[2];
            }else if(d<-.10f)++total[11];
        }
        for(int c=0;c<12;++c)record[i*12+c]=total[c];
    }
    return 0;
}
