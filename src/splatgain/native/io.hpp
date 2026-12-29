#pragma once
#include "types.cuh"
#include <png.h>
#include <openssl/sha.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cstring>
#include <memory>
#include <numeric>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <thread>

namespace sg {
namespace fs = std::filesystem;
using Hash=std::array<unsigned char,SHA256_DIGEST_LENGTH>;

inline Hash checksum(const void *data,size_t length) {
    Hash value{};
    ensure(SHA256(static_cast<const unsigned char*>(data),length,value.data())!=nullptr,"SHA256 failed");
    return value;
}
inline std::string hex(const Hash& digest) {
    std::ostringstream o;
    for(auto x:digest)o<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(x);
    return o.str();
}
inline Hash file_hash(const fs::path &p) {
    std::ifstream in(p,std::ios::binary|std::ios::ate);
    ensure(in.good()&&in.tellg()>0&&in.tellg()<10000000,"bad manifest length");
    std::vector<char> buf(static_cast<size_t>(in.tellg()));
    in.seekg(0);
    ensure(bool(in.read(buf.data(),buf.size())),"cannot read manifest");
    return checksum(buf.data(),buf.size());
}

struct RGBD {
    std::vector<Cam> cam;
    std::vector<RGB> colors;
    std::vector<uint16_t> depth;
    std::string hash,pose_hash;
};

// Preserve the 16-bit sensor integers and 8-bit RGB. No gamma or palette conversion.
inline bool png_data(const fs::path &file,void *target,bool color) {
    FILE *f=fopen(file.c_str(),"rb");
    if(!f)return false;
    png_structp p=png_create_read_struct(PNG_LIBPNG_VER_STRING,nullptr,nullptr,nullptr);
    png_infop info=p?png_create_info_struct(p):nullptr;
    if(!p||!info){if(p)png_destroy_read_struct(&p,nullptr,nullptr);fclose(f);return false;}
    if(setjmp(png_jmpbuf(p))){png_destroy_read_struct(&p,&info,nullptr);fclose(f);return false;}
    png_init_io(p,f);
    png_read_info(p,info);
    size_t stride=W*(color?3:2);
    bool valid=png_get_image_width(p,info)==W&&png_get_image_height(p,info)==H&&
               png_get_color_type(p,info)==(color?PNG_COLOR_TYPE_RGB:PNG_COLOR_TYPE_GRAY)&&
               png_get_bit_depth(p,info)==(color?8:16)&&png_get_rowbytes(p,info)==stride&&
               png_get_interlace_type(p,info)==PNG_INTERLACE_NONE;
    if(valid) {
        if(!color)png_set_swap(p);
        png_read_update_info(p,info);
        for(int row=0;row<H;row++)
            png_read_row(p,static_cast<unsigned char*>(target)+row*stride,nullptr);
        png_read_end(p,info);
    }
    png_destroy_read_struct(&p,&info,nullptr);
    fclose(f);
    return valid;
}

inline std::vector<std::string> split(std::string s,unsigned expected) {
    if(s.size()&&s.back()=='\r')s.pop_back();
    ensure(s.size()<=2048,"oversize CSV record");
    std::stringstream stream(s);
    std::vector<std::string> parts;
    std::string v;
    while(std::getline(stream,v,','))parts.push_back(v);
    ensure(parts.size()==expected,"unexpected CSV format");
    return parts;
}
inline double number(const std::string &s) {
    size_t i=0;
    double x=std::stod(s,&i);
    ensure(i==s.size()&&std::isfinite(x),"nonfinite CSV value");
    return x;
}
inline Cam decode(const std::vector<std::string>& row) {
    double x=number(row[4]),y=number(row[5]),z=number(row[6]),w=number(row[7]);
    double q=x*x+y*y+z*z+w*w;
    ensure(std::abs(1.-q)<1.e-5,"invalid quaternion");
    double k=2./q;
    double m[9]={1.-k*(y*y+z*z),k*(x*y-z*w),k*(x*z+y*w),
                 k*(x*y+z*w),1.-k*(x*x+z*z),k*(y*z-x*w),
                 k*(x*z-y*w),k*(y*z+x*w),1.-k*(x*x+y*y)};
    Cam target{};
    for(int j=0;j<9;j++)target.a[j]=float(m[j]);
    target.t=v3(number(row[1]),number(row[2]),number(row[3]));
    ensure(std::isfinite(dot(target.t,target.t)),"nonfinite translation");
    return target;
}
inline float camera_cost(const Cam &a,const Cam &b){
    float3 r=a.t-b.t;
    float alignment=a.a[2]*b.a[2]+a.a[5]*b.a[5]+a.a[8]*b.a[8];
    return sqrtf(dot(r,r))+1.5f*(1.f-alignment);
}
inline void choose(std::vector<Cam>& poses){
    int n=int(poses.size());
    std::vector<int> order(n);
    std::vector<float> cost(n);
    for(int i=0;i<n;i++){
        Cam &p=poses[i];
        std::iota(order.begin(),order.end(),0);
        for(int j=0;j<n;j++)cost[j]=camera_cost(p,poses[j]);
        int k=std::min(n,MAX_VIEWS);
        std::partial_sort(order.begin(),order.begin()+k,order.end(),[&](int a,int b){
            return cost[a]<cost[b]||(cost[a]==cost[b]&&a<b);
        });
        for(int j=0;j<k;j++)p.near[j]=order[j];
        p.prior[0]=i-1;p.prior[1]=i-3;p.prior[2]=i-7;p.prior[3]=-1;
        float best=2.5f;
        for(int j=0;j<=i-12;j++)if(cost[j]<best){best=cost[j];p.prior[3]=j;}
    }
}
inline RGBD load(const fs::path &root) {
    uint16_t endian=1;
    ensure(*reinterpret_cast<uint8_t*>(&endian)==1,"little-endian host required");
    std::ifstream a(root/"rgb0/data.csv"),b(root/"depth0/data.csv"),c(root/"gt_trajectory.csv");
    std::string x,y,z;
    ensure(bool(std::getline(a,x))&&bool(std::getline(b,y))&&bool(std::getline(c,z)),"missing input CSV");
    ensure(split(x,2)[1]=="filename"&&split(y,2)[1]=="filename"&&
           split(z,8)==std::vector<std::string>({"timestamp","px","py","pz","qx","qy","qz","qw"}),"CSV header mismatch");
    std::vector<std::string> paths;
    RGBD batch;
    uint64_t prior=0;
    int previous=-1;
    while(std::getline(a,x)){
        ensure(bool(std::getline(b,y))&&bool(std::getline(c,z)),"unaligned schedules");
        auto rgb=split(x,2),depth=split(y,2),T=split(z,8);
        ensure(rgb==depth&&T[0]==rgb[0],"mismatched timestamps");
        ensure(T[0].find_first_not_of("0123456789")==std::string::npos,"bad time");
        uint64_t t=std::stoull(T[0]);
        ensure(t>prior,"non-increasing sensor time");prior=t;
        auto name=rgb[1];
        ensure(name.size()==10&&name.substr(6)==".png"&&
               name.substr(0,6).find_first_not_of("0123456789")==std::string::npos,"bad frame name");
        int id=std::stoi(name.substr(0,6));
        ensure(id>previous&&id%8==0,"unexpected sensor phase");
        previous=id;
        paths.push_back(name);
        batch.cam.push_back(decode(T));
        ensure(paths.size()<=1024,"split the stream into submaps");
    }
    ensure(!paths.empty()&&!std::getline(b,y)&&!std::getline(c,z),"inconsistent stream length");
    int n=int(paths.size());
    size_t count=paths.size()*PIXELS;
    batch.colors.resize(count);batch.depth.resize(count);
#ifdef SG_COARSE
    std::ifstream raw(root/"coarse.bin",std::ios::binary);
    std::array<uint32_t,4> header{};
    raw.read(reinterpret_cast<char*>(header.data()),sizeof(header));
    ensure(raw.good()&&header[0]==0x53474337u&&header[1]==W&&header[2]==H&&header[3]==paths.size(),
           "coarse RGB-D header or schedule mismatch");
    for(int i=0;i<n;i++){
        raw.read(reinterpret_cast<char*>(batch.colors.data()+i*PIXELS),3*PIXELS);
        raw.read(reinterpret_cast<char*>(batch.depth.data()+i*PIXELS),2*PIXELS);
        ensure(raw.good(),"partial coarse RGB-D image");
    }
    ensure(raw.peek()==EOF,"coarse RGB-D trailing bytes");
#else
    std::array<bool,2> good{true,true};
    auto decode_channel=[&](int channel){
        for(int i=0;i<n;i++){
            bool color=channel==0;
            auto path=root/(color?"rgb0/data":"depth0/data")/paths[i];
            void* out=color?static_cast<void*>(batch.colors.data()+i*PIXELS):
                            static_cast<void*>(batch.depth.data()+i*PIXELS);
            if(!png_data(path,out,color)){good[channel]=false;break;}
        }
    };
    std::thread second(decode_channel,1);
    decode_channel(0);second.join();
    ensure(good[0]&&good[1],"unreadable RGB-D or unsupported pixel format");
#endif
    std::vector<uint8_t> bytes(5*count);
    for(int i=0;i<n;i++){
        auto *p=bytes.data()+5*i*PIXELS;
        std::memcpy(p,&batch.colors[i*PIXELS],3*PIXELS);
        std::memcpy(p+3*PIXELS,&batch.depth[i*PIXELS],2*PIXELS);
    }
    choose(batch.cam);
    batch.hash=hex(checksum(bytes.data(),bytes.size()));
    batch.pose_hash=hex(file_hash(root/"gt_trajectory.csv"));
    return batch;
}

inline uint8_t byte(float x) {return uint8_t(std::nearbyint(clamp(x,0.f,1.f)*255.f));}
inline uint16_t half(float x) {
    __half h=__float2half_rn(x);
    uint16_t v;
    std::memcpy(&v,&h,2);
    ensure(v>0&&v<0x7c00u,"unrepresentable spatial extent");
    return v;
}
inline std::vector<uint8_t> encode(const std::vector<Gaussian>& fields){
    ensure(!fields.empty(),"cannot encode empty map");
    float lo[3]={INFINITY,INFINITY,INFINITY},hi[3]={-INFINITY,-INFINITY,-INFINITY};
    for(auto &q:fields){
        float r[3]={q.p.x,q.p.y,q.p.z};
        for(int a=0;a<3;a++){
            ensure(std::isfinite(r[a]),"bad centre");
            lo[a]=std::min(lo[a],r[a]);hi[a]=std::max(hi[a],r[a]);
        }
    }
    std::vector<uint8_t> buf(72+16*fields.size(),0);
    std::memcpy(buf.data(),"SGAX16V1",8);
    uint64_t n=fields.size();
    std::memcpy(buf.data()+8,&n,8);std::memcpy(buf.data()+16,lo,12);std::memcpy(buf.data()+28,hi,12);
    for(size_t i=0;i<n;i++){
        auto &q=fields[i];
        uint8_t *dest=buf.data()+40+i*16;
        float r[3]={q.p.x,q.p.y,q.p.z};
        for(int k=0;k<3;k++){
            double span=double(hi[k])-double(lo[k]);
            uint16_t u=span>0?uint16_t(std::nearbyint((double(r[k])-lo[k])/span*65535.)):0;
            std::memcpy(dest+2*k,&u,2);
        }
        float3 axis=q.n;
        if(axis.z<0.f)axis=axis*(-1.f);
        float scale=fabsf(axis.x)+fabsf(axis.y)+fabsf(axis.z);
        ensure(std::isfinite(scale)&&scale>.5f&&std::isfinite(q.alpha)&&q.alpha>=0.f&&q.alpha<=1.f
               &&std::isfinite(q.rgb.x)&&std::isfinite(q.rgb.y)&&std::isfinite(q.rgb.z),"invalid field");
        dest[6]=byte(.5f+.5f*(axis.x+axis.y)/scale);
        dest[7]=byte(.5f+.5f*(axis.x-axis.y)/scale);
        uint16_t tangent=half(q.width),axial=half(q.width*.2f);
        std::memcpy(dest+8,&tangent,2);std::memcpy(dest+10,&axial,2);
        dest[12]=byte(q.alpha);dest[13]=byte(q.rgb.x);dest[14]=byte(q.rgb.y);dest[15]=byte(q.rgb.z);
    }
    auto hash=checksum(buf.data(),buf.size()-32);
    std::memcpy(buf.data()+buf.size()-32,hash.data(),32);
    return buf;
}
inline void save(const fs::path& path,const std::vector<uint8_t>& blob){
    int f=::open(path.c_str(),O_EXCL|O_CREAT|O_WRONLY,0600);
    ensure(f>=0,"output must be new and writable");
    size_t pos=0;
    while(pos<blob.size()){
        auto size=::write(f,blob.data()+pos,blob.size()-pos);
        if(size<0&&errno==EINTR)continue;
        if(size<=0){::close(f);throw std::runtime_error("write failed");}
        pos+=size;
    }
    int sync=::fsync(f),closed=::close(f);
    ensure(!sync&&!closed,"failed to flush field");
    std::vector<uint8_t> out(blob.size());
    std::ifstream in(path,std::ios::binary);
    ensure(bool(in.read(reinterpret_cast<char*>(out.data()),out.size()))&&out==blob,"reopen mismatch");
}
} // namespace sg
