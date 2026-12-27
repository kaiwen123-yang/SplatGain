#include "rgbd_subpixel.hpp"
#include <iostream>
#include <iomanip>
using namespace sgr;
using namespace sgr::patches;
static int signal(double x,double y){
    return cvRound(106.+25.*std::sin(.45*x+.24*y)+36.*std::cos(.38*y-.30*x)+13.*std::cos(.68*x));
}
int main(){
    try{
        cv::Mat a(80,96,CV_8U),b(80,96,CV_8U),flat(80,96,CV_8U,cv::Scalar(99));
        auto info=config("symmetric");
        std::cout<<"shift_x,shift_y,derivatives,accepted,endpoint_error,gradient_error,min_support\n";
        for(V2 delta:{V2(.4,-.7),V2(-1.35,.28),V2(.85,1.4),V2(-.75,-1.22)}){
            for(int y=0;y<a.rows;y++)for(int x=0;x<a.cols;x++){
                a.at<unsigned char>(y,x)=signal(x,y);
                b.at<unsigned char>(y,x)=signal(x-delta[0],y-delta[1])+7;
            }
            double error=0.,grad=0.;
            int accepted=0,total=0;
            for(int y=10;y<=68;y+=8)for(int x=10;x<=84;x+=8){
                V2 p(x+.27,y+.34);
                Correspondence sample={xyz(p,1.8),xyz(p,1.8),.04};
                require(!patches::refine(flat,flat,sample,info),"flat patch must be rejected");
                auto before=sample;
                bool ok=patches::refine(a,b,sample,info);
                accepted+=ok;
                total++;
                require(before.a[2]==sample.a[2]&&before.b[2]==sample.b[2],"changed supplied depth");
                if(ok)error=std::max(error,cv::norm(xy(sample.b)-xy(sample.a)-delta));
                Model m;
                V2 at(.17,-.16);
                require(moment(a,b,p,p,at,info,m),"valid patch rejected");
                for(int axis=0;axis<2;axis++){
                    double h=1.e-5;
                    V2 s(0.,0.);s[axis]=h;
                    Model left,right;
                    require(moment(a,b,p,p,at+s,info,left)&&moment(a,b,p,p,at-s,info,right),"patch failure");
                    double diff=(left.rr-right.rr)/(2.*h),exact=-2.*(axis?m.yr:m.xr);
                    grad=std::max(grad,std::abs(diff-exact)/(1.+std::abs(exact)));
                }
            }
            std::cout<<std::setprecision(11)<<delta[0]<<","<<delta[1]<<","<<2*total<<","<<accepted<<","
                <<error<<","<<grad<<","<<total<<"\n";
            require(error<.12&&grad<1.e-5&&accepted==total,"alignment check failed");
        }
        return 0;
    }catch(const std::exception &e){
        std::cerr<<e.what()<<"\n";return 1;
    }
}
