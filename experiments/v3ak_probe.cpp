#include "landmarks.hpp"
#include <iostream>
int main(){
    using namespace sgr;
    std::vector<Rigid> poses={Rigid{},Rigid{Mat::eye(),Vec(.12,.03,.01)},
                                Rigid{Mat::eye(),Vec(-.11,.006,.015)}};
    bundle::Fan fan;
    fan.ids={0,1,2};
    fan.points.push_back({Vec(.12,-.25,1.),2.,0.,
                        {{1,352.,97.,1.996,.72,0.},{2,412.,106.,1.982,.38,0.}}});
    auto data=bundle::linearize(fan,poses,2,2.);
    std::cout<<std::setprecision(17);
    for(int i=0;i<18;i++){
        int a=i/6,c=i%6;
        for(int j=0;j<18;j++){
            int b=j/6,d=j%6;
            std::cout<<(a<=b?data.H(a,b)(c,d):data.H(b,a)(d,c))<<" ";
        }
        std::cout<<data.u[a][c]<<"\n";
    }
}
