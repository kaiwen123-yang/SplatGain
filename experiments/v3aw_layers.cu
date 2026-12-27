// Audit utility. Capture every residual and both logit tensors for one actual camera packet.
#include "revision_attention.cuh"
#include <iostream>
#include <chrono>

int main(int argc,char**argv){
    using namespace sg;
    using namespace sg::revision;
    try{
        ensure(argc==4,"need model input output");
        auto now=std::chrono::steady_clock::now;
        auto t0=now();
        Model model(argv[1]);
        auto t1=now();
        std::ifstream f(argv[2],std::ios::binary);
        ensure(f.good(),"missing inputs");
        int n=0;
        f.read(reinterpret_cast<char*>(&n),4);
        ensure(n>0&&n<=64,"invalid frame count");
        int tokens=n*TOK;
        std::vector<float> X(tokens*70),M(tokens*model.meta.message);
        f.read(reinterpret_cast<char*>(X.data()),X.size()*sizeof(float));
        f.read(reinterpret_cast<char*>(M.data()),M.size()*sizeof(float));
        ensure(f.good()&&f.peek()==EOF,"unexpected packet length");
        for(auto a:X)ensure(std::isfinite(a),"invalid features");
        for(auto a:M)ensure(std::isfinite(a),"invalid messages");
        std::vector<float> layers(size_t(6)*tokens*D),heads(size_t(2)*tokens*9);
        Buffer<float> input(X.size()),message(M.size()),state(tokens*D),answers(heads.size());
        Engine op(n);
        input.put(X.data());message.put(M.data());
        auto t2=now();
        for(int j=0;j<2;j++)op.run(model,j,j?message.ptr:input.ptr,state.ptr,answers.ptr+j*tokens*9,n,layers.data());
        answers.get(heads.data());
        auto t3=now();
        for(float x:layers)ensure(std::isfinite(x),"nonfinite hidden");
        for(float x:heads)ensure(std::isfinite(x),"nonfinite head");
        ensure(!fs::exists(argv[3]),"capture exists");
        std::ofstream dst(argv[3],std::ios::binary);
        dst.write(reinterpret_cast<const char*>(layers.data()),layers.size()*sizeof(float));
        dst.write(reinterpret_cast<const char*>(heads.data()),heads.size()*sizeof(float));
        dst.close();
        ensure(dst.good(),"write failed");
        std::cout<<"model "<<hex(model.file)<<" load "<<std::chrono::duration<double>(t1-t0).count()
                 <<" layers_and_capture "<<std::chrono::duration<double>(t3-t2).count()<<"\n";
        return 0;
    }catch(const std::exception &e){
        std::cerr<<e.what()<<"\n";
        return 1;
    }
}
