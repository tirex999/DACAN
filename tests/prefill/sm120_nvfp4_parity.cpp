// Independent scalar oracle and full prefill/grouped decode checks for the Blackwell expert path.
#include "dacan/kernels/iq_kernels.hpp"
#include "dacan/kernels/sm120_nvfp4.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace dacan::kernels;
namespace {
constexpr int W=256, H=128, rows=13, extra=3;
using Vec=std::vector<float>;
constexpr float e2m1[] = {0,.5f,1,1.5f,2,3,4,6};
float e4m3(int x) {
    if (x == 127) return 0;
    return x < 8 ? std::ldexp(float(x),-9) : std::ldexp(float(8+(x&7)),(x>>3)-10);
}
template<class F> int nearest(float x,int last,F decode) {
    int best=0;
    for(int i=1;i<=last;++i) {
        const float a=std::fabs(x-decode(i)),b=std::fabs(x-decode(best));
        if(a<b || (a==b && i%2==0))best=i;
    }
    return best;
}
Vec quantize(Vec x) {
    float peak=0; for(float v:x)peak=std::max(peak,std::abs(v));
    const float m=peak==0?1.f:std::max(peak/2688.f,1.e-30f);
    for(size_t k=0;k<x.size();k+=16) {
        float local=0; for(int j=0;j<16;++j)local=std::max(local,std::abs(x[k+j]));
        const float s=e4m3(nearest(local*(1.f/m)/6.f,126,e4m3));
        for(int j=0;j<16;++j) {
            const float v=x[k+j];
            const int code=nearest(s==0?0:std::abs(v)*((1.f/m)/s),7,[](int i){return e2m1[i];});
            x[k+j]=std::copysign(e2m1[code]*s*m,v);
        }
    }
    return x;
}
float weight(const uint8_t* mat,int k,int r,int c) {
    const uint8_t* blk=mat+36*(size_t(r)*(k/64)+c/64);
    const int sub=(c%64)/16,pos=c%16;
    const int code=(blk[4+8*sub+pos%8]>>(pos>=8?4:0))&15;
    return (code&8?-1.f:1.f)*e2m1[code&7]*e4m3(blk[sub]);
}
struct Expert {
    NativeExpertLayout l;
    std::vector<uint8_t> blob;
    std::array<float,3> scale;
    explicit Expert(unsigned seed) : l(native_expert_layout(40,40,W,H)),scale{.03125f,.0625f,.125f} {
        l.scale_off=l.bytes;l.scaled=1;l.bytes+=16;blob.resize(l.bytes);
        std::mt19937 gen(seed);
        for(size_t i=0;i<l.scale_off;i+=36) {
            for(int j=0;j<4;++j)blob[i+j]=uint8_t(34+gen()%24);
            for(int j=4;j<36;++j)blob[i+j]=uint8_t(gen()&255);
        }
        // Exercise separate scale factors and zero-scale sentinel / normal groups.
        scale[1]*=seed==31?1.f:2.f;blob[1]=127;blob[2]=0;
        std::memcpy(blob.data()+l.scale_off,scale.data(),3*sizeof(float));
    }
    Vec product(int role,const Vec& x) const {
        const int k=role==2?H:W,n=role==2?W:H;
        const auto* a=blob.data()+(role==0?0:role==1?l.up_off:l.down_off);
        Vec result(n);
        for(int r=0;r<n;++r) {
            double sum=0;for(int j=0;j<k;++j)sum+=double(weight(a,k,r,j))*x[j];
            result[r]=float(sum*scale[role]);
        }
        return result;
    }
    Vec forward(const Vec& input) const {
        const auto x=quantize(input);auto g=product(0,x),u=product(1,x);
        for(int j=0;j<H;++j)g[j]=(g[j]/(1.f+std::exp(-g[j])))*u[j];
        return product(2,quantize(g));
    }
};
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct Buffer {
    void* p=nullptr;
    explicit Buffer(size_t n){check(cudaMalloc(&p,n));}
    Buffer(const Buffer&)=delete;
    ~Buffer(){cudaFree(p);}
    void write(const void* src,size_t n){check(cudaMemcpy(p,src,n,cudaMemcpyHostToDevice));}
    Vec read(size_t n){Vec v(n);check(cudaMemcpy(v.data(),p,n*sizeof(float),cudaMemcpyDeviceToHost));return v;}
};
void compare(const char* name,const Vec& got,const Vec& expected) {
    double err=0,norm=0;float max_err=0,peak=0;
    for(size_t i=0;i<got.size();++i) {
        if(!std::isfinite(got[i]))throw std::runtime_error("non-finite GPU output");
        float d=got[i]-expected[i];err+=double(d)*d;norm+=double(expected[i])*expected[i];
        max_err=std::max(max_err,std::abs(d));peak=std::max(peak,std::abs(expected[i]));
    }
    const double relative=std::sqrt(err/std::max(norm,1.e-18));
    std::printf("%s relative_l2=%.7g max_abs=%.7g\n",name,relative,max_err);
    if(relative>.003 || max_err>.02f*std::max(peak,1.e-5f))throw std::runtime_error("oracle mismatch");
}
void run(bool cpu) {
    Expert a(31),b(47);
    std::vector<__half> hx(rows*W);std::vector<uint8_t> q8(size_t(rows)*W/32*36);
    std::vector<Vec> xf(rows,Vec(W)),xq=xf;
    std::mt19937 rng(79);
    for(int r=0;r<rows;++r)for(int k=0;k<W;++k) {
        const auto q=int8_t(r==0?0:int(rng()%231)-115);
        const __half d=__float2half(.011f+.00029f*float((r+k/32)%9));
        auto* block=q8.data()+(size_t(r)*W/32+k/32)*36;
        std::memcpy(block,&d,2);std::memcpy(block+4+k%32,&q,1);
        xq[r][k]=__half2float(d)*q;
        hx[r*W+k]=__float2half(xq[r][k]*.87f);xf[r][k]=__half2float(hx[r*W+k]);
    }
    Vec ref(rows*W),group_ref(rows*W);
    std::array<int,rows> dst{},tok{};
    for (int i=0;i<rows;++i) {
        dst[i]=(5*i)%rows;tok[i]=(3*i+1)%9;
        const auto u=a.forward(xf[i]),v=(i<9?a:b).forward(xq[tok[i]]);
        std::copy(u.begin(),u.end(),ref.begin()+i*W);
        std::copy(v.begin(),v.end(),group_ref.begin()+dst[i]*W);
    }
    const float max_ref=*std::max_element(ref.begin(),ref.end());
    if(!(max_ref>0) || !std::all_of(ref.begin(),ref.begin()+W,[](float x){return x==0;}))
        throw std::runtime_error("invalid oracle fixture");
    if(cpu){std::printf("CPU oracle: %d prefill and %d routed decode outputs, max %.7g\n",rows*W,rows*W,max_ref);return;}
    Buffer ba(a.blob.size()),bb(b.blob.size()),x(hx.size()*2),qx(q8.size());
    const size_t stride=4+36*(W/64);
    Buffer gu(size_t(rows+extra)*H*2*4),tmp((rows+extra)*stride),out(size_t(rows+extra)*W*4);
    ba.write(a.blob.data(),a.blob.size());bb.write(b.blob.data(),b.blob.size());
    x.write(hx.data(),hx.size()*2);qx.write(q8.data(),q8.size());
    // The small declared workspace forces chunks of five plus a tail.
    sm120_fp4_prefill(a.l,ba.p,(const uint16_t*)x.p,rows,(float*)gu.p,(float*)out.p,tmp.p,5*stride,nullptr);
    check(cudaDeviceSynchronize());compare("prefill",out.read(rows*W),ref);
    const int starts_host[]={0,9,9,rows};int ng=3;
    std::array<unsigned long long,3> ptrs{(unsigned long long)ba.p,0,(unsigned long long)bb.p};
    // Empty groups can carry null pointers and must never read a blob.
    Buffer ptr(sizeof(ptrs)),starts(sizeof(starts_host)),count(sizeof(ng)),d(sizeof(dst)),t(sizeof(tok));
    ptr.write(ptrs.data(),sizeof(ptrs));starts.write(starts_host,sizeof(starts_host));count.write(&ng,sizeof(ng));
    d.write(dst.data(),sizeof(dst));t.write(tok.data(),sizeof(tok));
    Vec sentinel(size_t(rows+extra)*W,3.25f);out.write(sentinel.data(),sentinel.size()*4);
    auto grouped=[&](){
        sm120_fp4_grouped(a.l,(const unsigned long long*)ptr.p,(const int32_t*)starts.p,(const int32_t*)count.p,
                          (const int32_t*)d.p,(const int32_t*)t.p,1,rows+extra,qx.p,(float*)gu.p,tmp.p,(float*)out.p,nullptr);
        check(cudaDeviceSynchronize());
    };
    grouped();auto result=out.read(sentinel.size());
    if(!std::equal(result.begin()+rows*W,result.end(),sentinel.begin()+rows*W))throw std::runtime_error("padded output touched");
    result.resize(rows*W);compare("grouped decode",result,group_ref);
    ng=0;count.write(&ng,sizeof(ng));out.write(sentinel.data(),sentinel.size()*4);grouped();
    if(out.read(sentinel.size())!=sentinel)throw std::runtime_error("zero-group output touched");
}
}
int main(int argc,char** argv) {
    try {
        const bool cpu=argc==2 && std::string(argv[1])=="--cpu";
        if(!cpu){
            int n=0;cudaError_t rc=cudaGetDeviceCount(&n);
            if(rc!=cudaSuccess){std::printf("SKIP: %s\n",cudaGetErrorString(rc));return 77;}
            int selected=-1;
            for(int i=0;i<n;++i){cudaDeviceProp p{};check(cudaGetDeviceProperties(&p,i));if(p.major==12&&p.minor==0){selected=i;break;}}
            if(selected<0){std::puts("SKIP: no SM120 GPU");return 77;}
            check(cudaSetDevice(selected));
        }
        run(cpu);return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
