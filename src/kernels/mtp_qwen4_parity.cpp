// Qwen4-only checkpoint and selector regression on the same kernels the native MTP replays.
#include "dacan/core/layout.hpp"
#include "dacan/kernels/native_qsa_indexer.hpp"
#include "dacan/kernels/qsa.hpp"
#include "dacan/kernels/rope_scaling.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace dacan::kernels;
static void check(cudaError_t s) { if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p, sizeof(T)*n)); }
    ~Device() { cudaFree(p); }
    Device(const Device&)=delete;
    void put(const T* src, size_t n) { check(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice)); }
};
constexpr int D=128, cells=8195, cap=2112, groups=cells/4+2;
static bool geometry() {
    dacan::core::ModelGeometry g;
    const auto s=qsa_real_shapes();
    if (g.n_layers!=40 || g.n_qsa_layers()!=10 || g.n_gdn_layers()!=30) return false;
    for (int l=0;l<40;++l) if (dacan::core::is_qsa_layer(g,l)!=(l%4==3)) return false;
    for (int n=1;n<=1048576;++n)
        if (qsa_selection_width(n,s)!=4*std::min(n/4,512)+n%4 ||
            qsa_selection_width(n,s)>qsa_selection_capacity(n,s)) return false;
    return true;
}

static void test_cuda() {
    const auto s=qsa_real_shapes();
    const auto scaling=RopeScaling{};
    cudaStream_t cs; check(cudaStreamCreate(&cs));
    Device<float> raw(cells*D), history(cells*D), restored(cells*D), gamma(D), query(4*D), scores(groups);
    Device<int> step(4), local(4), att(4), ids(cap);
    std::vector<float> x(cells*D,0), ones(D,1), q(4*D,0);
    for (int i=0;i<cells;++i) x[i*D+((i/4)%4==0 ? 64 : 65)]=1;
    for (int h=0;h<4;++h) q[h*D+64]=1;
    raw.put(x.data(),x.size()); gamma.put(ones.data(),D); query.put(q.data(),q.size());
    auto append=[&](float* dest,int pos,int n,bool device_pos) {
        int hstep[4]={pos,pos+1,(pos+1)/4,pos+1};
        if (device_pos) { if (n!=1) throw std::runtime_error("test step stride"); step.put(hstep,4); }
        mtp_qsa_append(raw.p+(size_t)pos*D,n,device_pos?step.p:nullptr,pos,cells,dest,gamma.p,scaling,cs);
    };
    append(history.p,0,2050,false); append(history.p,2050,cells-2050,false);
    auto inspect=[&](float* source,int n,int window) {
        int hstep[4]={n-1,n,n/4,n}; step.put(hstep,4);
        mtp_qsa_select(source,query.p,step.p,window,groups,cap,s,scores.p,local.p,att.p,ids.p,cs);
        check(cudaStreamSynchronize(cs));
        const int base=window && n>window ? ((n-window+3)/4)*4 : 0;
        std::vector<int> ranked;
        for (int i=base/4;i<n/4;++i) ranked.push_back(i);
        // All four learned-query substitutes read axis 64, outside the rotary part:
        // with these keys the score increases strictly with the number of hits in the group.
        auto count=[&](int b) { int hits=0; for(int j=0;j<4;++j) hits+=int(x[(4*b+j)*D+64]); return hits; };
        std::stable_sort(ranked.begin(),ranked.end(),[&](int u,int v){return count(u)>count(v);});
        if(ranked.size()>512) ranked.resize(512);
        std::vector<int> want;
        for(int b:ranked) for(int j=0;j<4;++j) want.push_back(b*4+j);
        for(int i=n/4*4;i<n;++i) want.push_back(i);
        std::sort(want.begin(),want.end());
        int out_step[4]; check(cudaMemcpy(out_step,att.p,sizeof(out_step),cudaMemcpyDeviceToHost));
        if(out_step[0]!=n-1 || out_step[1]!=n || out_step[3]!=int(want.size())) throw std::runtime_error("wrong causal width");
        std::vector<int> got(want.size());
        check(cudaMemcpy(got.data(),ids.p,got.size()*sizeof(int),cudaMemcpyDeviceToHost));
        if(got!=want) throw std::runtime_error("wrong group, partial group or stale suffix at "+std::to_string(n));
    };
    for(int n:{33,2048,2049,2050,2051,2052,8192,8193,8194,8195}) {
        inspect(history.p,n,0); inspect(history.p,n,4097);
    }
    const int prefix=8179;
    check(cudaMemcpy(restored.p,history.p,(size_t)prefix*D*sizeof(float),cudaMemcpyDeviceToDevice));
    for(int i=prefix;i<cells;++i) {
        std::swap(x[i*D+64],x[i*D+65]);
        check(cudaMemcpy(raw.p+(size_t)i*D,x.data()+(size_t)i*D,D*sizeof(float),cudaMemcpyHostToDevice));
        append(history.p,i,1,true); append(restored.p,i,1,true);
        inspect(history.p,i+1,0); inspect(restored.p,i+1,0);
    }
    check(cudaStreamDestroy(cs));
}
int main(int argc,char** argv) {
    if(!geometry()) return 1;
    std::puts("40 target layers and 1048576 QSA query widths OK");
    if(argc==2 && !std::strcmp(argv[1],"--geometry")) return 0;
    int devices=0; if(cudaGetDeviceCount(&devices)!=cudaSuccess || devices==0) return 77;
    try { test_cuda(); } catch(const std::exception& e){ std::fprintf(stderr,"%s\n",e.what());return 1; }
    std::puts("MTP QSA CUDA: full and windowed selection, rewrite and prefix restore OK");
    return 0;
}
