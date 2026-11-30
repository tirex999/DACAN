// Blackwell SM120a register MMA. The original DACAN expert blocks stay in their packed layout.
#include "dacan/kernels/sm120_nvfp4.hpp"
#include "dacan/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace dacan::kernels {
namespace {
struct Block {
    uint8_t scale[4];       // Four UE4M3 multipliers, one per 16 E2M1 numbers.
    uint32_t bits[8];
};
struct Q8 { __half d, sum; int8_t q[32]; };
static_assert(sizeof(Block) == 36 && sizeof(Q8) == 36);
constexpr int threads = 128;
constexpr int warps = threads / 32;

__host__ __device__ size_t packed_stride(int k) {
    return sizeof(float) + size_t(k / 64) * sizeof(Block);
}

enum class Input { half, q8, swiglu };
template<Input kind>
__device__ float value(const void* data, int row, int k, int col) {
    if constexpr (kind == Input::half) {
        return __half2float(static_cast<const __half*>(data)[size_t(row) * k + col]);
    } else if constexpr (kind == Input::q8) {
        const auto& q = static_cast<const Q8*>(data)[size_t(row) * (k / 32) + col / 32];
        return __half2float(q.d) * q.q[col % 32];
    } else {
        const float* gu = static_cast<const float*>(data) + size_t(row) * 2 * k;
        const float g = gu[col];
        return (g / (1.f + __expf(-g))) * gu[k + col];
    }
}

// Pack each activation row once, independently of the number of output tiles.
// Row normalization covers the full FP16 range. The local scale is rounded to
// E4M3 before dividing by it, so the encoder and Tensor Core use the same scale.
template<Input kind>
__global__ void pack_rows(const void* data, int k, const int32_t* tokens, const int32_t* starts,
                          const int32_t* groups, uint8_t* packed) {
    const int e = blockIdx.x;
    if (groups && e >= starts[*groups]) return;
    const int row = tokens ? tokens[e] : e;
    const int tid = threadIdx.x, lane = tid % 32;
    float peak = 0.f;
    for (int i = tid; i < k; i += threads)
        peak = fmaxf(peak, fabsf(value<kind>(data, row, k, i)));
    for (int s = 16; s; s /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, s));
    __shared__ float peaks[warps], multiplier;
    if (lane == 0) peaks[tid / 32] = peak;
    __syncthreads();
    uint8_t* dst = packed + size_t(e) * packed_stride(k);
    if (tid == 0) {
        float max_row = 0.f;
        for (int w = 0; w < warps; ++w) max_row = fmaxf(max_row, peaks[w]);
        multiplier = max_row == 0.f ? 1.f : fmaxf(max_row / 2688.f, 1.e-30f);
        *reinterpret_cast<float*>(dst) = multiplier;
    }
    __syncthreads();
    Block* blocks = reinterpret_cast<Block*>(dst + sizeof(float));
    const float norm = 1.f / multiplier;
    for (int base = 0; base < k; base += 2 * threads) {
        const int col = base + 2 * tid;
        const float a = col < k ? value<kind>(data, row, k, col) : 0.f;
        const float b = col < k ? value<kind>(data, row, k, col + 1) : 0.f;
        float mx = fmaxf(fabsf(a), fabsf(b));
        for (int s = 4; s; s /= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s, 8));
        const __nv_fp8_e4m3 scale(mx * norm / 6.f);
        const float rounded = static_cast<float>(scale);
        const float inv = rounded == 0.f ? 0.f : norm / rounded;
        unsigned byte = __nv_cvt_float2_to_fp4x2(make_float2(a * inv, b * inv), __NV_E2M1, cudaRoundNearest);
        byte |= __shfl_down_sync(0xffffffffu, byte, 1, 4) << 8;
        byte |= __shfl_down_sync(0xffffffffu, byte, 2, 4) << 16;
        if (col < k) {
            if ((tid % 8) == 0) blocks[col / 64].scale[(col % 64) / 16] = scale.__x;
            if ((tid % 4) == 0) blocks[col / 64].bits[(col % 64) / 8] = byte;
        }
    }
}

__device__ __forceinline__ unsigned compact_nibbles(unsigned x) {
    x &= 0x0f0f0f0f;
    x = (x | (x >> 4)) & 0x00ff00ff;
    return (x | (x >> 8)) & 0xffff;
}

// DACAN pairs weight i with i+8 in each byte; MMA wants eight consecutive nibbles.
__device__ __forceinline__ unsigned weight_register(const Block& b, int octet) {
    const int i = octet & ~1, shift = (octet & 1) * 4;
    return compact_nibbles(b.bits[i] >> shift) | (compact_nibbles(b.bits[i + 1] >> shift) << 16);
}
__device__ __forceinline__ unsigned scales(const Block& b) {
    unsigned result = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned char sc = b.scale[i];
        result |= unsigned(sc == 0x7f ? 0 : sc & 0x7f) << (8 * i);
    }
    return result;
}
__device__ __forceinline__ void mma(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                    unsigned b0, unsigned b1, unsigned sa, unsigned sb) {
    const unsigned short zero = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col."
                 "f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                 "{%10}, {%12,%12}, {%11}, {%12,%12};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "h"(zero));
}

struct Routing {
    const unsigned long long* blobs;
    const int32_t* starts;
    const int32_t* count;
    const int32_t* dst;
};
template<bool grouped, bool gate_up>
__global__ void product(NativeExpertLayout shape, const uint8_t* single, Routing route,
                        const uint8_t* packed, int rows, float* out) {
    const int k = gate_up ? int(shape.n_embd) : int(shape.n_ff);
    const int n = gate_up ? int(shape.n_ff) : int(shape.n_embd);
    const int role = gate_up ? int(blockIdx.z) : 2;
    const int first = (blockIdx.x * warps + threadIdx.x / 32) * 16;
    if (first >= n) return;
    const int lane = threadIdx.x % 32, r = first + lane / 4, quarter = lane % 4;
    const int ng = grouped ? *route.count : 1;
    for (int g = grouped ? int(blockIdx.y) : 0; g < ng; g += grouped ? int(gridDim.y) : 1) {
        const int begin = grouped ? route.starts[g] : int(blockIdx.y) * 8;
        const int end = grouped ? route.starts[g + 1] : rows;
        if (begin >= end) continue;
        const uint8_t* blob = grouped ? reinterpret_cast<const uint8_t*>(route.blobs[g]) : single;
        const auto* weights = reinterpret_cast<const Block*>(blob + (role == 0 ? 0 : role == 1 ? shape.up_off : shape.down_off));
        const float global = reinterpret_cast<const float*>(blob + shape.scale_off)[role];
        for (int e = begin; e < end; e += grouped ? 8 : int(gridDim.y) * 8) {
            const int input = e + lane / 4;
            const auto* x = input < end ? reinterpret_cast<const Block*>(packed + size_t(input) * packed_stride(k) + sizeof(float)) : nullptr;
            float d[4] = {};
            for (int i = 0; i < k / 64; ++i) {
                const auto& a = weights[size_t(r) * (k / 64) + i];
                const auto& a8 = weights[size_t(r + 8) * (k / 64) + i];
                mma(d, weight_register(a, quarter), weight_register(a8, quarter),
                    weight_register(a, 4 + quarter), weight_register(a8, 4 + quarter),
                    x ? x[i].bits[quarter] : 0, x ? x[i].bits[4 + quarter] : 0,
                    scales((lane & 1) ? a8 : a), x ? scales(x[i]) : 0);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int token = e + 2 * quarter + j;
                if (token >= end) continue;
                const float factor = global * *reinterpret_cast<const float*>(packed + size_t(token) * packed_stride(k));
                const int dst = grouped && !gate_up ? route.dst[token] : token;
                float* column = out + size_t(dst) * (gate_up ? 2 * n : n) + (gate_up ? role * n : 0);
                column[r] = d[j] * factor;
                column[r + 8] = d[2 + j] * factor;
            }
        }
    }
}

template<bool group>
void products(const NativeExpertLayout& l, const void* blob, Routing route, int groups, int rows,
              float* gu, uint8_t* packed, float* out, cudaStream_t s) {
    const int h = int(l.n_ff), w = int(l.n_embd);
    const int tiles = group ? groups : std::min(65535, 1 + (rows - 1) / 8);
    product<group,true><<<dim3((h + 16*warps-1)/(16*warps),tiles,2),threads,0,s>>>(
        l, static_cast<const uint8_t*>(blob), route, packed, rows, gu);
    pack_rows<Input::swiglu><<<rows,threads,0,s>>>(gu,h,nullptr,route.starts,route.count,packed);
    product<group,false><<<dim3((w + 16*warps-1)/(16*warps),tiles),threads,0,s>>>(
        l, static_cast<const uint8_t*>(blob), route, packed, rows, out);
}

void report(Sm120Phase phase) {
    static std::atomic_flag prefill = ATOMIC_FLAG_INIT, decode = ATOMIC_FLAG_INIT;
    auto& seen = phase == Sm120Phase::prefill ? prefill : decode;
    if (!seen.test_and_set(std::memory_order_relaxed)) {
        int device = -1;
        cudaGetDevice(&device);
        std::fprintf(stderr, "dacan: SM120 native NVFP4 MMA %s on CUDA device %d\n",
                     phase == Sm120Phase::prefill ? "prefill" : "decode", device);
    }
}
} // namespace

bool sm120_fp4_enabled(Sm120Phase phase) {
    static const unsigned mask = []() -> unsigned {
        const char* value = std::getenv("DACAN_SM120_NVFP4");
        if (!value) return 0;
        if (std::strcmp(value,"1") == 0) return 3;
        if (std::strcmp(value,"prefill") == 0) return 1;
        return std::strcmp(value,"decode") == 0 ? 2 : 0;
    }();
    if (!(mask & (phase == Sm120Phase::prefill ? 1u : 2u))) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    thread_local int last = -1;
    thread_local bool supported = false;
    if (last != dev) {
        int major = 0, minor = 0;
        supported = cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev) == cudaSuccess &&
                    major == 12 && minor == 0;
        last = dev;
    }
    return supported;
}
bool sm120_fp4_shape(int64_t w, int64_t h) {
    return w > 0 && h > 0 && w <= INT32_MAX && h <= INT32_MAX && w % 64 == 0 && h % 64 == 0;
}
void sm120_fp4_prefill(const NativeExpertLayout& l, const void* blob, const uint16_t* x, int rows,
                       float* gu, float* out, void* workspace, size_t bytes, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    auto* packed = static_cast<uint8_t*>(workspace);
    const int w = int(l.n_embd), h = int(l.n_ff);
    const int cap = int(std::min<size_t>(rows,bytes / packed_stride(std::max(w,h))));
    if (cap <= 0) return;
    for (int i = 0; i < rows; i += cap) {
        const int count = std::min(cap, rows - i);
        pack_rows<Input::half><<<count,threads,0,s>>>(x + size_t(i)*w,w,nullptr,nullptr,nullptr,packed);
        products<false>(l,blob,{},1,count,gu + size_t(i)*2*h,packed,out + size_t(i)*w,s);
    }
    report(Sm120Phase::prefill);
}
void sm120_fp4_grouped(const NativeExpertLayout& l, const unsigned long long* blobs, const int32_t* starts,
                       const int32_t* count, const int32_t* dst, const int32_t* tokens, int groups, int entries,
                       const void* x, float* gu, void* workspace, float* out, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    auto* packed = static_cast<uint8_t*>(workspace);
    pack_rows<Input::q8><<<entries,threads,0,s>>>(x,int(l.n_embd),tokens,starts,count,packed);
    products<true>(l,nullptr,{blobs,starts,count,dst},groups,entries,gu,packed,out,s);
    report(Sm120Phase::decode);
}
} // namespace dacan::kernels
