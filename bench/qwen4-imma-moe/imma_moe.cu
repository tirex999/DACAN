// bench/qwen4-imma-moe/imma_moe.cu — standalone-проба SM75 для экспертных точек NVFP4:
//   арм B (эталон): арифметика движка — Split<40>::load/apply, дословно из
//     src/kernels/cuda/iq_kernels.cu (родословная llama.cpp vecdotq.cuh, MIT), dp4a на CUDA-ядрах;
//   арм C (кандидат): mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 — один варп на 8 строк,
//     одна инструкция на 16-значный сабблок NVFP4, скейлы UE4M3/d_x применяются после int32-аккумуляции.
// Оба арма читают один и тот же blob фикстуры и одни и те же активации q8_1 — diff() изолирует ядро точки.
// НЕ часть боевого рантайма: только паритет и тайминг.
//
// Запуск: imma_moe <rrXX.tpm> [G групп=16] [повторов=100]
// Фикстура — TPM1/TPM2 из bench/qwen4-tp2-moe/extract_fixture.py (H=2048, F=512, layer 0, NVFP4).

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int H = 2048;              // n_embd — K точки gate/up
constexpr int F = 512;               // n_ff — строк на проекцию
constexpr int GU_ROWS = 2 * F;       // gate + up
constexpr int GU_ROW_BYTES = (H / QK_NVFP4) * 36;
constexpr int D_ROW_BYTES = (F / QK_NVFP4) * 36;
constexpr size_t UP_OFF = (size_t) F * GU_ROW_BYTES;
constexpr size_t DOWN_OFF = UP_OFF + (size_t) F * GU_ROW_BYTES;
constexpr size_t BLOB_BYTES = DOWN_OFF + (size_t) H * D_ROW_BYTES + 16;

void check(cudaError_t s, const char* at) {
    if (s != cudaSuccess) throw std::runtime_error(std::string(at) + ": " + cudaGetErrorString(s));
}

// ---------------------------------------------------------------- llama.cpp-хелперы (копия из iq_kernels.cu)
__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) { return ((const int*) x)[i32]; }

__device__ __forceinline__ int2 get_int_from_table_16(const int& q4, const int8_t* table) {
    const uint32_t* table32 = (const uint32_t*) table;
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

#define ggml_cuda_dp4a(a, b, c) __dp4a((a), (b), (c))

// UE4M3 -> float; kvalues_fp4 хранит удвоенные E2M1, поэтому деление на 2 здесь (как в движке).
__device__ __forceinline__ float ue4m3_to_f32(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xF, man = x & 0x7;
    return exp == 0 ? (float) man * 0.0009765625f : __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---------------------------------------------------------------- арм B: Split<40> (движок, дословно)
struct W40 { int2 v0[2], v1[2]; float dw[2]; };

__device__ __forceinline__ W40 load40(const block_nvfp4* b4, int iqs) {
    W40 r;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int iqs0 = iqs + 2 * i;
        r.v0[i] = get_int_from_table_16(get_int_b4(b4->qs, iqs0), kvalues_fp4);
        r.v1[i] = get_int_from_table_16(get_int_b4(b4->qs, iqs0 + 1), kvalues_fp4);
        r.dw[i] = ue4m3_to_f32(b4->d[iqs0 >> 1]);
    }
    return r;
}

__device__ __forceinline__ float apply40(const W40& r, const block_q8_1* bq8_1, int iqs) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int is = (iqs + 2 * i) >> 1;
        const block_q8_1* bq8 = bq8_1 + (is >> 1);
        const int i8 = (is & 1) << 2;
        int sumi = ggml_cuda_dp4a(r.v0[i].x, get_int_b4(bq8->qs, i8 + 0), 0);
        sumi = ggml_cuda_dp4a(r.v0[i].y, get_int_b4(bq8->qs, i8 + 2), sumi);
        sumi = ggml_cuda_dp4a(r.v1[i].x, get_int_b4(bq8->qs, i8 + 1), sumi);
        sumi = ggml_cuda_dp4a(r.v1[i].y, get_int_b4(bq8->qs, i8 + 3), sumi);
        const float d = r.dw[i] * __low2float(bq8->ds);
        sum += d * (float) sumi;
    }
    return sum;
}

// Арм B: один варп на выходную строку; W декодируется один раз на (блок, часть) и применяется к N токенам.
__global__ void dot_dp4a_kernel(const unsigned long long* __restrict__ grp_blob,
                                const int32_t* __restrict__ grp_tok,
                                const block_q8_1* __restrict__ xq, int nb, int q8nb, int rows, int n_first,
                                int row_bytes, size_t second_off, int tokens_per, float* __restrict__ out) {
    const int r = blockIdx.x, g = blockIdx.y, lane = threadIdx.x;
    if (r >= rows) return;
    const uint8_t* row = (const uint8_t*) grp_blob[g] +
        (r < n_first ? (size_t) r * row_bytes : second_off + (size_t) (r - n_first) * row_bytes);
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int k = lane; k < nb * 2; k += 32) {
        const int kbx = k >> 1, iqs = 4 * (k & 1);
        const W40 w = load40((const block_nvfp4*) row + kbx, iqs);
        for (int t = 0; t < tokens_per; ++t)
            acc[t] += apply40(w, xq + (size_t) grp_tok[g * 8 + t] * q8nb + kbx * 2, iqs);
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        acc[t] = warp_sum(acc[t]);
        if (lane == 0 && t < tokens_per) out[((size_t) g * rows + r) * 8 + t] = acc[t];
    }
}

// ---------------------------------------------------------------- арм C: INT8 IMMA m8n8k16 (SM75)
// Один варп — плитка 8 строк × 8 столбцов-токенов, одна инструкция на 16-значный сабблок NVFP4.
__global__ void dot_imma_kernel(const unsigned long long* __restrict__ grp_blob,
                                const int32_t* __restrict__ grp_tok,
                                const block_q8_1* __restrict__ xq, int nb, int q8nb, int rows, int n_first,
                                int row_bytes, size_t second_off, int tokens_per, float* __restrict__ out) {
    const int g = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = blockIdx.x * 32 + warp * 8;
    const int rr = r0 + (lane >> 2);
    if (rr >= rows) return;
    const uint8_t* blob = (const uint8_t*) grp_blob[g];
    const uint8_t* row = blob + (rr < n_first ? (size_t) rr * row_bytes
                                              : second_off + (size_t) (rr - n_first) * row_bytes);
    const int col0 = (lane & 3) * 2;
    const int tok0 = col0 < tokens_per ? grp_tok[g * 8 + col0] : -1;
    const int tok1 = col0 + 1 < tokens_per ? grp_tok[g * 8 + col0 + 1] : -1;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int kb = 0; kb < nb; ++kb) {
        const block_nvfp4* b4 = (const block_nvfp4*) row + kb;
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint8_t* qbyte = b4->qs + sb * 8;
            const int v = (lane & 3) * 4;
            int pa = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int vi = v + i;
                const uint8_t byte = qbyte[vi & 7];
                const int code = (vi >> 3) ? ((byte >> 4) & 0xF) : (byte & 0xF);
                pa |= ((int) (uint8_t) kvalues_fp4[code]) << (8 * i);
            }
            const int q8b = kb * 2 + (sb >> 1);
            const int intra = (sb & 1) * 16 + (lane & 3) * 4;
            const int cb = lane >> 2;                       // столбец B-фрагмента = groupID
            int pb = 0;
            if (cb < tokens_per) pb = get_int_b4((xq + (size_t) grp_tok[g * 8 + cb] * q8nb + q8b)->qs, intra >> 2);
            int c0, c1;
            asm volatile(
                "mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};"
                : "=r"(c0), "=r"(c1)
                : "r"(pa), "r"(pb), "r"(0), "r"(0));
            const float dw = ue4m3_to_f32(b4->d[sb]);
            if (tok0 >= 0) acc0 += dw * __low2float((xq + (size_t) tok0 * q8nb + q8b)->ds) * (float) c0;
            if (tok1 >= 0) acc1 += dw * __low2float((xq + (size_t) tok1 * q8nb + q8b)->ds) * (float) c1;
        }
    }
    if (tok0 >= 0) out[((size_t) g * rows + rr) * 8 + col0] = acc0;
    if (tok1 >= 0) out[((size_t) g * rows + rr) * 8 + col0 + 1] = acc1;
}

// ---------------------------------------------------------------- фикстура TPM1/TPM2
std::vector<uint8_t> read_fixture(const char* path, int& count, std::vector<int>& expert_ids) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open fixture");
    char magic[4];
    uint32_t hdr[4]{};
    f.read(magic, 4);
    f.read((char*) hdr, sizeof(hdr));
    if (std::memcmp(magic, "TPM1", 4) && std::memcmp(magic, "TPM2", 4))
        throw std::runtime_error("not a TPM1/TPM2 fixture");
    if (hdr[0] != H || hdr[1] != F || hdr[3] != 0 || hdr[2] == 0 || hdr[2] > 256)
        throw std::runtime_error("fixture dims mismatch");
    count = (int) hdr[2];
    std::vector<uint8_t> blob((size_t) count * BLOB_BYTES);
    for (int i = 0; i < count; ++i) {
        int32_t e;
        f.read((char*) &e, 4);
        expert_ids.push_back(e);
        f.read((char*) (blob.data() + (size_t) i * BLOB_BYTES), BLOB_BYTES);
        if (!f) throw std::runtime_error("short fixture");
    }
    return blob;
}

// q8_1-квантизация активаций на хосте (d и сумма в half2, как block_q8_1).
std::vector<block_q8_1> quantize_q8_1(const std::vector<float>& x, int tokens, int K) {
    std::vector<block_q8_1> out((size_t) tokens * (K / 32));
    for (int t = 0; t < tokens; ++t) {
        for (int b = 0; b < K / 32; ++b) {
            const float* src = &x[(size_t) t * K + b * 32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
            const float d = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
            int isum = 0;
            block_q8_1& q = out[(size_t) t * (K / 32) + b];
            for (int i = 0; i < 32; ++i) {
                const int qv = (int) std::lround(src[i] * inv);
                q.qs[i] = (int8_t) qv;
                isum += qv;
            }
            q.ds = __floats2half2_rn(d, (float) isum);
        }
    }
    return out;
}

struct LaunchCtx {
    int which;                        // 0 = dp4a, 1 = imma
    const unsigned long long* blobs;
    const int32_t* toks;
    const block_q8_1* xq;
    int nb, q8nb, rows, n_first, row_bytes, tokens_per, groups;
    size_t second_off;
    float* out;
};

void dispatch(void* p) {
    const LaunchCtx& c = *(const LaunchCtx*) p;
    if (c.which == 0)
        dot_dp4a_kernel<<<dim3(c.rows, c.groups), 32>>>(c.blobs, c.toks, c.xq, c.nb, c.q8nb, c.rows, c.n_first,
                                                        c.row_bytes, c.second_off, c.tokens_per, c.out);
    else
        dot_imma_kernel<<<dim3((c.rows + 31) / 32, c.groups), 128>>>(c.blobs, c.toks, c.xq, c.nb, c.q8nb, c.rows,
                                                                    c.n_first, c.row_bytes, c.second_off,
                                                                    c.tokens_per, c.out);
}

float run_timed(void (*launch)(void*), void* ctx, cudaStream_t stream, int reps) {
    cudaEvent_t t0, t1;
    check(cudaEventCreate(&t0), "event");
    check(cudaEventCreate(&t1), "event");
    for (int i = 0; i < 5; ++i) launch(ctx);
    check(cudaStreamSynchronize(stream), "warm");
    std::vector<float> ms;
    for (int i = 0; i < reps; ++i) {
        check(cudaEventRecord(t0, stream), "ev");
        launch(ctx);
        check(cudaEventRecord(t1, stream), "ev");
        check(cudaEventSynchronize(t1), "ev sync");
        float v = 0;
        check(cudaEventElapsedTime(&v, t0, t1), "elapsed");
        ms.push_back(v);
    }
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2] * 1000.0f;   // медиана, µs
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::fprintf(stderr, "usage: imma_moe <fixture.tpm> [groups=16] [reps=100]\n");
            return 2;
        }
        const int G = argc > 2 ? std::atoi(argv[2]) : 16;
        const int reps = argc > 3 ? std::atoi(argv[3]) : 100;

        int count = 0;
        std::vector<int> expert_ids;
        auto fixture = read_fixture(argv[1], count, expert_ids);
        std::printf("fixture: %s, experts=%d, blob=%zu B\n", argv[1], count, BLOB_BYTES);

        check(cudaSetDevice(0), "device");

        std::vector<unsigned long long> blob_ptrs(G);
        for (int g = 0; g < G; ++g) {
            uint64_t p = 0;
            check(cudaMalloc((void**) &p, BLOB_BYTES), "malloc blob");
            check(cudaMemcpy((void*) p, fixture.data() + (size_t) (g % count) * BLOB_BYTES, BLOB_BYTES,
                             cudaMemcpyHostToDevice), "copy blob");
            blob_ptrs[g] = p;
        }
        unsigned long long* d_blobs = nullptr;
        check(cudaMalloc((void**) &d_blobs, G * sizeof(unsigned long long)), "malloc ptrs");
        check(cudaMemcpy(d_blobs, blob_ptrs.data(), G * sizeof(unsigned long long), cudaMemcpyHostToDevice),
              "copy ptrs");

        int32_t* d_toks = nullptr;
        check(cudaMalloc((void**) &d_toks, G * 8 * sizeof(int32_t)), "malloc toks");

        const int TOKENS = 8;
        std::vector<float> x((size_t) TOKENS * H);
        for (int t = 0; t < TOKENS; ++t)
            for (int h = 0; h < H; ++h)
                x[(size_t) t * H + h] = std::sin(0.011f * (h + 3 * t)) + 0.3f * std::cos(0.017f * h + t);
        auto xq = quantize_q8_1(x, TOKENS, H);
        block_q8_1* d_xq = nullptr;
        check(cudaMalloc((void**) &d_xq, xq.size() * sizeof(block_q8_1)), "malloc xq");
        check(cudaMemcpy(d_xq, xq.data(), xq.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice), "copy xq");

        struct Shape { const char* name; int rows, n_first, row_bytes, nb, q8nb; size_t second_off; };
        const Shape shapes[2] = {
            {"gu  (1024 x 2048)", GU_ROWS, F, GU_ROW_BYTES, H / QK_NVFP4, H / 32, UP_OFF},
            {"down (2048 x 512)", H, H, D_ROW_BYTES, F / QK_NVFP4, F / 32, 0},
        };

        float* d_out = nullptr;
        check(cudaMalloc((void**) &d_out, (size_t) G * H * 8 * sizeof(float)), "malloc out");
        cudaStream_t stream;
        check(cudaStreamCreate(&stream), "stream");
        int failures = 0;

        for (const Shape& sh : shapes) {
            std::printf("--- %s\n", sh.name);
            for (int N : {1, 2, 4, 8}) {
                std::vector<int32_t> toks(G * 8, 0);
                for (int g = 0; g < G; ++g)
                    for (int t = 0; t < N; ++t) toks[g * 8 + t] = t;
                check(cudaMemcpy(d_toks, toks.data(), toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
                      "copy toks");
                LaunchCtx c{0, d_blobs, d_toks, d_xq, sh.nb, sh.q8nb, sh.rows, sh.n_first, sh.row_bytes, N, G,
                            sh.second_off, d_out};
                dispatch(&c);
                check(cudaStreamSynchronize(stream), "B");
                std::vector<float> hB((size_t) G * sh.rows * 8), hC((size_t) G * sh.rows * 8);
                check(cudaMemcpy(hB.data(), d_out, hB.size() * sizeof(float), cudaMemcpyDeviceToHost), "dlB");
                c.which = 1;
                dispatch(&c);
                check(cudaStreamSynchronize(stream), "C");
                check(cudaMemcpy(hC.data(), d_out, hC.size() * sizeof(float), cudaMemcpyDeviceToHost), "dlC");
                double delta = 0, norm = 0, maxabs = 0;
                for (int g = 0; g < G; ++g)
                    for (int r = 0; r < sh.rows; ++r)
                        for (int t = 0; t < N; ++t) {
                            const size_t i = ((size_t) g * sh.rows + r) * 8 + t;
                            const double d = (double) hC[i] - hB[i];
                            delta += d * d;
                            norm += (double) hB[i] * hB[i];
                            maxabs = std::max(maxabs, std::fabs(d));
                        }
                const double rel = norm ? std::sqrt(delta / norm) : 0.0;
                const bool ok = rel <= 3e-4;
                if (!ok) ++failures;
                c.which = 0;
                const float usB = run_timed(dispatch, &c, stream, reps);
                c.which = 1;
                const float usC = run_timed(dispatch, &c, stream, reps);
                std::printf("N=%d relL2=%.2e maxabs=%.2e %s | dp4a %8.1f us  imma %8.1f us  x%.2f\n",
                            N, rel, maxabs, ok ? "OK" : "FAIL", usB, usC, usB / usC);
            }
        }

        std::printf(failures ? "PARITY FAILED (%d)\n" : "PARITY OK\n", failures);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
