// bench/micro/warp_xor_bench.cu - standalone microbenchmark of warp_xor.cuh against __shfl_xor, not part of the build.
//   hipcc  --offload-arch=gfx1010 -O3 -std=c++17 [-mcumode] -I../../src/poly warp_xor_bench.cu -o warp_xor_bench   (raw clang: -x hip -D__HIP_PLATFORM_AMD__=1)
//   nvcc   -arch=sm_89 -O3 -I../../src/poly warp_xor_bench.cu -o warp_xor_bench       (the CUDA build has no DPP: both arms are __shfl_xor)
// Each arm is a chain of dependent butterfly reductions, one per iteration, so it measures the latency of the exchange the
// decode kernels wait on.  The two arms must give the same bits; the program exits 1 if they do not.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#define RT(x) hip##x
#define SHFL(v, o) __shfl_xor((v), (o))
#else
#include <cuda_runtime.h>
#define RT(x) cuda##x
#define SHFL(v, o) __shfl_xor_sync(0xffffffffu, (v), (o))
#endif
#include "warp_xor.cuh"

#define CK(call) do { auto e_ = (call); if (e_ != RT(Success)) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, #call); std::exit(2); } } while (0)

using strata::poly::warp_xor_f32;
using strata::poly::warp_sum32;

enum Kind { SUM32 = 0, SUM16 = 1, MAXSUM = 2, MAX32 = 3 };

template <int K, bool DPP>
__device__ __forceinline__ float step(float v) {
    if constexpr (K == SUM32) {
        if constexpr (DPP) return warp_sum32(v);
        v += SHFL(v, 16); v += SHFL(v, 8); v += SHFL(v, 4); v += SHFL(v, 2); v += SHFL(v, 1);
        return v;
    } else if constexpr (K == SUM16) {   // the 16-lane sum of the expert kernels' output rows
        if constexpr (DPP) {
            v += warp_xor_f32<8>(v); v += warp_xor_f32<4>(v); v += warp_xor_f32<2>(v); v += warp_xor_f32<1>(v);
        } else {
            v += SHFL(v, 8); v += SHFL(v, 4); v += SHFL(v, 2); v += SHFL(v, 1);
        }
        return v;
    } else if constexpr (K == MAXSUM) {  // the q8_1 quantiser's amax and sum of the expert gate/up kernel
        float a = fabsf(v), s = v;
        if constexpr (DPP) {
            a = fmaxf(a, SHFL(a, 16)); s += warp_xor_f32<16>(s);   // the max stays a shuffle: see warp_xor.cuh
            a = fmaxf(a, SHFL(a, 8)); s += warp_xor_f32<8>(s);
            a = fmaxf(a, SHFL(a, 4)); s += warp_xor_f32<4>(s);
            a = fmaxf(a, SHFL(a, 2)); s += warp_xor_f32<2>(s);
            a = fmaxf(a, SHFL(a, 1)); s += warp_xor_f32<1>(s);
        } else {
            a = fmaxf(a, SHFL(a, 16)); s += SHFL(s, 16);
            a = fmaxf(a, SHFL(a, 8)); s += SHFL(s, 8);
            a = fmaxf(a, SHFL(a, 4)); s += SHFL(s, 4);
            a = fmaxf(a, SHFL(a, 2)); s += SHFL(s, 2);
            a = fmaxf(a, SHFL(a, 1)); s += SHFL(s, 1);
        }
        return a * 0.5f + s * (1.0f / 32.0f);
    } else {
        if constexpr (false) {   // a DPP max is slower (see warp_xor.cuh); both arms are the shuffle, as a control
        } else {
            v = fmaxf(v, SHFL(v, 16)); v = fmaxf(v, SHFL(v, 8)); v = fmaxf(v, SHFL(v, 4));
            v = fmaxf(v, SHFL(v, 2)); v = fmaxf(v, SHFL(v, 1));
        }
        return v;
    }
}

template <int K, bool DPP>
__global__ void chain(const float* __restrict__ in, float* __restrict__ out, int iters) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    float v = in[t];
    float bias = in[(t * 7 + 3) & (gridDim.x * blockDim.x - 1)];
    for (int i = 0; i < iters; ++i) {
        v = step<K, DPP>(v) * (K == MAX32 ? 1.0f : 0.03125f) + bias * 1e-3f;
        if (K == MAX32) v = v - bias * 0.5f;   // keeps the chain dependent without growing
    }
    out[t] = v;
}

template <int K>
static bool run(const char* name, const float* d_in, float* d_o0, float* d_o1, int blocks, int threads, int iters, int reps) {
    RT(Event_t) e0, e1;
    CK(RT(EventCreate)(&e0)); CK(RT(EventCreate)(&e1));
    std::vector<float> ms[2];
    for (int r = 0; r < reps; ++r) {
        for (int arm = 0; arm < 2; ++arm) {   // interleaved arms
            float* o = arm ? d_o1 : d_o0;
            CK(RT(EventRecord)(e0));
            if (arm) chain<K, true><<<blocks, threads>>>(d_in, o, iters); else chain<K, false><<<blocks, threads>>>(d_in, o, iters);
            CK(RT(EventRecord)(e1)); CK(RT(EventSynchronize)(e1));
            float t = 0; CK(RT(EventElapsedTime)(&t, e0, e1));
            ms[arm].push_back(t);
        }
    }
    const size_t n = (size_t) blocks * threads;
    std::vector<float> a(n), b(n);
    CK(RT(Memcpy)(a.data(), d_o0, n * 4, RT(MemcpyDeviceToHost)));
    CK(RT(Memcpy)(b.data(), d_o1, n * 4, RT(MemcpyDeviceToHost)));
    const bool same = std::memcmp(a.data(), b.data(), n * 4) == 0;
    for (auto& v : ms) std::sort(v.begin(), v.end());
    const double steps = (double) iters;
    const double ns0 = ms[0][reps / 2] * 1e6 / steps, ns1 = ms[1][reps / 2] * 1e6 / steps;   // per iteration of one wave's chain, all waves in parallel
    std::printf("%-8s shfl %8.3f ms (%6.1f ns/iter)  dpp %8.3f ms (%6.1f ns/iter)  dpp/shfl %.3f  bits %s\n", name, ms[0][reps / 2], ns0,
                ms[1][reps / 2], ns1, ms[1][reps / 2] / ms[0][reps / 2], same ? "identical" : "DIFFER");
    return same;
}

int main(int argc, char** argv) {
    const int blocks = argc > 1 ? std::atoi(argv[1]) : 1024, threads = 256, iters = argc > 2 ? std::atoi(argv[2]) : 20000, reps = 7;
    const size_t n = (size_t) blocks * threads;
    std::vector<float> h(n);
    unsigned s = 12345u;
    for (auto& x : h) { s = s * 1664525u + 1013904223u; x = ((s >> 8) & 0xffff) / 32768.0f - 1.0f; }
    float *d_in, *d_o0, *d_o1;
    CK(RT(Malloc)(&d_in, n * 4)); CK(RT(Malloc)(&d_o0, n * 4)); CK(RT(Malloc)(&d_o1, n * 4));
    CK(RT(Memcpy)(d_in, h.data(), n * 4, RT(MemcpyHostToDevice)));
#if defined(STRATA_WARP_XOR_DPP)
    std::printf("arm B = DPP row_xmask / permlanex16\n");
#else
    std::printf("arm B = __shfl_xor as well (no DPP on this target): the two arms should be equal\n");
#endif
    std::printf("%d blocks x %d threads, %d dependent iterations, median of %d interleaved reps\n", blocks, threads, iters, reps);
    bool ok = true;
    ok &= run<SUM32>("sum32", d_in, d_o0, d_o1, blocks, threads, iters, reps);
    ok &= run<SUM16>("sum16", d_in, d_o0, d_o1, blocks, threads, iters, reps);
    ok &= run<MAXSUM>("max+sum", d_in, d_o0, d_o1, blocks, threads, iters, reps);
    ok &= run<MAX32>("max32", d_in, d_o0, d_o1, blocks, threads, iters, reps);
    return ok ? 0 : 1;
}
