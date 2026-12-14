// src/poly/warp_xor_test.cu - warp_xor.cuh against __shfl_xor_sync: the partner lane of every xor (1, 2, 4, 8, 16), the sum of 32 lanes and
// the 16-lane sum (the butterflies of the expert kernels), on random values, special values and integers.  On gfx1010 the helpers are the DPP
// forms (row_xmask, v_permlanex16) and the reference is the shuffle; elsewhere both are the shuffle, so the test is the plumbing.  Bit for bit.
//
// usage: poly_warp_xor_test   (exit 0: all the same bits; 77: no GPU)
#include <cuda_runtime.h>

#include "warp_xor.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using strata::poly::warp_amax_sum32;
using strata::poly::warp_sum32;
using strata::poly::warp_xor_f32;
using strata::poly::warp_xor_i32;

constexpr int kThreads = 256;

// out[0..4]: the xor 1, 2, 4, 8, 16 partners of the float; out[5..9]: the same of its bits as an int
__global__ void partners(const float* in, uint32_t* out, int n) {
    const int t = blockIdx.x * kThreads + threadIdx.x;
    if (t >= n) return;
    const float v = in[t];
    const int b = __float_as_int(v);
    out[t * 10 + 0] = __float_as_uint(warp_xor_f32<1>(v));
    out[t * 10 + 1] = __float_as_uint(warp_xor_f32<2>(v));
    out[t * 10 + 2] = __float_as_uint(warp_xor_f32<4>(v));
    out[t * 10 + 3] = __float_as_uint(warp_xor_f32<8>(v));
    out[t * 10 + 4] = __float_as_uint(warp_xor_f32<16>(v));
    out[t * 10 + 5] = (uint32_t) warp_xor_i32<1>(b);
    out[t * 10 + 6] = (uint32_t) warp_xor_i32<2>(b);
    out[t * 10 + 7] = (uint32_t) warp_xor_i32<4>(b);
    out[t * 10 + 8] = (uint32_t) warp_xor_i32<8>(b);
    out[t * 10 + 9] = (uint32_t) warp_xor_i32<16>(b);
}

// out[0]: warp_sum32; out[1]: the 16-lane sum (xor 8, 4, 2, 1) as the down kernel writes it; out[2], out[3]: the same by __shfl_xor_sync, the loops
// the helpers replace; out[4], out[5]: the quantiser's fused amax and sum (warp_amax_sum32); out[6], out[7]: the loop it replaces
__global__ void sums(const float* in, float* out, int n) {
    const int t = blockIdx.x * kThreads + threadIdx.x;
    if (t >= n) return;
    const float v = in[t];
    float a = v;
    a += warp_xor_f32<8>(a);
    a += warp_xor_f32<4>(a);
    a += warp_xor_f32<2>(a);
    a += warp_xor_f32<1>(a);
    float r32 = v, r16 = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) r32 += __shfl_xor_sync(0xffffffffu, r32, o);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) r16 += __shfl_xor_sync(0xffffffffu, r16, o);
    float fa = fabsf(v), fs = v, ra = fabsf(v), rs = v;
    warp_amax_sum32(fa, fs);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ra = fmaxf(ra, __shfl_xor_sync(0xffffffffu, ra, o));
        rs += __shfl_xor_sync(0xffffffffu, rs, o);
    }
    out[t * 8 + 0] = warp_sum32(v);
    out[t * 8 + 1] = a;
    out[t * 8 + 2] = r32;
    out[t * 8 + 3] = r16;
    out[t * 8 + 4] = fa;
    out[t * 8 + 5] = fs;
    out[t * 8 + 6] = ra;
    out[t * 8 + 7] = rs;
}

__global__ void which_form(int* out) {
#if defined(STRATA_WARP_XOR_DPP)
    *out = 1;
#else
    *out = 0;
#endif
}

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("poly_warp_xor_test: no GPU\n");
        return 77;
    }
    int* d_dpp = nullptr;   // which form the device compile took: the macro is only defined in the device pass on gfx1010
    cudaMalloc(&d_dpp, sizeof(int));
    which_form<<<1, 1>>>(d_dpp);
    int dpp = -1;
    cudaMemcpy(&dpp, d_dpp, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_dpp);
    std::printf("poly_warp_xor_test: the device code uses the %s form\n", dpp == 1 ? "DPP (row_xmask, v_permlanex16)" : "__shfl_xor_sync");
    constexpr int kBlocks = 64, n = kBlocks * kThreads;
    std::mt19937 rng(20241214);
    std::uniform_real_distribution<float> uni(-4.0f, 4.0f);
    std::vector<float> in(n);
    for (auto& x : in) x = uni(rng);
    // special values in lanes: zeros of both signs, denormals, large and small, infinities, a NaN; and integers, whose sums are exact
    const float special[] = {0.0f, -0.0f, 1e-40f, -1e-40f, 3.0e38f, -3.0e38f, 1.0f, -1.0f, INFINITY, -INFINITY, NAN, 65504.0f, 0.1f, 16777217.0f};
    for (size_t i = 0; i < in.size(); i += 7) in[i] = special[(i / 7) % (sizeof(special) / sizeof(special[0]))];
    for (int i = 4096; i < 8192; ++i) in[i] = (float) (int) (rng() % 2001) - 1000.0f;

    float *d_in = nullptr, *d_sum = nullptr;
    uint32_t* d_par = nullptr;
    cudaMalloc(&d_in, n * sizeof(float));
    cudaMalloc(&d_par, (size_t) n * 10 * sizeof(uint32_t));
    cudaMalloc(&d_sum, (size_t) n * 8 * sizeof(float));
    cudaMemcpy(d_in, in.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    partners<<<kBlocks, kThreads>>>(d_in, d_par, n);
    sums<<<kBlocks, kThreads>>>(d_in, d_sum, n);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("poly_warp_xor_test: a kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    std::vector<uint32_t> par((size_t) n * 10);
    std::vector<float> sm((size_t) n * 8);
    cudaMemcpy(par.data(), d_par, par.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(sm.data(), d_sum, sm.size() * sizeof(float), cudaMemcpyDeviceToHost);

    int bad_par = 0, bad_sum32 = 0, bad_sum16 = 0, bad_fused = 0;
    const int xors[5] = {1, 2, 4, 8, 16};
    for (int t = 0; t < n; ++t) {
        for (int k = 0; k < 5; ++k) {
            const uint32_t want = bits(in[t ^ xors[k]]);   // the partner lane of a warp (32 or 64 wide) is t ^ xor within the block
            if (par[(size_t) t * 10 + k] != want || par[(size_t) t * 10 + 5 + k] != want) {
                if (bad_par++ < 4) std::printf("  partner xor %d, thread %d: got %08x / %08x want %08x\n", xors[k], t, par[(size_t) t * 10 + k], par[(size_t) t * 10 + 5 + k], want);
            }
        }
        if (bits(sm[(size_t) t * 8 + 0]) != bits(sm[(size_t) t * 8 + 2])) {
            if (bad_sum32++ < 4) std::printf("  sum32, thread %d: got %08x want %08x\n", t, bits(sm[(size_t) t * 8 + 0]), bits(sm[(size_t) t * 8 + 2]));
        }
        if (bits(sm[(size_t) t * 8 + 1]) != bits(sm[(size_t) t * 8 + 3])) {
            if (bad_sum16++ < 4) std::printf("  sum16, thread %d: got %08x want %08x\n", t, bits(sm[(size_t) t * 8 + 1]), bits(sm[(size_t) t * 8 + 3]));
        }
    }
    for (int t = 0; t < n; ++t)
        if (bits(sm[(size_t) t * 8 + 4]) != bits(sm[(size_t) t * 8 + 6]) || bits(sm[(size_t) t * 8 + 5]) != bits(sm[(size_t) t * 8 + 7])) {
            if (bad_fused++ < 4) std::printf("  amax+sum, thread %d: got %08x %08x want %08x %08x\n", t, bits(sm[(size_t) t * 8 + 4]), bits(sm[(size_t) t * 8 + 5]), bits(sm[(size_t) t * 8 + 6]), bits(sm[(size_t) t * 8 + 7]));
        }
    // the sums of integers are exact: every lane of a warp holds the same number
    int bad_exact = 0;
    for (int w = 4096 / 32; w < 8192 / 32; ++w) {
        double want = 0.0;
        for (int l = 0; l < 32; ++l) want += in[w * 32 + l];
        for (int l = 0; l < 32; ++l) bad_exact += (sm[(size_t) (w * 32 + l) * 8 + 0] != (float) want);
    }
    std::printf("poly_warp_xor_test: partners %d bad of %d, sum32 %d bad, sum16 %d bad, amax+sum %d bad, exact integer sums %d bad\n", bad_par, n * 10, bad_sum32,
                bad_sum16, bad_fused, bad_exact);
    cudaFree(d_in);
    cudaFree(d_par);
    cudaFree(d_sum);
    const bool ok = bad_par == 0 && bad_sum32 == 0 && bad_sum16 == 0 && bad_fused == 0 && bad_exact == 0;
    std::printf("poly_warp_xor_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
