// src/poly/warp_xor.cuh - the xor exchange of a wave32 lane pair, for the butterfly reductions of the decode kernels.
//
// On a wave32 AMD card (gfx10 and newer) __shfl_xor goes through ds_bpermute_b32, the LDS crossbar. The DPP row_xmask
// control (xor 1..8) and v_permlanex16 (xor 16) read the partner lane as a modifier of the register move, with no LDS
// round trip.  The lane that is read is the same, so a butterfly that adds in the same order gives the same bits.
// Only gfx1010 (Navi 10), the card this was measured on, takes the DPP form.  Every other target (CUDA, gfx906's wave64, the other
// RDNA cards) keeps __shfl_xor_sync, so those builds are unchanged.
#pragma once

#include <cstdint>

// The caller includes the runtime first (<cuda_runtime.h>, which on HIP is the compat layer, or <hip/hip_runtime.h>): this header uses
// __shfl_xor_sync, __int_as_float and fmaxf from it.

#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1010__)
#define STRATA_WARP_XOR_DPP 1
#endif

namespace strata::poly {

/// The value of lane (lane ^ O) in a wave of 32; O is 1, 2, 4, 8 or 16.
template <int O>
__device__ __forceinline__ int warp_xor_i32(int v) {
    static_assert(O == 1 || O == 2 || O == 4 || O == 8 || O == 16, "a lane xor of a wave32");
#if defined(STRATA_WARP_XOR_DPP)
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(0, v, 0x160 + O, 0xf, 0xf, false);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}

template <int O>
__device__ __forceinline__ float warp_xor_f32(float v) {
#if defined(STRATA_WARP_XOR_DPP)
    return __int_as_float(warp_xor_i32<O>(__float_as_int(v)));
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}

// Measured on a gfx1010: the sums gain a lot from this (the move folds into the add: 2.4x faster than __shfl_xor on a dependent chain),
// but a max does not.  fmaxf has to quiet a NaN, so the compiler keeps the move and puts a canonicalising v_max after it (1.4x SLOWER).  A max
// therefore stays on __shfl_xor_sync (warp_max in qwen4.cu).  Handing the move its own value as the old operand, instead of 0, was 1.4x slower
// than __shfl_xor too: v_mov_b32_dpp into the register it reads.
/// The sum of a wave32's 32 values, in every lane: the butterfly 16, 8, 4, 2, 1 (the order of the loops it replaces).
__device__ __forceinline__ float warp_sum32(float v) {
    v += warp_xor_f32<16>(v);
    v += warp_xor_f32<8>(v);
    v += warp_xor_f32<4>(v);
    v += warp_xor_f32<2>(v);
    v += warp_xor_f32<1>(v);
    return v;
}

/// The q8_1 quantiser's butterfly: amax (max of the values' magnitudes, a shuffle: a DPP max is slower) and the sum, 16, 8, 4, 2, 1, each step the
/// max then the sum, the order of the loop it replaces.
__device__ __forceinline__ void warp_amax_sum32(float& amax, float& sum) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16)); sum += warp_xor_f32<16>(sum);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8)); sum += warp_xor_f32<8>(sum);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4)); sum += warp_xor_f32<4>(sum);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2)); sum += warp_xor_f32<2>(sum);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1)); sum += warp_xor_f32<1>(sum);
}

}  // namespace strata::poly
