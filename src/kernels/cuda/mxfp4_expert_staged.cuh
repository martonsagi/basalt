// src/kernels/cuda/mxfp4_expert_staged.cuh - the MXFP4 expert kernels of the latent 768, n_ff 4096 shape
// that stage their weight rows and the block's activations in shared memory by cp.async.
//
// The arithmetic is mxfp4_gu_pair24's and row_dot_multi's, in the same order, so the bits are those of the kernels they
// replace; only where the operands come from changes: weight rows and q8_1 activations stream into shared memory via
// cp.async.ca so activations are read from global memory once per block and decoded from shared memory without spills.
#pragma once

#include "mxfp4_cpasync.cuh"
#include "iq_kernels_quant.cuh"

namespace basalt::kernels {
namespace {

constexpr int kStNff = 4096;                    // the down row's inputs
constexpr int kStDnBytes = (kStNff / 32) * 17;  // a down row: 128 blocks of 17 bytes

// mxfp4_gu_pair24 with the activation blocks in shared memory (plain loads: __ldg is for global memory).
__device__ __forceinline__ Mxfp4Q8Half st_load_q8_half(const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(bq8_1->qs) + iqs;
    Mxfp4Q8Half r;
    r.q0 = q8[0];
    r.q1 = q8[1];
    r.q4 = q8[4];
    r.q5 = q8[5];
    r.d = __low2float(bq8_1->ds);
    return r;
}

// Branchless MXFP4 half-block decode from a 4-byte-aligned shared-memory row slice (multiple of 4 blocks).
// Aligning on the byte before the half's 8 payload bytes keeps all 3 word loads in-bounds with zero padding
// and avoids uintptr_t casts so nvcc emits 32-bit LDS instructions instead of generic LD.E.
__device__ __forceinline__ Split<39>::W mxfp4_load_smem_rc(const uint8_t* __restrict__ s_base, int kbx_local,
                                                           int iqs) {
    const int blk_off = kbx_local * 17;
    const int off = blk_off + 4 * iqs;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(s_base + (off & ~3));
    const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
    const uint8_t e = s_base[blk_off];
    const unsigned sh = 8u * (1u + static_cast<unsigned>(off & 3));
    const int q0 = static_cast<int>(__funnelshift_rc(w0, w1, sh));
    const int q1 = static_cast<int>(__funnelshift_rc(w1, w2, sh));
    Split<39>::W r;
    r.v[0] = get_int_from_table_16(q0, kvalues_mxfp4);
    r.v[1] = get_int_from_table_16(q1, kvalues_mxfp4);
    r.dw = mxfp4_scale(e);
    return r;
}

template<int NC, bool EXACT_N>
__device__ __forceinline__ void st_gu_pair24(const uint8_t* __restrict__ sw, const block_q8_1* __restrict__ xs, int n,
                                             int lane, float* __restrict__ dst, int stride, int row) {
    const int kbx_l = lane >> 1, iqs = (lane & 1) << 1;
    float s0[NC], s1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s0[c] = s1[c] = 0.0f;
    {
        const Split<39>::W w0 = mxfp4_load_smem_rc(sw, kbx_l, iqs);
        const Split<39>::W w1 = mxfp4_load_smem_rc(sw + 408, kbx_l, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                const Mxfp4Q8Half xh = st_load_q8_half(xs + c * 24 + kbx_l, iqs);
                s0[c] += mxfp4_apply_q8_half(w0, xh);
                s1[c] += mxfp4_apply_q8_half(w1, xh);
            }
        }
    }
    if (kbx_l < 8) {
        const int kbx = 16 + kbx_l;
        const Split<39>::W w0 = mxfp4_load_smem_rc(sw, kbx, iqs);
        const Split<39>::W w1 = mxfp4_load_smem_rc(sw + 408, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                const Mxfp4Q8Half xh = st_load_q8_half(xs + c * 24 + kbx, iqs);
                s0[c] += mxfp4_apply_q8_half(w0, xh);
                s1[c] += mxfp4_apply_q8_half(w1, xh);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            const float v0 = warp_sum(s0[c]);
            const float v1 = warp_sum(s1[c]);
            if (lane == 0) dst[(size_t) c * stride + row + 0] = v0;
            if (lane == 1) dst[(size_t) c * stride + row + 1] = v1;
        }
    }
}

__device__ __forceinline__ void st_gu_copy_pair(uint8_t* dst, const uint8_t* src, int lane) {
    // 2 rows * 408 B = 816 B = 51 x 16 B
    mxfp4_cp_async_ca_16(dst + lane * 16, src + lane * 16);
    if (lane < 19) mxfp4_cp_async_ca_16(dst + (32 + lane) * 16, src + (32 + lane) * 16);
}

// The up rows alone as native_gu_mxfp4_pair24_kernel (Lg: a gateless expert's two halves), a warp four rows (two pairs,
// pipelined so pair 0 computes while pair 1 streams via cp.async) and the block's entries' activations staged in SMEM.
__global__ void __launch_bounds__(256) native_gu_staged_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,
    NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    constexpr int entries = 4;
    __shared__ alignas(16) uint8_t sw[8 * 1632];
    __shared__ alignas(16) uint8_t sx[entries * 24 * 36];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    pdl_wait();
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    const int R0 = 32 * (int) blockIdx.x + 4 * warp;   // the warp's first row of the 2 * n_ff
    const bool is_up = R0 >= L.n_ff;
    const int r0 = is_up ? R0 - (int) L.n_ff : R0;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r0 * L.gu_row;
    float* dst = is_up ? up : gate;
    uint8_t* sw_w = sw + warp * 1632;
    const int x_slot = static_cast<int>(threadIdx.x >> 6);
    const int x_u = static_cast<int>(threadIdx.x & 63);
    bool ran = false;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        if (ran) __syncthreads();
        ran = true;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off;
        for (int e = e0; e < e1; e += entries) {
            const int n = min(entries, e1 - e);
            const bool first_e = (e == e0);
            if (!first_e) __syncthreads();
            if (x_u < 54 && x_slot < n) {
                const uint8_t* xp = reinterpret_cast<const uint8_t*>(xq + (size_t) ent_tok[e + x_slot] * 24);
                mxfp4_cp_async_ca_16(sx + x_slot * 864 + x_u * 16, xp + x_u * 16);
            }
            if (first_e) st_gu_copy_pair(sw_w, src, lane);
            mxfp4_cp_async_commit();
            if (first_e) {
                st_gu_copy_pair(sw_w + 816, src + 816, lane);
                mxfp4_cp_async_commit();
                mxfp4_cp_async_wait<1>();
            } else {
                mxfp4_cp_async_wait<0>();
            }
            __syncthreads();
            const block_q8_1* xs = reinterpret_cast<const block_q8_1*>(sx);
            float* d = dst + (size_t) e * L.n_ff + r0;
            if (n == 1) {
                st_gu_pair24<1, true>(sw_w, xs, 1, lane, d, (int) L.n_ff, 0);
                if (first_e) { mxfp4_cp_async_wait<0>(); __syncwarp(); }
                st_gu_pair24<1, true>(sw_w + 816, xs, 1, lane, d, (int) L.n_ff, 2);
            } else if (n == 2) {
                st_gu_pair24<2, true>(sw_w, xs, 2, lane, d, (int) L.n_ff, 0);
                if (first_e) { mxfp4_cp_async_wait<0>(); __syncwarp(); }
                st_gu_pair24<2, true>(sw_w + 816, xs, 2, lane, d, (int) L.n_ff, 2);
            } else {
                st_gu_pair24<entries, false>(sw_w, xs, n, lane, d, (int) L.n_ff, 0);
                if (first_e) { mxfp4_cp_async_wait<0>(); __syncwarp(); }
                st_gu_pair24<entries, false>(sw_w + 816, xs, n, lane, d, (int) L.n_ff, 2);
            }
        }
    }
}

__device__ __forceinline__ void st_down2r_copy_w(uint8_t* wbuf, const uint8_t* src0, const uint8_t* src1, int lane) {
    constexpr int kQRowB = 32 * 17;  // 544 B = 34 x 16 B
    mxfp4_cp_async_ca_16(wbuf + lane * 16, src0 + lane * 16);
    mxfp4_cp_async_ca_16(wbuf + kQRowB + lane * 16, src1 + lane * 16);
    if (lane < 4) {
        const int u = 32 + (lane & 1);
        const uint8_t* sp = (lane < 2) ? (src0 + u * 16) : (src1 + u * 16);
        uint8_t* dp = (lane < 2) ? (wbuf + u * 16) : (wbuf + kQRowB + u * 16);
        mxfp4_cp_async_ca_16(dp, sp);
    }
}

__device__ __forceinline__ void st_down2r_copy_x(uint8_t* shq_slot, const block_q8_1* hq_e, int q, int n, int x_slot,
                                                 int x_u) {
    if (x_slot < n) {
        const uint8_t* xp = reinterpret_cast<const uint8_t*>(hq_e + (size_t) x_slot * 128 + q * 32);
        uint8_t* dp = shq_slot + x_slot * (32 * 36);
        mxfp4_cp_async_ca_16(dp + x_u * 16, xp + x_u * 16);
        if (x_u < 8) mxfp4_cp_async_ca_16(dp + (64 + x_u) * 16, xp + (64 + x_u) * 16);
    }
}

template<int NC, bool EXACT_N>
__device__ __forceinline__ void st_down2r_run4q(uint8_t* sw_w, const uint8_t* src0, const uint8_t* src1,
                                                uint8_t* shq_base, const block_q8_1* hq_e, int n, int lane, int x_slot,
                                                int x_u, bool pre_w, const uint8_t* next0, const uint8_t* next1,
                                                float (&s0)[NC], float (&s1)[NC]) {
    constexpr int kQRowB = 32 * 17;
    constexpr int kWSlot = 2 * kQRowB;         // 1,088 B per warp quarter (2 rows)
    constexpr int kXSlot = 4 * 32 * 36;        // 4,608 B per activation quarter (4 entries)
    const int kbx_l = lane >> 1, iqs = (lane & 1) << 1;
#pragma unroll
    for (int c = 0; c < NC; ++c) s0[c] = s1[c] = 0.0f;
    if (!pre_w) st_down2r_copy_w(sw_w, src0, src1, lane);
    st_down2r_copy_x(shq_base, hq_e, 0, n, x_slot, x_u);
    mxfp4_cp_async_commit();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int cur_w = q & 1;
        const int nxt_w = cur_w ^ 1;
        if (q + 1 < 4) {
            const int nxt_x = (q + 1) % 3;
            st_down2r_copy_w(sw_w + nxt_w * kWSlot, src0 + (q + 1) * kQRowB, src1 + (q + 1) * kQRowB, lane);
            st_down2r_copy_x(shq_base + nxt_x * kXSlot, hq_e, q + 1, n, x_slot, x_u);
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<1>();
        } else if (next0 != nullptr) {
            st_down2r_copy_w(sw_w, next0, next1, lane);
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<1>();
        } else {
            mxfp4_cp_async_wait<0>();
        }
        __syncthreads();
        const uint8_t* wq = sw_w + cur_w * kWSlot;
        const block_q8_1* xs_q = reinterpret_cast<const block_q8_1*>(shq_base + (q % 3) * kXSlot);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kbx = sub * 16 + kbx_l;
            const Split<39>::W w0 = mxfp4_load_smem_rc(wq, kbx, iqs);
            const Split<39>::W w1 = mxfp4_load_smem_rc(wq + kQRowB, kbx, iqs);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (EXACT_N || c < n) {
                    const Mxfp4Q8Half xh = st_load_q8_half(xs_q + c * 32 + kbx, iqs);
                    s0[c] += mxfp4_apply_q8_half(w0, xh);
                    s1[c] += mxfp4_apply_q8_half(w1, xh);
                }
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s0[c] = warp_sum(s0[c]);
            s1[c] = warp_sum(s1[c]);
        }
    }
}

// Two-rows-per-warp (16 rows/block) pipelined down kernel: double-buffers 32-block weight slices per warp (17,408 B)
// and streams 4-entry activation quarters through a 3-slot shared-memory ring (13,824 B, total 31,232 B), preloading
// the first group's opening weight slice ahead of pdl_wait and overlapping the next strided group during quarter 3.
template<bool DEP>
__global__ void __launch_bounds__(256) native_down_staged_kernel(const unsigned long long* grp_ptr,
                                                                 const int32_t* grp_start,
                                                                 const int32_t* n_groups,
                                                                 const int32_t* ent_dst,
                                                                 const block_q8_1* __restrict__ hq,
                                                                 NativeExpertLayout L, float* __restrict__ out) {
    constexpr int entries = 4;
    constexpr int kWSlot = 2 * 32 * 17;
    constexpr int kXSlot = entries * 32 * 36;
    __shared__ alignas(16) uint8_t sw[8 * 2 * kWSlot];
    __shared__ alignas(16) uint8_t shq[3 * kXSlot];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = 2 * ((int) blockIdx.x * 8 + warp);
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng || r0 >= L.n_embd) return;
    uint8_t* sw_w = sw + warp * (2 * kWSlot);
    const size_t w_off0 = L.down_off + (size_t) r0 * L.d_row;
    bool pre_w = false;
    if constexpr (DEP) {
        if (grp_start[blockIdx.y] < grp_start[blockIdx.y + 1]) {
            const uint8_t* p0 = reinterpret_cast<const uint8_t*>(grp_ptr[blockIdx.y]) + w_off0;
            st_down2r_copy_w(sw_w, p0, p0 + L.d_row, lane);
            mxfp4_cp_async_commit();
            pre_w = true;
        }
        pdl_wait();
        pdl_launch_dependents();
    }
    const int x_slot = static_cast<int>(threadIdx.x >> 6);
    const int x_u = static_cast<int>(threadIdx.x & 63);
    bool ran = false;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* src0 = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off0;
        const uint8_t* src1 = src0 + L.d_row;
        const int gn = g + (int) gridDim.y;
        const bool has_next = (gn < ng && grp_start[gn] < grp_start[gn + 1]);
        const uint8_t* n0 = has_next ? (reinterpret_cast<const uint8_t*>(grp_ptr[gn]) + w_off0) : nullptr;
        const uint8_t* n1 = has_next ? (n0 + L.d_row) : nullptr;
        for (int e = e0; e < e1; e += entries) {
            const int n = min(entries, e1 - e);
            const bool last_e = (e + entries >= e1);
            const uint8_t* nx0 = last_e ? n0 : src0;
            const uint8_t* nx1 = last_e ? n1 : src1;
            if (ran) __syncthreads();
            ran = true;
            const block_q8_1* hq_e = hq + (size_t) e * 128;
            if (n == 1) {
                float s0[1], s1[1];
                st_down2r_run4q<1, true>(sw_w, src0, src1, shq, hq_e, 1, lane, x_slot, x_u, pre_w, nx0, nx1, s0, s1);
                if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r0 + 0] = s0[0];
                if (lane == 1) out[(size_t) ent_dst[e] * L.n_embd + r0 + 1] = s1[0];
            } else if (n == 2) {
                float s0[2], s1[2];
                st_down2r_run4q<2, true>(sw_w, src0, src1, shq, hq_e, 2, lane, x_slot, x_u, pre_w, nx0, nx1, s0, s1);
                if (lane == 0) out[(size_t) ent_dst[e + 0] * L.n_embd + r0 + 0] = s0[0];
                if (lane == 1) out[(size_t) ent_dst[e + 0] * L.n_embd + r0 + 1] = s1[0];
                if (lane == 2) out[(size_t) ent_dst[e + 1] * L.n_embd + r0 + 0] = s0[1];
                if (lane == 3) out[(size_t) ent_dst[e + 1] * L.n_embd + r0 + 1] = s1[1];
            } else {
                float s0[entries], s1[entries];
                st_down2r_run4q<entries, false>(sw_w, src0, src1, shq, hq_e, n, lane, x_slot, x_u, pre_w, nx0, nx1, s0, s1);
#pragma unroll
                for (int c = 0; c < entries; ++c) {
                    if (c < n) {
                        if (lane == 2 * c) out[(size_t) ent_dst[e + c] * L.n_embd + r0 + 0] = s0[c];
                        if (lane == 2 * c + 1) out[(size_t) ent_dst[e + c] * L.n_embd + r0 + 1] = s1[c];
                    }
                }
            }
            pre_w = (nx0 != nullptr);
        }
    }
}

inline bool mxfp4_gu_staged_usable(const NativeExpertLayout& L) {
    return mxfp4_gu_pair24_usable(L) && L.n_ff % 16 == 0;
}

inline bool mxfp4_down_staged_usable(const NativeExpertLayout& L) {
    return L.d_type == 39 && L.n_ff == kStNff && L.d_row == kStDnBytes && L.n_embd % 16 == 0 && L.down_off % 16 == 0 &&
           L.bytes % 16 == 0;
}

}  // namespace
}  // namespace basalt::kernels
