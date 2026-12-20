// src/models/mistral5/kernels/peer_ops.cu - CUDA kernels for peer-side routed-expert MoE prefill:
// splits routing ids into local vs peer masks, reduces peer expert outputs per token on the peer GPU,
// and combines the peer partial sum with local experts + RMSNorm on the main GPU.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;

namespace {

constexpr int kThreads = 256;
constexpr int kMaxSlots = 16;

static_assert(sizeof(__nv_bfloat16) == sizeof(uint16_t), "bf16 storage size");

__device__ __forceinline__ void store_partial(float* o, int i, float v) { o[i] = v; }
__device__ __forceinline__ void store_partial(uint16_t* o, int i, float v) {
    reinterpret_cast<__nv_bfloat16*>(o)[i] = __float2bfloat16_rn(v);
}

__device__ __forceinline__ float load_partial(const float* p, int i) { return p[i]; }
__device__ __forceinline__ float load_partial(const uint16_t* p, int i) {
    return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[i]);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ float block_sum(float v) {
    __shared__ float ws[kThreads / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
    if (lane == 0) ws[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < (kThreads / 32) ? ws[lane] : 0.f;
        for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
        if (lane == 0) ws[0] = v;
    }
    __syncthreads();
    return ws[0];
}

__global__ void split_expert_ids_kernel(const int32_t* __restrict__ ids, const uint8_t* __restrict__ is_peer, int n,
                                        int32_t* __restrict__ ids_local, int32_t* __restrict__ ids_peer) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int32_t id = ids[i];
    const bool p = id >= 0 && is_peer[id] != 0;
    ids_local[i] = p ? -1 : id;
    ids_peer[i] = p ? id : -1;
}

template <typename OutT, bool Full>
__global__ void __launch_bounds__(kThreads) latent_partial_sum_kernel(const float* __restrict__ e,
                                                                      const int32_t* __restrict__ ids,
                                                                      const float* __restrict__ w, int k, int width,
                                                                      OutT* __restrict__ partial) {
    constexpr int K = Full ? 10 : kMaxSlots;
    if constexpr (Full) k = 10, width = 3 * kThreads;
    const int count = Full ? 3 : (width + kThreads - 1 - (int) threadIdx.x) / kThreads;
    const int r = blockIdx.x;
    OutT* o = partial + (size_t) r * width;
    float wj[K];
    bool active[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        const bool ok = (Full || j < k) && ids[(size_t) r * k + j] >= 0;
        active[j] = ok;
        wj[j] = ok ? w[(size_t) r * k + j] : 0.f;
    }
    for (int c = 0; c < count; ++c) {
        const int i = threadIdx.x + c * kThreads;
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < K; ++j)
            if (active[j]) v += wj[j] * e[((size_t) r * k + j) * width + i];
        store_partial(o, i, v);
    }
}

template <typename PartT, bool Full>
__global__ void __launch_bounds__(kThreads) latent_combine_add_kernel(const float* __restrict__ e,
                                                                      const int32_t* __restrict__ ids_local,
                                                                      const float* __restrict__ w,
                                                                      const PartT* __restrict__ partial, int k, int width,
                                                                      const float* __restrict__ norm, float eps,
                                                                      float* __restrict__ out) {
    bk::pdl_wait();
    constexpr int K = Full ? 10 : kMaxSlots;
    if constexpr (Full) k = 10, width = 3 * kThreads;
    const int count = Full ? 3 : (width + kThreads - 1 - (int) threadIdx.x) / kThreads;
    float saved[3];
    const int r = blockIdx.x;
    float* o = out + (size_t) r * width;
    const PartT* p = partial + (size_t) r * width;
    float wj[K];
    bool active[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        const bool ok = (Full || j < k) && ids_local[(size_t) r * k + j] >= 0;
        active[j] = ok;
        wj[j] = ok ? w[(size_t) r * k + j] : 0.f;
    }
    float ss = 0.f;
    for (int c = 0; c < count; ++c) {
        const int i = threadIdx.x + c * kThreads;
        float v = load_partial(p, i);
#pragma unroll
        for (int j = 0; j < K; ++j)
            if (active[j]) v += wj[j] * e[((size_t) r * k + j) * width + i];
        if constexpr (Full) saved[c] = v;
        else o[i] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int c = 0; c < count; ++c) {
        const int i = threadIdx.x + c * kThreads;
        o[i] = (Full ? saved[c] : o[i]) * inv * norm[i];
    }
}

template <typename PartT, bool Full>
__global__ void __launch_bounds__(kThreads) latent_add_norm_kernel(const float* __restrict__ local,
                                                                   const PartT* __restrict__ peer, int width,
                                                                   const float* __restrict__ norm, float eps,
                                                                   float* __restrict__ out) {
    bk::pdl_wait();
    if constexpr (Full) width = 3 * kThreads;
    const int count = Full ? 3 : (width + kThreads - 1 - (int) threadIdx.x) / kThreads;
    float saved[3];
    const int r = blockIdx.x;
    const float* l = local + (size_t) r * width;
    const PartT* p = peer + (size_t) r * width;
    float* o = out + (size_t) r * width;
    float ss = 0.f;
    for (int c = 0; c < count; ++c) {
        const int i = threadIdx.x + c * kThreads;
        const float v = l[i] + load_partial(p, i);
        if constexpr (Full) saved[c] = v;
        else o[i] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int c = 0; c < count; ++c) {
        const int i = threadIdx.x + c * kThreads;
        o[i] = (Full ? saved[c] : o[i]) * inv * norm[i];
    }
}

template <bool Full>
__global__ void __launch_bounds__(kThreads) latent_combine_peer_kernel(const float* __restrict__ e,
                                                                       const int32_t* __restrict__ ids,
                                                                       const uint8_t* __restrict__ peer_has,
                                                                       const float* __restrict__ w,
                                                                       const float* __restrict__ partial, int k, int width,
                                                                       const float* __restrict__ norm, float eps,
                                                                       float* __restrict__ out) {
    bk::pdl_wait();
    constexpr int K = Full ? 10 : kMaxSlots;
    if constexpr (Full) k = 10, width = 3 * kThreads;
    const int count = Full ? 3 : (width + kThreads - 1 - (int) threadIdx.x) / kThreads;
    float saved[3];
    const int r = blockIdx.x;
    float* o = out + (size_t) r * width;
    const float* p = partial + (size_t) r * width;
    float wj[K];
    bool active[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        const int32_t id = (Full || j < k) ? ids[(size_t) r * k + j] : -1;
        const bool ok = (Full || j < k) && !(id >= 0 && peer_has[id] != 0);
        active[j] = ok;
        wj[j] = ok ? w[(size_t) r * k + j] : 0.f;
    }
    float ss = 0.f;
    for (int c = 0; c < count; ++c) {
        const int i = threadIdx.x + c * kThreads;
        float v = __ldcv(p + i);
#pragma unroll
        for (int j = 0; j < K; ++j)
            if (active[j]) v += wj[j] * e[((size_t) r * k + j) * width + i];
        if constexpr (Full) saved[c] = v;
        else o[i] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int c = 0; c < count; ++c) {
        const int i = threadIdx.x + c * kThreads;
        o[i] = (Full ? saved[c] : o[i]) * inv * norm[i];
    }
}

}  // namespace

void split_expert_ids(const int32_t* ids, const uint8_t* is_peer, int n_pairs, int32_t* ids_local, int32_t* ids_peer,
                      void* stream) {
    if (n_pairs <= 0) return;
    split_expert_ids_kernel<<<(unsigned) ((n_pairs + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        ids, is_peer, n_pairs, ids_local, ids_peer);
    check("split_expert_ids");
}

void latent_partial_sum(const float* e, const int32_t* ids, const float* w, int rows, int k, int width, float* partial,
                        void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_partial_sum: more than 16 slots a row");
    if (k == 10 && width == 3 * kThreads)
        latent_partial_sum_kernel<float, true><<<dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream>>>(
            e, ids, w, k, width, partial);
    else
        latent_partial_sum_kernel<float, false><<<dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream>>>(
            e, ids, w, k, width, partial);
    check("latent_partial_sum");
}

void latent_partial_sum_bf16(const float* e, const int32_t* ids, const float* w, int rows, int k, int width,
                             uint16_t* partial, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_partial_sum_bf16: more than 16 slots a row");
    if (k == 10 && width == 3 * kThreads)
        latent_partial_sum_kernel<uint16_t, true><<<dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream>>>(
            e, ids, w, k, width, partial);
    else
        latent_partial_sum_kernel<uint16_t, false><<<dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream>>>(
            e, ids, w, k, width, partial);
    check("latent_partial_sum_bf16");
}

void latent_combine_add(const float* e, const int32_t* ids_local, const float* w, const float* partial, int rows, int k,
                        int width, const float* norm, float eps, float* out, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_combine_add: more than 16 slots a row");
    if (k == 10 && width == 3 * kThreads)
        bk::launch_pdl(latent_combine_add_kernel<float, true>, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, ids_local,
            w, partial, k, width, norm, eps, out);
    else
        bk::launch_pdl(latent_combine_add_kernel<float, false>, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, ids_local,
            w, partial, k, width, norm, eps, out);
    check("latent_combine_add");
}

void latent_combine_add_bf16(const float* e, const int32_t* ids_local, const float* w, const uint16_t* partial,
                             int rows, int k, int width, const float* norm, float eps, float* out, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_combine_add_bf16: more than 16 slots a row");
    if (k == 10 && width == 3 * kThreads)
        bk::launch_pdl(latent_combine_add_kernel<uint16_t, true>, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e,
            ids_local, w, partial, k, width, norm, eps, out);
    else
        bk::launch_pdl(latent_combine_add_kernel<uint16_t, false>, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e,
            ids_local, w, partial, k, width, norm, eps, out);
    check("latent_combine_add_bf16");
}

void latent_add_norm(const float* local, const float* peer, int rows, int width, const float* norm, float eps, float* out,
                     void* stream) {
    if (rows <= 0) return;
    if (width == 3 * kThreads)
        bk::launch_pdl(latent_add_norm_kernel<float, true>, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, local,
                       peer, width, norm, eps, out);
    else
        bk::launch_pdl(latent_add_norm_kernel<float, false>, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, local,
                       peer, width, norm, eps, out);
    check("latent_add_norm");
}

void latent_add_norm_bf16(const float* local, const uint16_t* peer, int rows, int width, const float* norm, float eps,
                          float* out, void* stream) {
    if (rows <= 0) return;
    if (width == 3 * kThreads)
        bk::launch_pdl(latent_add_norm_kernel<uint16_t, true>, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream,
                       local, peer, width, norm, eps, out);
    else
        bk::launch_pdl(latent_add_norm_kernel<uint16_t, false>, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream,
                       local, peer, width, norm, eps, out);
    check("latent_add_norm_bf16");
}

void latent_combine_peer(const float* e, const int32_t* ids, const uint8_t* peer_has, const float* w,
                         const float* partial, int rows, int k, int width, const float* norm, float eps, float* out,
                         void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_combine_peer: more than 16 slots a row");
    if (k == 10 && width == 3 * kThreads)
        bk::launch_pdl(latent_combine_peer_kernel<true>, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, ids,
                       peer_has, w, partial, k, width, norm, eps, out);
    else
        bk::launch_pdl(latent_combine_peer_kernel<false>, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, ids,
                       peer_has, w, partial, k, width, norm, eps, out);
    check("latent_combine_peer");
}

}  // namespace basalt::models::mistral5
