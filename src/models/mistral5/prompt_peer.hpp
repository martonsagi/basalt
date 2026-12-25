// src/models/mistral5/prompt_peer.hpp - peer allocation and the return of routed prompt rows.
#pragma once

#include "basalt/core/cuda_cc.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::models::mistral5 {

// Split the choices once per layer. Both products scatter FP32 to the original (token, choice)
// positions. The ordinary latent_combine then sees the same rows in the same order on the main card.
struct PromptPath::PeerRead {
    static constexpr int kSlice = 4096;   // bound peer hidden planes independently of prompt length
    int main, peer;
    size_t main_bytes = 0;
    cudaStream_t stream;   // the peer's otherwise idle bounce stream
    cudaEvent_t done, ready = nullptr;
    std::vector<void*> local, remote;
    uint8_t* mask = nullptr;
    int32_t *mine = nullptr, *theirs = nullptr, *ids = nullptr;
    const unsigned long long *up = nullptr, *down = nullptr;
    void *input = nullptr, *latent = nullptr;
    float* results = nullptr;
    ExpertBufs scratch;

    PeerRead(int main, int peer, cudaStream_t stream, cudaEvent_t done)
        : main(main), peer(peer), stream(stream), done(done) {}

    ~PeerRead() {
        {
            core::OnDevice device(peer);
            cudaStreamSynchronize(stream);
            for (void* p : remote) cudaFree(p);
        }
        if (ready) cudaEventDestroy(ready);
        for (void* p : local) cudaFree(p);
    }

    bool open(const Geometry& g, int rows) {
        const int pairs = rows * g.n_used;
        const size_t count = (size_t) g.n_moe * g.n_expert;
        const size_t planes = prefill::mxfp8::act_bytes(rows, g.n_latent);
        bool ok = cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) == cudaSuccess;
        const auto take = [&](size_t n) {
            main_bytes += n;
            return core::device_take(local, n, ok);
        };
        mask = (uint8_t*) take(count);
        mine = (int32_t*) take(pairs * sizeof(int32_t));
        theirs = (int32_t*) take(pairs * sizeof(int32_t));
        // The tier loan can be mapped on the main card only. Keep both link endpoints outside it.
        input = take(planes);
        results = (float*) take((size_t) pairs * g.n_latent * sizeof(float));
        if (!ok) return false;

        core::OnDevice device(peer);
        if (device.previous != main) return false;
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, peer) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, peer) != cudaSuccess ||
            !core::cuda_cc_is_ours(major, minor)) return false;
        const auto alloc = [&](size_t n) { return core::device_take(remote, n, ok); };
        up = (const unsigned long long*) alloc(count * sizeof(void*));
        down = (const unsigned long long*) alloc(count * sizeof(void*));
        const int slice = std::min(rows, kSlice), capacity = slice * g.n_used;
        latent = alloc(prefill::mxfp8::act_bytes(slice, g.n_latent));
        ids = (int32_t*) alloc(capacity * sizeof(int32_t));
        scratch.sort_scr = alloc(kernels::moe_sort_scratch(capacity, g.n_expert));
        scratch.bounds = (int32_t*) alloc((g.n_expert + 1) * sizeof(int32_t));
        scratch.blk = (int32_t*) alloc((g.n_expert + 1) * sizeof(int32_t));
        scratch.tok = (int32_t*) alloc(capacity * sizeof(int32_t));
        scratch.dst = (int32_t*) alloc(capacity * sizeof(int32_t));
        scratch.xq_h = alloc(prefill::mxfp8::act_bytes(capacity, g.n_ff_exp));
        size_t free = 0, total = 0;
        if (!ok || cudaMemGetInfo(&free, &total) != cudaSuccess || free < kPeerReadFloor) return false;
        const size_t bytes = (size_t) capacity * g.n_latent * sizeof(float);
        if (peer_output_fits(free, bytes)) {
            // A concurrent allocation can take the space after the probe. Direct writes still work.
            bool available = true;
            scratch.packed = (float*) core::device_take(remote, bytes, available);
            if (!available) return cudaGetLastError() == cudaErrorMemoryAllocation;
            if (cudaMemGetInfo(&free, &total) != cudaSuccess) return false;
            if (free < kPeerReadFloor) {
                if (cudaFree(scratch.packed) != cudaSuccess) return false;
                remote.pop_back();
                scratch.packed = nullptr;
            }
        }
        return true;
    }

    bool tables(const std::vector<const void*>& peer_up, const std::vector<const void*>& peer_dn, cudaStream_t st) {
        std::vector<uint8_t> owner(peer_up.size());
        for (size_t i = 0; i < owner.size(); ++i) owner[i] = peer_up[i] != nullptr;
        if (cudaMemcpyAsync(mask, owner.data(), owner.size(), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) return false;
        core::OnDevice device(peer);
        const size_t bytes = owner.size() * sizeof(void*);
        return device.previous == main &&
               cudaMemcpyAsync((void*) up, peer_up.data(), bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
               cudaMemcpyAsync((void*) down, peer_dn.data(), bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
               cudaStreamSynchronize(stream) == cudaSuccess;
    }

    void launch(const Geometry& g, int layer, const int32_t* choices, int rows, bool colmajor, bool sectors, cudaStream_t st) {
        const int pairs = rows * g.n_used;
        const size_t offset = (size_t) layer * g.n_expert;
        split_peer_ids(choices, mask + offset, mine, theirs, pairs, st);
        if (cudaEventRecord(ready, st) != cudaSuccess) throw std::runtime_error("cannot record peer prompt inputs");
        core::OnDevice device(peer);
        if (device.previous != main || cudaStreamWaitEvent(stream, ready, 0) != cudaSuccess)
            throw std::runtime_error("cannot wait for peer prompt inputs");
        // The aligned latent width keeps the scale plane immediately after the code bytes.
        const size_t width = g.n_latent;
        const auto* codes = static_cast<const uint8_t*>(input);
        const auto* scales = codes + rows * width;
        for (int first = 0; first < rows; first += kSlice) {
            const int n = std::min(rows - first, kSlice), count = n * g.n_used;
            const size_t start = (size_t) first * g.n_used;
            auto* dst_scales = static_cast<uint8_t*>(latent) + n * width;
            if (cudaMemcpyPeerAsync(latent, peer, codes + first * width, main, n * width, stream) != cudaSuccess ||
                cudaMemcpyPeerAsync(dst_scales, peer, scales + first * width / 32, main, n * width / 32, stream) != cudaSuccess ||
                cudaMemcpyPeerAsync(ids, peer, theirs + start, main, count * sizeof(int32_t), stream) != cudaSuccess)
                throw std::runtime_error("cannot send peer prompt inputs");
            expert_products(g, scratch, up + offset, down + offset, latent, n, ids, n, count, results + start * width,
                            stream, colmajor, sectors);
        }
        if (cudaEventRecord(done, stream) != cudaSuccess) throw std::runtime_error("cannot record peer prompt products");
    }
};

}  // namespace basalt::models::mistral5
