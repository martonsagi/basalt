// src/models/museglimmer/session_state.cpp - a Muse Glimmer session's state out of the forward: the rings' checkpoints, the
// global layers' cells, the KV pool's growth and trim.
#include "models/museglimmer/session_internal.hpp"

#include <optional>
#include <type_traits>

namespace basalt::models::museglimmer {

CellStaging::~CellStaging() { release(); }

bool CellStaging::drain() const {
    bool ok = true;
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice on(device[r]);
        if (stream[r] && cudaStreamSynchronize(stream[r]) != cudaSuccess) ok = false;
    }
    return ok;
}

void CellStaging::release() {
    if (!slab) return;
    drain();
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice on(device[r]);
        for (auto& ev : ready[r]) {
            if (ev) cudaEventDestroy(ev);
            ev = nullptr;
        }
        if (stream[r]) cudaStreamDestroy(stream[r]);
        stream[r] = nullptr;
    }
    cudaFreeHost(slab);
    slab = nullptr;
}

bool CellStaging::init(const int* devices) {
    if (slab) return true;
    std::copy_n(devices, 2, device);
    if (cudaHostAlloc(reinterpret_cast<void**>(&slab), 4 * kBytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice on(device[r]);
        if (cudaStreamCreateWithFlags(&stream[r], cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ready[r][0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ready[r][1], cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            release();
            return false;
        }
    }
    return true;
}

namespace {

// A cell holds every head's codes, then every head's scales; a card's half cell holds only its own heads'.
struct CellParts {
    size_t code = 0;
    size_t scale = 0;
};

CellParts cell_parts(KvType t, int hd) {
    return {t == KvType::N4 ? (size_t) hd / 2 : (size_t) hd * (size_t) kv_elem_bytes(t),
            t == KvType::I8 ? (size_t) (hd / kKvGroup) * 2 : t == KvType::N4 ? (size_t) hd / kKvGroup4 : 0};
}

void pack_cell(uint8_t* full, size_t row, const uint8_t* h0, const uint8_t* h1, int n_kv, const CellParts& part) {
    const int nh = n_kv / 2;
    const size_t codes = (size_t) n_kv * part.code;
    for (int h = 0; h < n_kv; ++h) {
        const bool second = h >= nh;
        const uint8_t* src = (second ? h1 : h0) + (size_t) (second ? h - nh : h) * part.code;
        std::memcpy(full + (size_t) h * part.code, src, part.code);
        if (part.scale != 0) {
            const uint8_t* sc = (second ? h1 : h0) + (size_t) nh * part.code + (size_t) (second ? h - nh : h) * part.scale;
            std::memcpy(full + codes + (size_t) h * part.scale, sc, part.scale);
        }
    }
    std::memset(full + codes + (size_t) n_kv * part.scale, 0, row - codes - (size_t) n_kv * part.scale);
}

void unpack_cell(uint8_t* h0, uint8_t* h1, const uint8_t* full, int n_kv, const CellParts& part) {
    const int nh = n_kv / 2;
    const size_t codes = (size_t) n_kv * part.code;
    for (int h = 0; h < n_kv; ++h) {
        const bool second = h >= nh;
        uint8_t* dst = (second ? h1 : h0) + (size_t) (second ? h - nh : h) * part.code;
        std::memcpy(dst, full + (size_t) h * part.code, part.code);
        if (part.scale != 0) {
            uint8_t* sc = (second ? h1 : h0) + (size_t) nh * part.code + (size_t) (second ? h - nh : h) * part.scale;
            std::memcpy(sc, full + codes + (size_t) h * part.scale, part.scale);
        }
    }
}

// Only the parked representation joins heads. Whole rows use the segment directly.
// A cell split across segments has a private temporary in the shard that owns it.
template <class Buffer>
bool convert_cells(Buffer& buf, size_t first, size_t rows, size_t row, uint8_t* a, uint8_t* b, size_t stride,
                   int heads, CellParts part) {
    constexpr bool save = !std::is_const_v<Buffer>;
    const bool n4 = heads == 2 && part.code == 64 && part.scale == 8 && row == 144;
    uint8_t scratch[kMaxHeads * kHeadDim * sizeof(uint16_t)];
    if (row > sizeof scratch) return false;
    return buf.visit(first * row, rows * row, [&](auto* p, size_t n, size_t at) {
        size_t in = at % row;
        size_t i = at / row - first;
        while (n) {
            uint8_t *h0 = a + i * stride, *h1 = b + i * stride;
            const size_t take = std::min(n, row - in);
            auto* full = take == row ? p : scratch;
            if constexpr (!save) {
                if (take != row) std::memcpy(scratch + in, p, take);
            }
            if (save ? in == 0 : in + take == row) {
                if (n4) {
                    if constexpr (save) {
                        std::memcpy(full, h0, 64);
                        std::memcpy(full + 64, h1, 64);
                        std::memcpy(full + 128, h0 + 64, 8);
                        std::memcpy(full + 136, h1 + 64, 8);
                    } else {
                        std::memcpy(h0, full, 64);
                        std::memcpy(h1, full + 64, 64);
                        std::memcpy(h0 + 64, full + 128, 8);
                        std::memcpy(h1 + 64, full + 136, 8);
                        std::memset(h0 + 72, 0, 8);
                        std::memset(h1 + 72, 0, 8);
                    }
                } else {
                    if constexpr (save) pack_cell(full, row, h0, h1, heads, part);
                    else unpack_cell(h0, h1, full, heads, part);
                }
            }
            if constexpr (save) {
                if (take != row) std::memcpy(p, scratch + in, take);
            }
            n -= take;
            p += take;
            in = 0;
            ++i;
        }
        return true;
    });
}

// Each tensor rank owns one contiguous range of global layers, with K then V at each position.
bool tensor_planes(const Geometry& g, const std::vector<SegKv>& main, const std::vector<SegKv>& peer,
                   size_t end, size_t stride, uint8_t* (&base)[2]) {
    constexpr size_t half = 80;
    if (g.n_kv != 2 || g.hd != kHeadDim || main.size() < (size_t) g.n_layers || peer.size() < (size_t) g.n_layers) return false;
    size_t off = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        if (g.swa[(size_t) l]) continue;
        for (int r = 0; r < 2; ++r) {
            const SegKv& c = (r ? peer : main)[(size_t) l];
            if (!off) base[r] = static_cast<uint8_t*>(c.k);
            if (!base[r] || c.cs != (int64_t) stride || c.vcs != c.cs || c.k != base[r] + off ||
                c.v != base[r] + off + half || c.cap < (int64_t) end) return false;
        }
        off += 2 * half;
    }
    return off && off == stride;
}

// The tensor pool lays all global K/V planes side by side for each position.
// Copy that run once per card. Transpose it on the host into the existing
// layer-major snapshot, overlapping conversion with the other slab's transfer.
// nullopt means the regular per-plane copy can run. Never retry a failed DMA.
template <class Image>
std::optional<bool> transfer_cells(TensorShared& t, const Geometry& g, const std::vector<SegKv>& main,
                                   const std::vector<SegKv>& peer, Image& image, size_t first, size_t end) {
    constexpr bool save = !std::is_const_v<Image>;
    constexpr size_t half = 80, row = 144;
    if (first == end) return true;
    if (g.n_kv != 2 || g.hd != kHeadDim || image.empty() || (first == 0 && end < 1024)) return {};
    const size_t stride = image.size() * 2 * half;
    const size_t batch = std::min<size_t>(kChunk, CellStaging::kBytes / stride);
    if (!batch) return {};
    uint8_t* base[2] = {};
    if (!tensor_planes(g, main, peer, end, stride, base)) return {};
    auto& stage = t.cell_staging;
    std::unique_lock lock(stage.mutex, std::try_to_lock);
    if (!lock || !stage.init(t.devs)) return {};

    const auto wait = [&](int lane) {
        for (int r = 0; r < 2; ++r)
            if (cudaEventSynchronize(stage.ready[r][lane]) != cudaSuccess) return false;
        return true;
    };
    const auto copy = [&](int lane, size_t at, size_t n) {
        for (int r = 0; r < 2; ++r) {
            const core::OnDevice on(t.devs[r]);
            auto* host = stage.ptr(r, lane);
            auto* dev = base[r] + at * stride;
            if (cudaMemcpyAsync(save ? host : dev, save ? dev : host, n * stride,
                                save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, stage.stream[r]) != cudaSuccess ||
                cudaEventRecord(stage.ready[r][lane], stage.stream[r]) != cudaSuccess) return false;
        }
        return true;
    };
    const auto convert = [&](int lane, size_t at, size_t n) {
        return t.cell_workers.run(n, [&](int id, int workers) {
            const size_t start = n * id / workers, count = n * (id + 1) / workers - start;
            size_t offset = start * stride;
            for (auto& layer : image) {
                for (auto* buf : {&layer.k, &layer.v}) {
                    if (!convert_cells(*buf, at + start, count, row, stage.ptr(0, lane) + offset,
                                       stage.ptr(1, lane) + offset, stride, 2, {64, 8})) return false;
                    offset += half;
                }
            }
            return true;
        });
    };
    // Always drain on failure. No caller may unmap cells while a transfer still uses them.
    const auto run = [&] {
        int lane = 0;
        for (size_t at = first; at < end; at += batch, lane ^= 1) {
            const size_t n = std::min(end - at, batch);
            if constexpr (save) {
                if (!copy(lane, at, n)) return false;
                if (at != first && (!wait(1 - lane) || !convert(1 - lane, at - batch, batch))) return false;
                if (at + n == end && (!wait(lane) || !convert(lane, at, n))) return false;
            } else {
                if (at - first >= 2 * batch && !wait(lane)) return false;
                if (!convert(lane, at, n) || !copy(lane, at, n)) return false;
            }
        }
        return true;
    };
    bool ok;
    try {
        ok = run();
    } catch (...) {
        stage.drain();
        throw;
    }
    return stage.drain() && ok;
}

}  // namespace

size_t Session::running_bytes() const {
    size_t n = 0;
    if (m_.tensor()) {
        for (int l = 0; l < g_.n_layers; ++l)
            if (g_.swa[(size_t) l]) {
                n += (size_t) g_.window * (size_t) caches_[(size_t) l].cs;
                n += (size_t) g_.window * (size_t) tensor_caches_[(size_t) l].cs;
                break;
            }
        return n;
    }
    for (int c = 0; c < m_.cut().cards(); ++c)   // a card's rings in one range
        for (int l = m_.cut().begin(c); l < m_.cut().end(c); ++l)
            if (g_.swa[(size_t) l]) {
                n += (size_t) g_.window * (size_t) caches_[(size_t) l].cs;
                break;
            }
    return n;
}

// A checkpoint is each card's rings as they lie, its layers side by side in a cell: over other cards the same number of bytes
// is another order. One card's is a cut nowhere: a file without words may be a split's from before there were any.
bool Session::disk_identity_extra(std::string& out) const {
    out = m_.tensor() ? "rings halves" : "rings cut";
    for (int c = 1; !m_.tensor() && c < m_.cut().cards(); ++c) out += " " + std::to_string(m_.cut().begin(c));
    return true;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (save && stale_) return stale();
    if (save && (int64_t) hist_.size() - pos > kChunk)
        return {model::Status::Error, "museglimmer: the rings have moved on more than " + std::to_string(kChunk) + " positions past the checkpoint"};
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "museglimmer: a checkpoint past the session's position"};
    st.peer_regions.clear();
    st.further.clear();
    for (int card = 0; card < m_.cards(); ++card) {
        // a later card's rings: the first one's in peer_regions, the rest's in further
        std::vector<core::DeviceRegion> regions;
        bool rings_done = false;
        const int l0 = m_.tensor() ? 0 : m_.cut().begin(card);
        const int l1 = m_.tensor() ? g_.n_layers : m_.cut().end(card);
        const std::vector<SegKv>& src = m_.tensor() && card == 1 ? tensor_caches_ : caches_;
        for (int l = l0; l < l1; ++l)
            if (g_.swa[(size_t) l]) {
                const SegKv& c = src[(size_t) l];
                if (rings_done) continue;
                rings_done = true;
                uint8_t* base = static_cast<uint8_t*>(c.k);   // the range's first cache
                if (pos < g_.window) {   // (the ring maps only the positions held: cells 0 .. pos - 1)
                    regions.push_back({base, (size_t) pos * c.cs});
                    continue;
                }
                const int64_t w = g_.window, first = ((pos - w) % c.cap + c.cap) % c.cap;
                const int64_t run = std::min(w, c.cap - first);
                regions.push_back({base + (size_t) first * c.cs, (size_t) run * c.cs});
                regions.push_back({base, (size_t) (w - run) * c.cs});
            }
        if (card == 0) {
            st.regions.insert(st.regions.end(), regions.begin(), regions.end());
        } else if (card == 1) {
            st.peer_regions = std::move(regions);
            st.peer_stream = m_.tensor() ? sh_->tensor->stream1 : sh_->split->cards[1].stream;
            st.peer_device = m_.device_of(1);
        } else {
            core::RunningState::LaterCard later;
            later.regions = std::move(regions);
            later.stream = sh_->split->cards[(size_t) card].stream;
            later.device = m_.device_of(card);
            st.further.push_back(std::move(later));
        }
    }
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    keep_before(pos);
    mirrored_ = 0;
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    const bool was_stale = stale_;
    stale_ = false;
    if (was_stale) draft_reset(pos);
    else if (ds_) note_rewind(*ds_, pos);   // restore_cells already reset a parked or swapped slot
    return {};
}

size_t Session::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l)
        if (!g_.swa[(size_t) l]) n += 2 * (size_t) positions * cell_bytes();
    return n;
}

// The cache owns the image and bounds unchanged_tokens at the first rewrite.
// Only accept a complete, physically restored image in this model's exact layout.
bool Session::reuses_restored_cells() const {
    if (!m_.tensor()) return alone() && !m_.cut().split() && m_.kv_type() == KvType::I8 && m_.kv_host_vmm() && !m_.flags().kv_host_vmm_auto;
    return m_.kv_type() == KvType::N4 && g_.n_kv == 2 && g_.hd == kHeadDim;
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    const auto* src = dynamic_cast<const Session*>(&from);
    if (!src || src == this || &src->m_ != &m_ || !copies_cells() || src->stale_ || positions <= 0 ||
        positions > m_.context() || positions > (int64_t) src->hist_.size() || src->pooled_.size() != kTensorCards)
        return false;
    for (const auto& pool : src->pooled_)
        if (positions > pool.backed()) return false;
    return true;
}

// The serving loop holds the source checkpoint through this call. Its global prefix is immutable.
// The checkpoint restores the sliding rings and history separately and resets the drafter at that position.
model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    if (!can_copy_cells_from(from, positions)) return {model::Status::Refused, "museglimmer: unavailable tensor prefix"};
    auto& src = static_cast<Session&>(from);
    if (auto b = kv_back(positions); !b.ok()) return b;
    if (cudaStreamSynchronize(src.stream_) != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess ||
        !tensor_sync() || !src.cards_met() || !cards_met())
        return {model::Status::Error, "museglimmer: tensor prefix stream failed"};
    const size_t stride = cells_bytes(1) / cell_bytes() * kv_cell_bytes(KvType::N4, 1, g_.hd);
    uint8_t* in[2] = {};
    uint8_t* out[2] = {};
    if (!tensor_planes(g_, src.caches_, src.tensor_caches_, positions, stride, in) ||
        !tensor_planes(g_, caches_, tensor_caches_, positions, stride, out))
        return {model::Status::Error, "museglimmer: tensor prefix layout mismatch"};
    stale_ = true;
    bool ok = true;
    for (int r = 0; r < kTensorCards; ++r) {
        const core::OnDevice on(m_.device_of(r));
        ok &= cudaMemcpyAsync(out[r], in[r], (size_t) positions * stride, cudaMemcpyDeviceToDevice,
                              r ? sh_->tensor->stream1 : stream_) == cudaSuccess;
    }
    // Drain both even when a submission or completion failed.
    ok &= cudaStreamSynchronize(stream_) == cudaSuccess;
    ok &= tensor_sync();
    if (!ok) return {model::Status::Error, "museglimmer: tensor prefix copy failed"};
    return {};
}

// A global layer's cache is cell-major ([cell][head][dim]): its first `positions` cells are one run.
int64_t Session::reusable_prefix(int64_t positions, const core::ConversationKvReuse& reuse) const {
    if (!reuses_restored_cells() || positions <= 0 || positions > m_.context() || restored_tokens_ <= 0 ||
        reuse.unchanged_tokens <= 0 || reuse.unchanged_tokens > reuse.captured_tokens ||
        reuse.captured_tokens > m_.context() || !reuse.stages.empty() || reuse.kv.empty() ||
        restored_image_ != reinterpret_cast<uintptr_t>(reuse.kv.data())) return 0;
    const size_t run = (size_t) reuse.captured_tokens * cell_bytes();
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        if (i >= reuse.kv.size()) return 0;
        const auto& k = reuse.kv[i++];
        const LayerShape s = g_.shape(l);
        if (k.format != cell_format() || k.page_size != 1 || k.cells != reuse.captured_tokens ||
            k.heads != s.n_kv || k.head_dim != s.hd || k.k.size() != run || k.v.size() != run ||
            !k.k_scale.empty() || !k.v_scale.empty() || !k.pooled.empty()) return 0;
    }
    return i == reuse.kv.size() ? std::min({positions, restored_tokens_, reuse.unchanged_tokens}) : 0;
}

size_t Session::cells_capture_bytes(int64_t positions, const core::ConversationKvReuse* reuse) const {
    if (m_.tensor()) {
        if (positions < 0 || positions > m_.context()) return SIZE_MAX;
        if (!reuse || !reuses_restored_cells()) return cells_bytes(positions);
        const int64_t old = reuse->captured_tokens;
        if (reuse->unchanged_tokens <= 0 || reuse->unchanged_tokens > old || old > m_.context() ||
            !reuse->stages.empty() || reuse->kv.size() != (size_t) std::count(g_.swa.begin(), g_.swa.end(), false))
            return SIZE_MAX;
        const size_t run = (size_t) positions * cell_bytes();
        size_t peak = reuse->kv.capacity() * sizeof(core::ConversationKv);
        for (const auto& k : reuse->kv) {
            if (k.format != cell_format() || k.page_size != 1 || k.cells != old || k.heads != g_.n_kv ||
                k.head_dim != g_.hd || k.pooled_rows || k.idx_dim || k.held_from != -1 ||
                k.k_scale.bytes() || k.v_scale.bytes() || k.pooled.bytes()) return SIZE_MAX;
            for (const auto* buf : {&k.k, &k.v}) {
                if (buf->size() != (size_t) old * cell_bytes()) return SIZE_MAX;
                const size_t bytes = buf->allocation_peak(run, true);
                if (bytes > SIZE_MAX - peak) return SIZE_MAX;
                peak += bytes;
            }
        }
        return peak;
    }
    if (!reuse) return cells_bytes(positions);
    if (!reusable_prefix(positions, *reuse)) return SIZE_MAX;
    const size_t run = (size_t) positions * cell_bytes();
    size_t peak = reuse->bytes();
    for (const auto& k : reuse->kv) {
        for (const auto* b : {&k.k, &k.v}) {
            const size_t now = b->bytes(), next = b->allocation_peak(run, true);
            if (next == SIZE_MAX || next < now || next - now > SIZE_MAX - peak) return SIZE_MAX;
            peak += next - now;
        }
    }
    return peak;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (m_.tensor()) {
        core::ConversationKvReuse empty;
        return save_reusing_cells(kv, positions, empty, nullptr);
    }
    return save_global(kv, positions, nullptr, nullptr);
}

model::Result Session::save_reusing_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                         core::ConversationKvReuse& reuse, size_t* reused_bytes) {
    if (m_.tensor()) {
        if (reused_bytes) *reused_bytes = 0;
        if (stale_) return stale();
        if (positions < 0 || positions > m_.context()) return {model::Status::Error, "museglimmer: positions past the context"};
        cudaStreamSynchronize(stream_);
        if (!split_sync() || !tensor_sync()) return {model::Status::Error, "museglimmer: a card's stream failed"};
        const bool retained = reuses_restored_cells() && !reuse.kv.empty() && cells_capture_bytes(positions, &reuse) != SIZE_MAX;
        const int64_t first = retained ? std::min(reuse.unchanged_tokens, positions) : 0;
        kv.clear();
        if (retained) kv = std::move(reuse.kv);
        else reuse = {};
        const size_t run = (size_t) positions * cell_bytes();
        kv.resize((size_t) std::count(g_.swa.begin(), g_.swa.end(), false));
        for (auto& k : kv) {
            k.format = cell_format();
            k.page_size = 1;
            k.cells = positions;
            k.heads = g_.n_kv;
            k.head_dim = g_.hd;
            k.k.resize_for_overwrite(run, nullptr, retained);
            k.v.resize_for_overwrite(run, nullptr, retained);
        }
        if (reuses_restored_cells()) {
            if (auto ok = transfer_cells(*sh_->tensor, g_, caches_, tensor_caches_, kv, first, positions)) {
                if (!*ok) return {model::Status::Error, "museglimmer: saving tensor cells failed"};
                if (reused_bytes) *reused_bytes = cells_bytes(first);
                return {};
            }
        }
        // A layout or staging fallback overwrites every cell, even with retained buffers.
        size_t i = 0;
        for (int l = 0; l < g_.n_layers; ++l) {
            if (g_.swa[(size_t) l]) continue;
            auto& k = kv[i++];
            const int64_t cs = caches_[(size_t) l].cs;
            const size_t row = cell_bytes();
            const auto down = [&](const void* dev, core::ConversationBuffer& to) {
                return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                    return core::cells_copy(p, (uint8_t*) dev, at, n, row, cs, true);
                });
            };
            if (m_.tensor()) {
                const KvType t = layer_kv(m_.kv_type(), false);
                const size_t half = (size_t) kv_cell_bytes(t, g_.n_kv / 2, g_.hd);
                if (g_.n_kv % 2 != 0) return {model::Status::NotImplemented, "museglimmer: tensor cell parking needs an even KV head count"};
                const CellParts part = cell_parts(t, g_.hd);
                std::vector<uint8_t> h0((size_t) positions * half), h1((size_t) positions * half);
                auto copy_pair = [&](const void* d0, int64_t cs0, const void* d1, int64_t cs1, core::ConversationBuffer& to) {
                    {
                        const core::OnDevice on0(m_.device_of(0));
                        if (!core::cells_copy(h0.data(), (uint8_t*) d0, 0, h0.size(), half, cs0, true)) return false;
                    }
                    {
                        const core::OnDevice on1(m_.device_of(1));
                        if (!core::cells_copy(h1.data(), (uint8_t*) d1, 0, h1.size(), half, cs1, true)) return false;
                    }
                    return sh_->tensor->cell_workers.run(positions, [&](int id, int workers) {
                        const size_t first = (size_t) positions * id / workers, last = (size_t) positions * (id + 1) / workers;
                        return convert_cells(to, first, last - first, row, h0.data() + first * half, h1.data() + first * half,
                                             half, g_.n_kv, part);
                    });
                };
                if (!copy_pair(caches_[(size_t) l].k, caches_[(size_t) l].cs, tensor_caches_[(size_t) l].k, tensor_caches_[(size_t) l].cs, k.k) ||
                    !copy_pair(caches_[(size_t) l].v, caches_[(size_t) l].cs, tensor_caches_[(size_t) l].v, tensor_caches_[(size_t) l].cs, k.v))
                    return {model::Status::Error, "museglimmer: reading a cache back failed"};
            } else {
                const core::OnDevice on(m_.device_of(m_.card_of(l)));   // [split] the cells' card: its pool maps them for it alone
                if (!down(caches_[(size_t) l].k, k.k) || !down(caches_[(size_t) l].v, k.v))
                    return {model::Status::Error, "museglimmer: reading a cache back failed"};
            }
        }
        return {};
    }
    return save_global(kv, positions, &reuse, reused_bytes);
}

model::Result Session::save_global(std::vector<core::ConversationKv>& kv, int64_t positions,
                                  core::ConversationKvReuse* reuse, size_t* reused_bytes) {
    if (reused_bytes) *reused_bytes = 0;
    if (stale_) return stale();
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "museglimmer: positions past the context"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "museglimmer: stream failed before transferring global KV"};
    if (!split_sync()) return {model::Status::Error, "museglimmer: a card's stream failed"};
    const int64_t prefix = reuse ? reusable_prefix(positions, *reuse) : 0;
    const size_t skip = (size_t) prefix * cell_bytes();
    if (skip) {
        if (&kv != &reuse->kv) kv = std::move(reuse->kv);
        reuse->unchanged_tokens = prefix;
        restored_tokens_ = 0;
    } else {
        if (reuse) *reuse = {};
        kv.clear();
    }
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes();
        core::ConversationKv& k = skip ? kv[i] : kv.emplace_back();
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.heads = s.n_kv;
        k.head_dim = s.hd;
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes();
        const auto down = [&](const void* dev, core::ConversationBuffer& to) {
            return to.visit(skip, to.size() - skip, [&](uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(p, (uint8_t*) dev, at, n, row, cs, true);
            });
        };
        k.k.resize_for_overwrite(run, nullptr, skip != 0);
        k.v.resize_for_overwrite(run, nullptr, skip != 0);
        const core::OnDevice on(m_.device_of(m_.card_of(l)));   // [split] the cells' card: its pool maps them for it alone
        if (!down(caches_[(size_t) l].k, k.k) || !down(caches_[(size_t) l].v, k.v))
            return {model::Status::Error, "museglimmer: reading a cache back failed"};
        ++i;
    }
    if (reused_bytes) *reused_bytes = 2 * i * skip;
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    keep_before(0);
    mirrored_ = 0;
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "museglimmer: positions past the context"};
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "museglimmer: stream failed before restoring global KV"};
    draft_reset(positions);
    if (!split_sync() || !tensor_sync()) return {model::Status::Error, "museglimmer: a card's stream failed"};
    const size_t run = (size_t) positions * cell_bytes();
    const size_t layers = (size_t) std::count(g_.swa.begin(), g_.swa.end(), false);
    if (kv.size() < layers) return {model::Status::Error, "museglimmer: a parked conversation has other layers"};
    for (size_t j = 0; j < layers; ++j) {
        const auto& k = kv[j];
        if (k.format != cell_format() || k.cells != positions || k.heads != g_.n_kv ||
            k.head_dim != g_.hd || k.k.size() < run || k.v.size() < run)
            return {model::Status::Error, "museglimmer: a parked conversation has other caches"};
    }
    if (kv.size() == layers && m_.tensor() && m_.kv_type() == KvType::N4) {
        if (auto ok = transfer_cells(*sh_->tensor, g_, caches_, tensor_caches_, kv, 0, positions))
            return *ok ? model::Result{} : model::Result{model::Status::Error, "museglimmer: restoring tensor cells failed"};
    }
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes();
        const auto up = [&](void* dev, const core::ConversationBuffer& from) {
            return from.visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, n, row, cs, false);
            });
        };
        if (m_.tensor()) {
            const KvType t = layer_kv(m_.kv_type(), false);
            const size_t half = (size_t) kv_cell_bytes(t, g_.n_kv / 2, g_.hd);
            if (g_.n_kv % 2 != 0) return {model::Status::NotImplemented, "museglimmer: tensor cell restore needs an even KV head count"};
            const CellParts part = cell_parts(t, g_.hd);
            std::vector<uint8_t> h0((size_t) positions * half), h1((size_t) positions * half);
            auto put_pair = [&](void* d0, int64_t cs0, void* d1, int64_t cs1, const core::ConversationBuffer& from) {
                const bool ok = sh_->tensor->cell_workers.run(positions, [&](int id, int workers) {
                    const size_t first = (size_t) positions * id / workers, last = (size_t) positions * (id + 1) / workers;
                    return convert_cells(from, first, last - first, row, h0.data() + first * half, h1.data() + first * half,
                                         half, g_.n_kv, part);
                });
                if (!ok) return false;
                {
                    const core::OnDevice on0(m_.device_of(0));
                    if (!core::cells_copy(h0.data(), (uint8_t*) d0, 0, h0.size(), half, cs0, false)) return false;
                }
                {
                    const core::OnDevice on1(m_.device_of(1));
                    if (!core::cells_copy(h1.data(), (uint8_t*) d1, 0, h1.size(), half, cs1, false)) return false;
                }
                return true;
            };
            if (!put_pair(caches_[(size_t) l].k, caches_[(size_t) l].cs, tensor_caches_[(size_t) l].k, tensor_caches_[(size_t) l].cs, kv[i].k) ||
                !put_pair(caches_[(size_t) l].v, caches_[(size_t) l].cs, tensor_caches_[(size_t) l].v, tensor_caches_[(size_t) l].cs, kv[i].v))
                return {model::Status::Error, "museglimmer: writing a cache back failed"};
        } else {
            const core::OnDevice on(m_.device_of(m_.card_of(l)));
            if (!up(caches_[(size_t) l].k, kv[i].k) || !up(caches_[(size_t) l].v, kv[i].v))
                return {model::Status::Error, "museglimmer: writing a cache back failed"};
        }
        ++i;
    }
    if (reuses_restored_cells()) {
        restored_image_ = reinterpret_cast<uintptr_t>(kv.data());
        restored_tokens_ = positions;
    }
    return {};
}

// ---- the KV pool (model/adapter.hpp, core/pooled_kv.hpp)
model::Result Session::kv_back(int64_t positions) {
    for (int c = 0; c < m_.cards(); ++c) {   // each card's layers from its own pool
        bool refused = false;
        std::string err;
        const core::OnDevice on(m_.device_of(c));
        if (!pooled_[(size_t) c].back(std::min<int64_t>(positions, m_.context()), m_.kv_pool(c), m_.clear_stream(c), refused, err))
            return {refused ? model::Status::Refused : model::Status::Error, "museglimmer: " + err};
    }
    return {};
}

// a slot that holds nothing gives back its rings, logits and window graphs (their memory is counted in the pool's)
void Session::clear_graphs() {
    tensor_sync();
    graphs_.clear();
    direct_.clear();
    nocapture_.clear();
    split_graphs_.clear();
    heads_.reset();
    mirrored_ = 0;
    tried_heads_ = false;
}

void Session::evict_graphs(uint64_t keep_bucket) {
    for (auto it = graphs_.begin(); it != graphs_.end();) {
        if (((it->first >> 40) & 0x3fffffull) != keep_bucket) it = graphs_.erase(it);
        else ++it;
    }
    for (auto it = direct_.begin(); it != direct_.end();) {
        if (((*it >> 40) & 0x3fffffull) != keep_bucket) it = direct_.erase(it);
        else ++it;
    }
}

void Session::kv_trim(int64_t positions) {
    keep_before(positions);
    mirrored_ = std::clamp<int64_t>(positions, 0, mirrored_);
    nocapture_.clear();   // each request may find the memory for a graph that an earlier one did not
    if (positions <= 0) {
        cudaStreamSynchronize(stream_);
        split_sync();
        clear_graphs();
        draft_reset(0);   // the drafter's rings go with the fixed region
    } else if (ds_ && positions < ds_->end) {
        ds_->rewind(positions);
    }
    for (int c = 0; c < m_.cards(); ++c) {
        const core::OnDevice on(m_.device_of(c));
        pooled_[(size_t) c].trim(positions, m_.kv_pool(c));
    }
}

std::string Session::kv_pool_line() const {
    if (pooled_.empty() || pooled_[0].empty()) return {};
    uint64_t free = 0, budget = 0, dev_backing = 0, all_backing = 0;
    for (int c = 0; c < m_.cards(); ++c) {
        free += m_.kv_pool(c).pool.free();
        budget += m_.kv_pool(c).pool.budget();
        dev_backing += pooled_[(size_t) c].device_backing();
        all_backing += pooled_[(size_t) c].backing();
    }
    const uint64_t host_backing = all_backing > dev_backing ? all_backing - dev_backing : 0;
    char line[240];
    if (host_backing > 0)
        std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB VRAM, %.0f MiB host VMM)",
                      (double) free / 1048576.0, (double) budget / 1048576.0, (long long) pooled_[0].backed(),
                      (double) dev_backing / 1048576.0, (double) host_backing / 1048576.0);
    else
        std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                      (double) free / 1048576.0, (double) budget / 1048576.0, (long long) pooled_[0].backed(),
                      (double) dev_backing / 1048576.0);
    return line;
}

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (pooled_.empty() || pooled_[0].empty()) return -1;
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->m_ != &m_) return -1;
    const int64_t want = std::min<int64_t>(positions, m_.context());
    std::vector<core::KvCardNeed> cards;
    cards.reserve((size_t) m_.cards());
    for (int c = 0; c < m_.cards(); ++c) {
        const core::SharedKvPool& shared = m_.kv_pool(c);
        const core::PooledKv& pk = pooled_[(size_t) c];
        const std::lock_guard<std::mutex> lk(shared.mu);
        cards.push_back({want > pk.backed() ? pk.growth(want) : 0, shared.pool.free(), other->pooled_[(size_t) c].pool_held()});
    }
    return core::kv_pool_fits_after(cards.data(), cards.size());
}

std::vector<Session::CardKv> Session::kv_by_card() const {
    std::vector<CardKv> v;
    for (int c = 0; c < m_.cards(); ++c) v.push_back({m_.device_of(c), pooled_[(size_t) c].backing()});
    return v;
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    std::vector<CardKv> v;
    for (int c = 0; c < m_.cards(); ++c)
        if (const uint64_t held = m_.kv_pool(c).reservoir.free_bytes()) v.push_back({m_.device_of(c), held});
    return v;
}

}  // namespace basalt::models::museglimmer
