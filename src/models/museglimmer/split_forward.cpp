// src/models/museglimmer/split_forward.cpp - a split's run over the cards (split_run.hpp): the later cards' scratch and the
// hand-off, a window's graphs (one a card), a prompt chunk's or a picture's rows card by card.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace basalt::models::museglimmer {

SplitShared::~SplitShared() {
    sync();
    batch.clear();
    if (!dev_bufs.empty() && !cards.empty()) {
        const core::OnDevice on(cards[0].dev);
        for (void* p : dev_bufs) cudaFree(p);
        dev_bufs.clear();
    }
    for (Card& c : cards) {
        const core::OnDevice on(c.dev);
        c.sh.reset();
        if (c.copied_in) cudaEventDestroy(c.copied_in);
        if (c.done) cudaEventDestroy(c.done);
        if (c.stream) cudaStreamDestroy(c.stream);
    }
    for (void* p : host) cudaFreeHost(p);
}

bool SplitShared::sync() const {
    bool ok = true;
    for (const Card& c : cards)
        if (c.stream) {
            const core::OnDevice on(c.dev);
            ok &= cudaStreamSynchronize(c.stream) == cudaSuccess;
        }
    return ok;
}

bool SplitShared::init(const MuseGlimmerModel& m, int rows, std::string& err) {
    const int n = m.cut().cards();
    const size_t E = (size_t) m.geo().n_embd;
    cards.resize((size_t) n);
    for (int c = 0; c < n; ++c) {
        Card& cd = cards[(size_t) c];
        cd.dev = m.device_of(c);
        const core::OnDevice on(cd.dev);
        if (cudaEventCreateWithFlags(&cd.done, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create an event on CUDA" + std::to_string(cd.dev);
            return false;
        }
        if (c == 0) continue;
        if (cudaStreamCreateWithFlags(&cd.stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&cd.copied_in, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create a stream or event on CUDA" + std::to_string(cd.dev);
            return false;
        }
        cd.sh = std::make_unique<Shared>();
        if (!cd.sh->init(m, rows, false, err, false) || !cd.sh->prompt.init(m, err)) {
            err = "CUDA" + std::to_string(cd.dev) + ": " + err;
            return false;
        }
    }
    // Flags stay in mapped host memory so the CPU resets them to 0 between windows.
    // Direct P2P device hand-off is opt-in (BASALT_GLIMMER_P2P_DECODE=1): on PCIe 3.0 x8 dual 5060 Ti,
    // SM-driven peer writes measured +0.04 to +1.17 ms/round slower than mapped host RAM.
    const size_t x = (size_t) rows * E * 4, act = (size_t) rows * E * 2, flags = 256;
    int taps = 0;
    for (int j = 0; j < kTaps; ++j) taps += m.has_drafter() && m.card_of(kTapLayers[j]) > 0;
    const char* p2p_env = std::getenv("BASALT_GLIMMER_P2P_DECODE");
    bool direct = (p2p_env && p2p_env[0] == '1' && p2p_env[1] == '\0') && n > 1;
    auto can_reach = [](int from, int to) {
        if (from == to) return true;
        int can = 0;
        const core::OnDevice on(from);
        if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can) {
            cudaGetLastError();
            basalt::log::info("basalt museglimmer", "split p2p check: %d->%d can_access=0", from, to);
            return false;
        }
        cudaStream_t tmp = nullptr;
        bool ok = false;
        if (cudaStreamCreateWithFlags(&tmp, cudaStreamNonBlocking) == cudaSuccess) {
            ok = core::peer_copy_verified(to, tmp);
            cudaStreamDestroy(tmp);
        }
        cudaGetLastError();
        if (!ok) basalt::log::info("basalt museglimmer", "split p2p check: %d->%d peer_copy_verified=0", from, to);
        return ok;
    };
    for (int c = 1; direct && c < n; ++c) direct = can_reach(cards[(size_t) c - 1].dev, cards[(size_t) c].dev);
    if (direct) direct = can_reach(cards[(size_t) n - 1].dev, cards[0].dev);
    for (int j = 0; direct && j < kTaps; ++j) {
        if (m.has_drafter() && m.card_of(kTapLayers[j]) > 0) {
            direct = can_reach(cards[(size_t) m.card_of(kTapLayers[j])].dev, cards[0].dev);
        }
    }
    const char* pipe_env = std::getenv("BASALT_GLIMMER_SPLIT_PIPE");
    pipe_prompt = !(pipe_env && pipe_env[0] == '0' && pipe_env[1] == '\0');
    const size_t bytes = direct ? flags : flags + (size_t) (n - 1) * (x + act) + act + (size_t) taps * act;
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        err = "out of page-locked memory for the split's hand-off";
        return false;
    }
    host.push_back(p);
    std::memset(p, 0, bytes);
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess) {
        cudaGetLastError();
        err = "the split's hand-off is not mapped";
        return false;
    }
    uint8_t* at = static_cast<uint8_t*>(d);
    uint32_t* flag = reinterpret_cast<uint32_t*>(at);
    at += flags;
    into.assign((size_t) n, Hand{});
    ret_flag = flag;
    tap.assign(kTaps, nullptr);
    p2p_decode = direct;
    if (direct) {
        for (int c = 1; c < n; ++c) {
            Hand& h = into[(size_t) c];
            h.flag = flag + 16 * c;
            h.x = cards[(size_t) c].sh->x;
            h.act = static_cast<float*>(cards[(size_t) c].sh->act);
        }
        const core::OnDevice on(cards[0].dev);
        bool ok = true;
        ret = static_cast<uint16_t*>(core::device_take(dev_bufs, act, ok));
        for (int j = 0; j < kTaps; ++j)
            if (m.has_drafter() && m.card_of(kTapLayers[j]) > 0)
                tap[(size_t) j] = static_cast<uint16_t*>(core::device_take(dev_bufs, act, ok));
        if (!ok) {
            cudaGetLastError();
            err = "out of device memory for P2P split decode hand-off";
            return false;
        }
    } else {
        for (int c = 1; c < n; ++c) {
            Hand& h = into[(size_t) c];
            h.flag = flag + 16 * c;   // each flag on its own 64 bytes
            h.x = reinterpret_cast<float*>(at);
            h.act = reinterpret_cast<float*>(at + x);
            at += x + act;
        }
        ret = reinterpret_cast<uint16_t*>(at);
        at += act;
        for (int j = 0; j < kTaps; ++j)
            if (m.has_drafter() && m.card_of(kTapLayers[j]) > 0) {
                tap[(size_t) j] = reinterpret_cast<uint16_t*>(at);
                at += act;
            }
    }
    basalt::log::info("basalt museglimmer", "split decode hand-off: p2p_decode=%s (%d cards, %d remote taps)",
                      p2p_decode ? "yes" : "no", n, taps);
    return true;
}

bool Session::split_init(std::string& err) {
    if (sh_->split) return true;
    auto sp = std::make_unique<SplitShared>();
    if (!sp->init(m_, sh_->R, err)) return false;
    sh_->split = std::move(sp);
    return true;
}

bool Session::split_sync() const {
    return !sh_ || !sh_->split || sh_->split->sync();
}

// ---- a window: one graph a card

// The main card: the embedding, its layers, the rows to the next card; then the last card's final-normed rows back and the
// head over the last `head` rows (as body()).
void Session::split_main_body(int rows, int head, int64_t full_keys, float* logits, bool tree) {
    Shared& x = *x_;
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    {
        bk::PdlScope pdl(true, true);
        const Mat& em = m_.embedding();
        embed_rows(em.w, em.scale, em.rows, x.io, rows, E, g_.rms_eps, x.x, stream_);
        wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
        layers(x, 0, m_.cut().end(0), rows, full_keys, stream_, tree);
    }
    const SplitShared::Hand& h = sp.into[1];
    bk::copy_from_mapped(h.x, x.x, n, stream_);
    bk::copy_from_mapped(h.act, static_cast<const float*>(x.act), n / 2, stream_);
    bk::signal_flag(h.flag, 1, stream_);
    bk::wait_flag_ge(sp.ret_flag, 1, stream_);
    for (int j = 0; j < kTaps; ++j)   // the later cards' taps (BF16), in j order after the main card's
        if (sp.tap[(size_t) j]) {
            if (sp.p2p_decode) {
                drafter_tap_packed(j, sp.tap[(size_t) j], rows);
            } else {
                bk::copy_from_mapped(x.mlp, reinterpret_cast<const float*>(sp.tap[(size_t) j]), n / 2, stream_);
                drafter_tap_packed(j, x.mlp, rows);
            }
        }
    if (head <= 0) return;
    const void* head_act = sp.ret;
    if (!sp.p2p_decode) {
        bk::copy_from_mapped(static_cast<float*>(x.act), reinterpret_cast<const float*>(sp.ret), (int64_t) head * E / 2, stream_);
        head_act = x.act;
    }
    bk::PdlScope pdl(true, true);
    const Mat& hm = m_.head();
    product(x, hm, x.hraw, hm.rows, head, head_act, stream_);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
}

// A later card: the rows of the card before it, its layers, the rows on to the next card or (the last) back to the main one.
void Session::split_card_body(int card, int rows, int head, int64_t full_keys, bool tree) {
    SplitShared& sp = *sh_->split;
    SplitShared::Card& cd = sp.cards[(size_t) card];
    Shared& x = *cd.sh;
    const cudaStream_t st = cd.stream;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    const SplitShared::Hand& in = sp.into[(size_t) card];
    bk::wait_flag_ge(in.flag, 1, st);
    if (!sp.p2p_decode) {
        bk::copy_from_mapped(x.x, in.x, n, st);
        bk::copy_from_mapped(static_cast<float*>(x.act), in.act, n / 2, st);
    }
    {
        bk::PdlScope pdl(true, true);
        layers(x, m_.cut().begin(card), m_.cut().end(card), rows, full_keys, st, tree);   // (the card's own key tables)
    }
    if (card + 1 < m_.cut().cards()) {
        const SplitShared::Hand& out = sp.into[(size_t) card + 1];
        bk::copy_from_mapped(out.x, x.x, n, st);
        bk::copy_from_mapped(out.act, static_cast<const float*>(x.act), n / 2, st);
        bk::signal_flag(out.flag, 1, st);
    } else {
        if (head > 0) {
            wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.mlp, st);
            bk::copy_from_mapped(reinterpret_cast<float*>(sp.ret), x.mlp, (int64_t) head * E / 2, st);
        }
        bk::signal_flag(sp.ret_flag, 1, st);
    }
}

// A window over the cards: every card's graph for the window's shape (a decode window's `shape`, or a batch's composition
// from view_), captured before any of them runs (a graph waits on the card before it, so no kernel may load lazily while a
// wait holds a card), the later cards' launched first. The window before has run on every card when the flags come down.
// `tree`: a tree window (tree_window): its key tables and depths, staged in tree_h_ and on the main card by forward, go to
// every later card too, and each card's layers read their own copy (`shape` holds the tree's bit, so its graphs are its own).
bool Session::split_window(int rows, int head, int64_t full_keys, float* logits, uint64_t shape, std::string& err, bool tree) {
    SplitShared& sp = *sh_->split;
    const int n = m_.cut().cards();
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !sp.sync()) {
        err = "a card's stream failed";
        return false;
    }
    for (int c = 1; c < n; ++c) *(volatile uint32_t*) sp.into[(size_t) c].flag = 0;
    *(volatile uint32_t*) sp.ret_flag = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int c = 1; c < n; ++c) {   // the rows' tokens and positions, as the main card staged them
        SplitShared::Card& cd = sp.cards[(size_t) c];
        const core::OnDevice on(cd.dev);
        cudaMemcpyAsync(cd.sh->io, staged_h_, (size_t) 2 * x_->R * 4, cudaMemcpyHostToDevice, cd.stream);
        if (tree) cudaMemcpyAsync(cd.sh->tree, tree_h_, (size_t) kRows * (kTreeSlots + 1) * 4, cudaMemcpyHostToDevice, cd.stream);
    }
    std::vector<core::CapturedGraph>* gs = nullptr;
    std::vector<uint64_t> key;
    if (view_) {
        key = {(uint64_t) full_keys, (uint64_t) rows};
        for (int i = 0; i < view_->n; ++i)
            key.insert(key.end(), {(uint64_t) (uintptr_t) view_->ss[i], (uint64_t) view_->w.segs[(size_t) i].rows, (uint64_t) view_->head[i]});
        gs = sp.batch.find(key);
    } else if (auto it = split_graphs_.find(shape); it != split_graphs_.end()) {
        gs = &it->second;
    }
    if (!gs) {
        std::vector<core::CapturedGraph> fresh((size_t) n);
        for (int c = n - 1; c >= 0; --c) {
            const core::OnDevice on(m_.device_of(c));
            const cudaStream_t st = c > 0 ? sp.cards[(size_t) c].stream : stream_;
            if (!fresh[(size_t) c].begin(st, err)) return false;
            if (c > 0) split_card_body(c, rows, head, full_keys, tree);
            else split_main_body(rows, head, full_keys, logits, tree);
            if (!fresh[(size_t) c].end(st, err)) return false;
        }
        gs = view_ ? &sp.batch.insert(std::move(key), std::move(fresh)) : &(split_graphs_[shape] = std::move(fresh));
    }
    for (int c = n - 1; c > 0; --c) {
        const core::OnDevice on(m_.device_of(c));
        if (!(*gs)[(size_t) c].launch(sp.cards[(size_t) c].stream, err)) return false;
    }
    return (*gs)[0].launch(stream_, err);
}

// ---- a prompt chunk or a picture's rows: each card's prompt path in turn, the residual and the next layer's input
// copied to the next card (no rounding at the cut); the main card's stream waits for the last card. `taps`: the drafter's
// taps of the rows are taken, a later card's on the main card. `kv_only`: PromptPath::forward's, for the card of the
// model's last layer; no card takes that layer's rows back.
void Session::split_prompt(const int32_t* tokens, const float* pic, int n, int64_t pos0, bool taps, bool kv_only, bool drain) {
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    const bool pipe = sp.pipe_prompt && !drain && !taps;
    if (tokens) sh_->prompt.chunk(tokens, n, pos0, caches_, stream_, false, m_.cut().end(0), taps, kv_only);
    else sh_->prompt.picture(pic, n, pos0, caches_, stream_, m_.cut().end(0));
    const PromptPath* prev = &sh_->prompt;
    cudaStream_t prev_st = stream_;
    for (int c = 1; c < m_.cut().cards(); ++c) {
        const SplitShared::Card& before = sp.cards[(size_t) c - 1];
        SplitShared::Card& cd = sp.cards[(size_t) c];
        {
            const core::OnDevice on(before.dev);
            cudaEventRecord(before.done, prev_st);
        }
        const core::OnDevice on(cd.dev);
        PromptPath& p = cd.sh->prompt;
        p.taps_to(&sh_->prompt, stream_);
        cudaStreamWaitEvent(cd.stream, before.done, 0);
        const int32_t* pos = p.positions(n, pos0, cd.stream);
        cudaMemcpyPeerAsync(p.x_rows(), cd.dev, prev->x_rows(), before.dev, (size_t) n * E * 4, cd.stream);
        if (m_.layer(m_.cut().begin(c)).stq_qgkv.blob) {
            cudaMemcpyPeerAsync(p.xn_rows(), cd.dev, prev->xn_rows(), before.dev, (size_t) n * E * 4, cd.stream);
        } else {
            cudaMemcpyPeerAsync(p.a4_rows(), cd.dev, prev->a4_rows(), before.dev, basalt::prefill::fp4_dense::act_bytes(n, E), cd.stream);
            cudaMemcpyPeerAsync(p.gs_rows(), cd.dev, prev->gs_rows(), before.dev, (size_t) n * 4, cd.stream);
        }
        if (pipe) {
            cudaEventRecord(cd.copied_in, cd.stream);
            const core::OnDevice on_prev(before.dev);
            cudaStreamWaitEvent(prev_st, cd.copied_in, 0);
        }
        p.forward(m_.cut().begin(c), m_.cut().end(c), n, pos0, pos, caches_, cd.stream, false, taps, kv_only);
        prev = &p;
        prev_st = cd.stream;
    }
    if (!pipe) {
        const SplitShared::Card& last = sp.cards.back();
        {
            const core::OnDevice on(last.dev);
            cudaEventRecord(last.done, prev_st);
        }
        cudaStreamWaitEvent(stream_, last.done, 0);
    }
}

}  // namespace basalt::models::museglimmer
