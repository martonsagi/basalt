// tests/models/museglimmer/kv_state_test.cpp - a session's KV through a conversation checkpoint after the prompt has
// wrapped the window layers' rings, at --kv int8, fp16 and nvfp4: the drafter still offers its block on the wrapped cache, the
// saved state is running_bytes() long, restored it saves to the same bytes and decodes the same greedy tokens; filled to
// within 12 positions of the context end, fewer than a drafter block, the drafter offers nothing and the last positions
// still decode. Needs a Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either;
// pass --split after the pack for the two-card hand-off, stop/resume and fp8 checks. The drafter checks need a pack
// that carries it. --split-lookup additionally requires a two-card NVFP4 start with room for wide lookup.
// The cases follow PierpaoloPernici's community port (its kv_state_test).
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/model.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need(const model::Result& e, const char* what) {
    if (!e.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, e.message.c_str());
        std::exit(1);
    }
}

std::vector<int32_t> greedy(model::ModelSession& s, int32_t tok, int64_t pos, int n) {
    std::vector<int32_t> out;
    for (int i = 0; i < n; ++i) {
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = &tok, r.n_tokens = 1, r.pos = pos + i, r.next_token = &next;
        need(s.decode_window(r), "decode");
        out.push_back(next);
        tok = next;
    }
    return out;
}

std::vector<uint8_t> save(model::ModelSession& s, int64_t pos) {
    core::RunningState rs;
    need(s.running_state(pos, true, rs), "running_state");
    std::vector<uint8_t> bytes(rs.bytes());
    std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
    std::string err;
    if (!core::running_copy_out(rs, bytes.data(), err)) {
        std::fprintf(stderr, "copy out: %s\n", err.c_str());
        std::exit(1);
    }
    return bytes;
}

bool restore(model::ModelSession& s, const std::vector<uint8_t>& bytes, int64_t pos) {
    core::RunningState rs;
    if (!s.running_state(pos, false, rs).ok() || rs.bytes() != bytes.size()) return false;
    std::string err;
    if (!core::running_copy_in(rs, bytes.data(), err)) return false;
    return s.running_restored(pos, bytes.data()).ok();
}

int32_t token_at(int64_t i) { return 1000 + (int32_t) ((i * 7919) % 100000); }

// After the rings have wrapped, compare the same prefix in blocks of 16 and as one split lookup, including replay.
void split_lookup(model::ModelSession& s, int64_t at, const std::vector<uint8_t>& state, int vocab) {
    constexpr int stride = kernels::kLogprobStride;
    int32_t tokens[64], picks[64], ref[64];
    for (int i = 0; i < 64; ++i) tokens[i] = token_at(at + i);
    std::vector<float> logits((size_t) vocab * 64), row(vocab), lp(64 * stride), probs(64 * stride);
    const auto read = [&](int start, int n, int32_t* out, float* scores) {
        model::DecodeRequest r;
        r.tokens = tokens + start, r.n_tokens = n, r.pos = at + start, r.row_tokens = out;
        need(s.decode_window(r), "verify split rows");
        need(s.row_logprobs(0, n, out, 1, scores), "read split logprobs");
    };
    const auto draft = [&](int32_t anchor) {
        int32_t ids[16];
        float conf[16];
        int n = 0;
        need(s.draft_begin(anchor, at + 64, 15), "draft after verification");
        need(s.draft_end(ids, conf, 15, n, {}), "read draft after verification");
        check(n == 15, "a full block after verification");
        return std::vector<int32_t>(ids, ids + n);
    };
    check(restore(s, state, at), "restore before reference blocks");
    for (int i = 0; i < 64; i += 16) {
        read(i, 16, ref + i, lp.data() + i * stride);
        for (int j = 0; j < 16; ++j) need(s.copy_logits(j, logits.data() + (size_t) (i + j) * vocab), "copy block logits");
    }
    const auto drafts = draft(ref[63]);
    const auto next = greedy(s, ref[63], at + 64, 2);
    for (int n : {17, 31, 32, 33, 48, 63, 64, 64}) {
        check(restore(s, state, at), "restore before split lookup");
        read(0, n, picks, probs.data());
        int32_t last = -1;
        need(s.resample_row(n - 1, nullptr, nullptr, last), "redraw last lookup row");
        bool exact = last == ref[n - 1] && std::equal(picks, picks + n, ref);
        for (int i = 0; i < n; ++i) {
            need(s.copy_logits(i, row.data()), "copy split logits");
            exact &= std::memcmp(row.data(), logits.data() + (size_t) i * vocab, row.size() * sizeof(float)) == 0;
            exact &= std::memcmp(probs.data() + i * stride, lp.data() + i * stride, 4 * sizeof(float)) == 0;
        }
        if (n == 64) exact &= draft(picks[63]) == drafts && greedy(s, picks[63], at + n, 2) == next;
        check(exact, "split lookup matches the regular blocks at width " + std::to_string(n));
    }
    check(restore(s, state, at), "restore after split lookup");
}

// Compare one pipelined read to the same grid one piece at a time. Stopping between chunks drains the one in flight.
void pipelined_read(model::ModelSession& s, const model::PrefillRequest& p, const models::museglimmer::MuseGlimmerModel& m) {
    const int kChunk = m.tensor() ? models::museglimmer::kTensorChunk : models::museglimmer::kChunk;
    const bool drafter = m.has_drafter();
    const bool ahead = m.tensor() || models::museglimmer::split_ahead(m.pack(), m.cut(), drafter);
    const auto rings = save(s, p.n_tokens);
    std::vector<core::ConversationKv> cells;
    need(s.save_cells(cells, p.n_tokens), "save cells");
    const auto draft = [&] {
        std::vector<int32_t> ids(15);
        if (drafter) {
            float conf[15]{};
            int n = 0;
            need(s.draft_begin(1000, p.n_tokens, 15), "draft_begin");
            need(s.draft_end(ids.data(), conf, 15, n, {}), "draft_end");
            check(n == 15, "full draft block");
        }
        return ids;
    };
    const auto expected = draft();
    const auto compare = [&] {
        check(save(s, p.n_tokens) == rings, "identical window rings");
        std::vector<core::ConversationKv> got;
        need(s.save_cells(got, p.n_tokens), "read cells");
        check(cells.size() == got.size() && std::equal(cells.begin(), cells.end(), got.begin(), [](const auto& a, const auto& b) {
            return a.k == b.k && a.v == b.v;
        }), "identical global cells");
        if (drafter) check(draft() == expected, "identical drafts");
    };
    model::PrefillRequest q = p;
    for (int i = 0; i < p.n_tokens; i += q.n_tokens) {
        q.pos = i, q.tokens = p.tokens + i, q.n_tokens = std::min(kChunk, p.n_tokens - i);
        need(s.prefill_chunk(q), "one chunk at a time");
    }
    compare();
    if (m.tensor()) {
        check(s.prefill_window_rows() == kChunk && s.prefill_beside_rows() > kChunk &&
              s.prefill_alone_rows() % kChunk == 0 && s.prefill_alone_rows() > kChunk &&
              s.prefill_between_max_windows() == 2, "tensor reads between windows on the prompt grid");
        q = p;
        q.between = q.others = true;
        for (int i = 0; i < p.n_tokens; i += q.n_tokens) {
            q.pos = i, q.tokens = p.tokens + i, q.n_tokens = std::min(kChunk, p.n_tokens - i);
            q.rows_after = p.n_tokens - i - q.n_tokens;
            q.more = q.rows_after > 0;
            need(s.prefill_chunk(q), "tensor admission between decode rounds");
        }
        compare();
    }
    check(s.prefill_grid_yieldable() == m.tensor(), "only tensor mode yields inside a prompt grid");
    if (m.tensor()) {
        // One chunk is already queued on the second lane when the reader notices the shorter request.
        // Include a resume from inside the first grid chunk, so reported lengths must be relative to q.pos.
        for (const int offset : {0, 219}) {
            if (offset) {
                q = p;
                q.n_tokens = offset;
                need(s.prefill_chunk(q), "prefix before a yieldable read");
            }
            q = p;
            q.pos = offset, q.tokens += offset, q.n_tokens -= offset;
            model::PrefillYield yield;
            yield.requested = [&](int read, int) { return offset + read >= 2 * kChunk; };
            q.yield = &yield;
            int progress = 0;
            q.progress = [&](int n) { progress = n; };
            need(s.prefill_chunk(q), "yield a tensor read with a chunk in flight");
            check(yield.tokens == 2 * kChunk - offset && progress == yield.tokens, "yield reports all committed rows once");
            q = p;
            q.pos = offset + yield.tokens, q.tokens += q.pos, q.n_tokens -= (int) q.pos;
            need(s.prefill_chunk(q), "resume a yielded tensor read");
            compare();
        }
    }
    // A session can resume inside a grid chunk. The first and last pieces are then both short.
    q = p;
    q.n_tokens = 219;
    need(s.prefill_chunk(q), "partial first chunk");
    q.pos = q.n_tokens, q.tokens += q.n_tokens, q.n_tokens = p.n_tokens - q.n_tokens;
    need(s.prefill_chunk(q), "resume inside the grid");
    compare();
    q = p;
    int reached = 0;
    q.progress = [&](int n) { reached = n; };
    q.stop = [&] { return reached > 0; };
    need(s.prefill_chunk(q), "stop a read");
    check(reached == (ahead ? 2 : 1) * kChunk, "only the in-flight chunk drains after a stop");
    q = p;
    q.pos = reached, q.tokens += reached, q.n_tokens -= reached;
    need(s.prefill_chunk(q), "resume a read");
    compare();
}

enum class Cards { One, Split, Tensor };

// Re-saving a restored image can move its global cells. Compare every byte to a fresh capture,
// including the prefix retained across a rewind and the new cells written after it.
void repark(model::ModelSession& s, std::vector<core::ConversationKv> cells, int64_t at) {
    core::ConversationKvReuse reuse{std::move(cells), at, at, {}};
    auto compare = [&](int64_t n, int64_t keep) {
        std::vector<core::ConversationKv> full, saved;
        need(s.save_cells(full, n), "full park");
        const size_t peak = s.cells_capture_bytes(n, &reuse);
        check((peak != SIZE_MAX) == (keep > 0), "only valid cells get a reuse budget");
        size_t retained = SIZE_MAX;
        auto* old = reuse.kv.data();
        need(s.save_reusing_cells(saved, n, reuse, &retained), "incremental park");
        check(retained == s.cells_bytes(keep) && (!keep || saved.data() == old), "expected prefix moved");
        bool same = saved.size() == full.size();
        for (size_t i = 0; same && i < saved.size(); ++i)
            same = saved[i].k == full[i].k && saved[i].v == full[i].v && saved[i].cells == full[i].cells;
        check(same, "complete keys and values match a fresh capture");
        reuse = {std::move(saved), n, n, {}};
        if (keep) check(peak >= reuse.bytes(), "the retained allocation fits its estimate");
    };
    compare(at + 24, at);
    need(s.restore_cells(reuse.kv, at + 24), "restore before caller limit");
    reuse.unchanged_tokens = at - 5;
    compare(at + 24, at - 5);
    need(s.restore_cells(reuse.kv, at + 24), "restore before replacing a suffix");
    greedy(s, token_at(at), at + 17, 7);
    compare(at + 24, at + 17);
    need(s.restore_cells(reuse.kv, at + 24), "restore before shortening");
    compare(at - 5, at - 5);
    need(s.restore_cells(reuse.kv, at - 5), "restore before growing");
    compare(at + 24, at - 5);
    need(s.restore_cells(reuse.kv, at + 24), "restore before malformed metadata");
    reuse.kv[0].page_size = 2;
    compare(at + 24, 0);
    need(s.restore_cells(reuse.kv, at + 24), "restore before changing ownership");
    std::vector<core::ConversationKv> other;
    need(s.save_cells(other, at + 24), "independent save");
    other.swap(reuse.kv);
    compare(at + 24, 0);
}

void run(const std::string& pack, const char* kv, bool drafter, Cards cards, bool kv_host_vmm = false, bool wide = false,
         bool kv_auto = false) {
    const bool split = cards == Cards::Split;
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    constexpr int kContext = 8192, kPrompt = 6600;   // past a window layer's ring of 4128 cells: the prompt wraps it
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = kContext;
    const bool copy = cards == Cards::Tensor && std::strcmp(kv, "nvfp4") == 0;
    req.sessions = copy ? 2 : 1;
    req.kv = kv;
    req.kv_host_vmm = kv_host_vmm;
    req.kv_host_vmm_auto = kv_auto;
    req.draft = drafter;
    req.spec = drafter ? 16 : 0;
    if (cards != Cards::Tensor) req.prompt_cache_every = 2 * models::museglimmer::kChunk;
    if (cards != Cards::One) {
        req.gpus.mode = cards == Cards::Split ? program::GpuMode::Split : program::GpuMode::Tensor;
        if (cards == Cards::Split) req.gpus.given = {0.5, 0.5};
        for (int i = 0; i < 2; ++i) {
            model::GpuCards::Card c;
            c.device = c.index = i;
            c.label = "GPU " + std::to_string(i);
            size_t free = 0, total = 0;
            if (cudaSetDevice(i) != cudaSuccess || cudaMemGetInfo(&free, &total) != cudaSuccess) std::exit(1);
            c.free = free;
            req.gpus.cards.push_back(c);
        }
        if (cudaSetDevice(0) != cudaSuccess) std::exit(1);
    }
    model::Started started;
    need(a->start(req, started), "start");
    model::ModelSession& s = *started.sessions.front();
    need(s.prepare(), "prepare");
    if (wide) {
        check(s.max_lookup_window() == 64 && s.max_window() == 16 && s.full_series_only(),
              "the split widens lookup alone and needs a full series to bypass the policy");
        for (int pos = 0; pos < 1024; pos += 16) {
            const int limit = s.window_limit(pos);
            need(s.kv_back(pos + 16), "back one block on both cards");
            check(s.window_limit(pos) == limit, "backing the neural block preserves the lookup limit");
        }
    }
    need(s.kv_back(kContext), "kv_back");
    const std::string at_kv = std::string(" (--kv ") + kv +
                              (kv_auto ? " --kv-resident auto)" : kv_host_vmm ? " --kv-resident host)" : ")");
    check(cards == Cards::Tensor || s.prompt_checkpoint_rows() == (split ? 0 : req.prompt_cache_every),
          "periodic prompt checkpoints follow the requested interval only on a single card" + at_kv);
    std::vector<int32_t> prompt(kPrompt);
    for (int i = 0; i < kPrompt; ++i) prompt[(size_t) i] = token_at(i);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = kPrompt - 1;
    p.total_tokens = kPrompt - 1;
    need(s.prefill_chunk(p), "prefill");
    if (cards != Cards::One) pipelined_read(s, p, static_cast<const models::museglimmer::MuseGlimmerModel&>(*started.model));
    const std::vector<int32_t> lead = greedy(s, prompt.back(), kPrompt - 1, 8);
    const int64_t at = kPrompt - 1 + 8;
    int32_t ids[32] = {};
    float conf[32] = {};
    int nd = 0;
    if (drafter) {
        need(s.draft_begin(lead.back(), at, 15), "draft_begin");
        need(s.draft_end(ids, conf, 15, nd, {}), "draft_end");
        check(nd == 15, "the drafter offers 15 drafts past the ring wrap" + at_kv);
    }
    const std::vector<uint8_t> state = save(s, at);
    check(state.size() == s.running_bytes(), "the saved state of the wrapped rings is running_bytes() long" + at_kv);
    // the same number of bytes in another order over other cards: the disk tier tells the files apart by these words
    std::string layout;
    check(s.disk_identity_extra(layout) && (layout == "rings cut") == (cards == Cards::One) && (layout == "rings halves") == (cards == Cards::Tensor),
          "the disk tier's words name how the cards hold the rings: \"" + layout + "\"" + at_kv);
    auto check_plain = [&](int32_t anchor, int64_t pos, const char* label) {
        int32_t tokens[16] = {anchor}, picks[16] = {};
        std::copy_n(ids, nd, tokens + 1);
        int accepted = -1;
        model::DecodeRequest r;
        r.tokens = tokens, r.n_tokens = nd + 1, r.pos = pos;
        r.tree_accepted = &accepted, r.row_tokens = picks;
        need(s.decode_window(r), "decode the previous offer");
        check(accepted == -1, std::string(label) + at_kv);
    };
    if (drafter) {
        check(restore(s, state, at), "restore with an outstanding offer" + at_kv);
        check_plain(lead.back(), at, "restoring a prompt invalidates the previously offered tree");
        check(restore(s, state, at), "restore after testing the previous offer" + at_kv);
    }
    if (wide && s.max_lookup_window() == 64) split_lookup(s, at, state, started.model->desc().n_vocab);
    const std::vector<int32_t> first = greedy(s, lead.back(), at, 24);
    check(restore(s, state, at), "the wrapped state goes back" + at_kv);
    check(save(s, at) == state, "saved again it has the same bytes" + at_kv);
    check(greedy(s, lead.back(), at, 24) == first, "the same greedy tokens after restoring the wrapped rings" + at_kv);
    // the 13 global layers' cells parked and put back: their bytes are the format's cells, and the tokens do not change
    std::vector<core::ConversationKv> cells;
    need(s.save_cells(cells, at), "save_cells");
    const std::string name = kv;
    const size_t cell = name == "nvfp4" ? 144 : name == "int8" ? 272 : name == "fp8" ? 256 : 512;
    check(cells.size() == 13 && cells[0].k.size() == (size_t) at * cell && cells[0].v.size() == (size_t) at * cell,
          "a parked conversation holds " + std::to_string(cell) + " bytes a position and layer" + at_kv);
    check(s.copies_cells() == copy, "only multi-session tensor NVFP4 copies checkpoints" + at_kv);
    if (copy) {
        model::ModelSession& dst = *started.sessions[1];
        need(dst.prepare(), "prepare second session");
        check(!s.can_copy_cells_from(s, at) && !dst.can_copy_cells_from(s, -1) &&
              !dst.can_copy_cells_from(s, at + 25) && !s.can_copy_cells_from(dst, at),
              "reject self, invalid positions and unfilled sources");
        need(dst.copy_cells_from(s, at), "copy both rank prefixes");
        check(restore(dst, state, at), "restore copied checkpoint rings");
        std::vector<int32_t> history(prompt);
        history.insert(history.end(), lead.begin(), lead.end() - 1);
        need(dst.set_history(history.data(), at), "restore copied checkpoint history");
        std::vector<core::ConversationKv> other;
        need(dst.save_cells(other, at), "save copied cells");
        check(other.size() == cells.size() && std::equal(cells.begin(), cells.end(), other.begin(),
              [](const auto& x, const auto& y) { return x.k == y.k && x.v == y.v; }), "both tensor halves copy byte for byte");
        check(greedy(dst, lead.back(), at, 24) == first, "another slot resumes the same greedy tokens");
        if (drafter && s.max_lookup_window() == 64) {
            need(s.round_begin(2), "start a paired round");
            model::ModelSession* slots[] = {&s, &dst};
            model::DecodeRequest requests[2];
            kernels::SamplerParams sp[2];
            int32_t tokens[2][32], picks[2][32];
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 32; ++j) tokens[i][j] = token_at(at + 24 + j + 37 * i);
                sp[i].seed = i == 0 ? 7 : 41;
                sp[i].temperature = 1.f;
                sp[i].top_p = 0.95f;
                sp[i].top_k = 64;
                auto& r = requests[i];
                r.tokens = tokens[i];
                r.row_tokens = picks[i];
                r.pos = at + 24;
                r.sampling = &sp[i];
                r.n_tokens = 32;
            }
            check(s.sampled_series_rows(sp[0]) == 32, "two slots can each verify 32 rows");
            need(s.decode_batch(slots, requests, 2), "paired series batch");
            std::vector<float> logits[2];
            std::vector<float> lp(32 * kernels::kLogprobStride);
            for (int i = 0; i < 2; ++i) {
                logits[i].resize((size_t) started.model->desc().n_vocab);
                need(slots[i]->copy_logits(31, logits[i].data()), "copy the last row of each half");
                need(slots[i]->row_logprobs(0, 32, picks[i], 1, lp.data()), "logprobs for a paired window");
                int32_t same = -1;
                need(slots[i]->resample_row(31, nullptr, nullptr, same), "redraw the last row");
                check(same == picks[i][31], "the slot keeps its own seed and head");
            }
            check(logits[0] != logits[1], "the two verification heads are disjoint");
            need(s.round_begin(3), "check higher concurrency");
            check(!s.sampled_series_rows(sp[0]), "three slots keep neural widths");
            need(s.round_begin(1), "leave paired round");
        }
        dst.kv_trim(0);
        check(!s.can_copy_cells_from(dst, at), "a trimmed source cannot supply cells");
    }
    need(s.restore_cells(cells, at), "restore_cells");
    std::vector<core::ConversationKv> again;
    need(s.save_cells(again, at), "save_cells after restore");
    bool same = again.size() == cells.size();
    for (size_t i = 0; same && i < cells.size(); ++i)
        same = again[i].k == cells[i].k && again[i].v == cells[i].v;
    check(same, "the parked cells save to the same bytes after a restore" + at_kv);
    const bool reusable = cards == Cards::Tensor && name == "nvfp4";

    if (reusable) {
        const auto matches = [&] {
            return again.size() == cells.size() && std::equal(cells.begin(), cells.end(), again.begin(),
                [](const auto& a, const auto& b) { return a.k == b.k && a.v == b.v && a.cells == b.cells; });
        };
        core::ConversationKvReuse reuse{std::move(again), at, at, {}};
        size_t used = 0;
        need(s.save_reusing_cells(again, at, reuse, &used), "retain every position");
        check(used == s.cells_bytes(at) && matches(), "all restored bytes retained");
        // Poison the rewritten suffix, including an odd partial slab.
        reuse.kv = std::move(again);
        reuse.unchanged_tokens = at - 2051;
        for (auto& k : reuse.kv)
            for (auto* buf : {&k.k, &k.v}) {
                buf->resize((size_t) reuse.unchanged_tokens * cell);
                buf->resize((size_t) at * cell, 0xff);
            }
        need(s.save_reusing_cells(again, at, reuse, &used), "rewrite suffix");
        check(used == s.cells_bytes(at - 2051) && matches(), "only the unchanged prefix retained");
        reuse.kv = std::move(again);
        need(s.save_reusing_cells(again, at - 3000, reuse, &used), "shrink snapshot");
        check(used == s.cells_bytes(at - 3000), "retained bytes limited to the shorter image");
        reuse = {std::move(again), at - 3000, at - 3000, {}};
        const size_t peak = s.cells_capture_bytes(at, &reuse);
        need(s.save_reusing_cells(again, at, reuse, &used), "grow snapshot");
        check(peak != SIZE_MAX && peak >= s.cells_bytes(at) && used == s.cells_bytes(at - 3000) && matches(),
              "append after a shorter capture preserves every cell");
        reuse = {std::move(again), at, at, {}};
        reuse.kv.front().head_dim++;
        check(s.cells_capture_bytes(at, &reuse) == SIZE_MAX, "reject incompatible buffer before admission");
        need(s.save_reusing_cells(again, at, reuse, &used), "fresh capture on metadata mismatch");
        check(!used && matches(), "incompatible layout falls back to fresh cells");
    }
    check(restore(s, state, at) && greedy(s, lead.back(), at, 24) == first,
          "the same greedy tokens after parking and restoring the global cells" + at_kv);
    const bool host_reuse = !split && kv_host_vmm && !kv_auto && name == "int8";
    check(s.reuses_restored_cells() == (reusable || host_reuse), "tensor NVFP4 or explicit single-card host INT8 returns the restored buffers" + at_kv);
    if (kv_auto) {
        core::ConversationKvReuse reuse{std::move(cells), at, at, {}};
        check(s.cells_capture_bytes(at + 24, &reuse) == SIZE_MAX, "auto keeps full captures" + at_kv);
    }
    if (host_reuse) {
        repark(s, std::move(cells), at);
        // The edit above rewrote the final rows. Continue from the original prompt again.
        check(restore(s, state, at) && greedy(s, lead.back(), at, 24) == first, "restore after re-parking");
    }
    // within 12 positions of the context end: fewer than a drafter block remain
    const int64_t next = at + 24, end = kContext - 12;
    std::vector<int32_t> more((size_t) (end - next));
    for (size_t i = 0; i < more.size(); ++i) more[i] = token_at(next + (int64_t) i);
    model::PrefillRequest q;
    q.tokens = more.data();
    q.n_tokens = (int) more.size();
    q.pos = next;
    q.total_tokens = (int) more.size();
    need(s.prefill_chunk(q), "prefill to the end");
    if (drafter) {
        nd = -1;
        need(s.draft_begin(prompt[0], end, 15), "draft_begin near the end");
        need(s.draft_end(ids, conf, 15, nd, {}), "draft_end near the end");
        check(nd == 0, "12 positions from the context end the drafter offers nothing" + at_kv);
    }
    const std::vector<int32_t> last = greedy(s, prompt[0], end, 4);
    check(last.size() == 4 && last[0] >= 0, "the last positions still decode" + at_kv);
    if (drafter) {
        // The picture also replaces global cells. Run it after all checkpoint comparisons.
        const auto& g = static_cast<const models::museglimmer::MuseGlimmerModel&>(*started.model).geo();
        need(s.draft_begin(prompt[0], end - 16, 15), "draft before picture replacement");
        need(s.draft_end(ids, conf, 15, nd, {}), "finish before picture replacement");
        check(nd == 15, "text before picture replacement can draft" + at_kv);
        std::vector<float> picture((size_t) g.n_embd, 0.125f);
        need(s.prefill_embeddings(picture.data(), 1, end - 17, {}, {}), "rewind over text with a picture");
        check_plain(prompt[0], end - 16, "a picture invalidates the previously offered tree");
    }
    // Capture a one-row window at the start of the context, then replay it after the ring wraps.
    // Dropping the slot's backing clears its graphs, so the second read has a fresh window at the same position.
    const auto tail = [&] {
        need(s.prefill_chunk(p), "prefill for graph replay");
        std::vector<float> logits((size_t) started.model->desc().n_vocab);
        model::DecodeRequest r;
        r.tokens = &prompt.back(), r.n_tokens = 1, r.pos = kPrompt - 1, r.logits = logits.data();
        need(s.decode_window(r), "graph replay");
        return logits;
    };
    s.kv_trim(0);
    greedy(s, prompt[0], 0, 3);
    const auto replay = tail();
    s.kv_trim(0);
    const auto fresh = tail();
    check(std::memcmp(replay.data(), fresh.data(), fresh.size() * sizeof(float)) == 0,
          "a short-context graph gives the same logits after the ring wraps as a fresh window" + at_kv);
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    std::string pack;
    const bool wide = argc > 2 && std::string(argv[2]) == "--split-lookup";
    Cards cards = wide ? Cards::Split : Cards::One;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--split") == 0 || std::strcmp(argv[i], "--split-lookup") == 0) cards = Cards::Split;
        else if (std::strcmp(argv[i], "--tensor") == 0) cards = Cards::Tensor;
        else if (pack.empty()) pack = argv[i];
    }
    if (pack.empty() && env) pack = env;
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    if (cards != Cards::One && devices < 2) {
        std::printf("skip: %s needs two CUDA devices (found %d)\n", cards == Cards::Split ? "--split" : "--tensor", devices);
        return 77;
    }
    program::CommonOptions o;
    o.model = pack;
    const bool drafter = models::museglimmer::make_adapter()->planned_spec(o) > 0;
    if (!drafter) std::printf("note: %s carries no drafter; its checks are left out\n", pack.c_str());
    for (const char* kv : {"int8", "fp16", "nvfp4"}) run(pack, kv, drafter, cards, false, wide);
    if (cards != Cards::One) run(pack, "fp8", drafter, cards, false, wide);
    if (cards == Cards::Split && drafter) run(pack, "int8", false, cards);
    if (wide && core::vmm::host_granularity() > 0) run(pack, "int8", drafter, cards, true, true);
    if (cards == Cards::One && core::vmm::host_granularity() > 0) {
        for (const char* kv : {"int8", "fp16", "nvfp4"}) run(pack, kv, drafter, cards, true);
        run(pack, "int8", drafter, cards, true, false, /*kv_auto=*/true);
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
