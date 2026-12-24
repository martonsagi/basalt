// Sample two independent draft trees and replay their accepted paths one row at a time.
// The twin sessions check all logits and both kinds of cached state, including a ring wrap.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/model.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace basalt;

namespace {

void need(const model::Result& r) {
    if (!r.ok()) {
        std::printf("failed: %s\n", r.message.c_str());
        std::exit(1);
    }
}

std::vector<uint8_t> rings(model::ModelSession& s, int64_t pos) {
    core::RunningState rs;
    need(s.running_state(pos, true, rs));
    std::vector<uint8_t> bytes(rs.bytes());
    std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
    std::string err;
    if (!core::running_copy_out(rs, bytes.data(), err)) {
        std::printf("copy out: %s\n", err.c_str());
        std::exit(1);
    }
    return bytes;
}

bool same_state(model::ModelSession& a, model::ModelSession& b, int64_t pos) {
    std::vector<core::ConversationKv> x, y;
    need(a.save_cells(x, pos));
    need(b.save_cells(y, pos));
    return x.size() == y.size() && std::equal(x.begin(), x.end(), y.begin(), [](const auto& u, const auto& v) {
        return u.k == v.k && u.v == v.v;
    }) && rings(a, pos) == rings(b, pos);
}

}  // namespace

int main(int argc, char** argv) {
    const char* pack = argc > 1 ? argv[1] : std::getenv("BASALT_MUSEGLIMMER_PACK");
    int devices = 0;
    if (!pack || !*pack || cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) return 77;
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 8192;
    req.sessions = 4;
    req.kv = "nvfp4";
    req.draft = true;
    req.spec = 16;
    req.gpus.mode = program::GpuMode::Tensor;
    for (int i = 0; i < 2; ++i) {
        model::GpuCards::Card card;
        card.index = card.device = i;
        card.label = "GPU " + std::to_string(i);
        size_t total = 0;
        if (cudaSetDevice(i) != cudaSuccess || cudaMemGetInfo(&card.free, &total) != cudaSuccess) return 77;
        req.gpus.cards.push_back(card);
    }
    cudaSetDevice(0);
    const auto adapter = models::museglimmer::make_adapter();
    model::Started model;
    need(adapter->start(req, model));
    model::ModelSession* s[4];
    for (int i = 0; i < 4; ++i) {
        s[i] = model.sessions[i].get();
        need(s[i]->prepare());
    }
    if (s[0]->info_words().find("paired_trees=on") == std::string::npos) return 77;
    int64_t pos[2] = {};
    int32_t next[2] = {};
    kernels::SamplerParams sp[2];
    const auto init = [&](int i, int n, int offset) {
        std::vector<int32_t> tokens(n);
        for (int j = 0; j < n; ++j) tokens[j] = 1000 + ((j * 7919 + offset) % 100000);
        sp[i].temperature = 1.f;
        sp[i].top_p = .95f;
        sp[i].top_k = 64;
        sp[i].seed = i ? 41 : 7;
        sp[i].counter = 0;
        int32_t twin = -1;
        for (int z : {i, i + 2}) {
            need(s[z]->kv_back(n + 16));
            model::PrefillRequest pre;
            pre.tokens = tokens.data();
            pre.n_tokens = pre.total_tokens = n - 1;
            need(s[z]->prefill_chunk(pre));
            model::DecodeRequest r;
            r.tokens = &tokens.back();
            r.pos = n - 1;
            r.n_tokens = 1;
            r.next_token = z == i ? next + i : &twin;
            r.sampling = sp + i;
            r.allow_paired_tree = true;
            need(s[z]->decode_window(r));
        }
        if (next[i] != twin) std::exit(1);
        pos[i] = n;
        sp[i].counter = 1;
    };
    init(0, 4032, 1);
    init(1, 2016, 122);
    const int vocab = model.model->desc().n_vocab;
    std::vector<float> logits(vocab), ref(vocab);
    int checked = 0, roots = 0, divergent = 0, snapshots = 0;
    for (int step = 0; step < 80; ++step) {
        if (step == 38) {
            for (int z : {1, 3}) s[z]->kv_trim(0);
            init(1, 4080, 900);
        }
        const int first = step % 2;
        model::ModelSession* slots[] = {s[first], s[1 - first]};
        need(slots[0]->round_begin(2));
        int32_t anchors[] = {next[first], next[1 - first]};
        int64_t start[] = {pos[first], pos[1 - first]};
        int want[] = {15, 15};
        need(slots[0]->draft_batch(slots, anchors, start, want, 2));
        model::DecodeRequest rq[2];
        int32_t win[2][16] = {}, out[2][16] = {};
        int acc[2] = {-1, -1};
        for (int k = 0; k < 2; ++k) {
            const int i = k ^ first;
            float conf[16];
            int n = 0;
            win[k][0] = next[i];
            need(slots[k]->draft_end(win[k] + 1, conf, 15, n, {}));
            if (n != 15) return 1;
            auto& r = rq[k];
            r.pos = pos[i];
            r.tokens = win[k];
            r.n_tokens = step < 2 ? (step ? 16 : 8) : 8 + ((step * 5 + 3 * k) % 9);
            r.row_tokens = out[k];
            r.tree_accepted = &acc[k];
            r.drawn_drafts = true;
            r.sampling = sp + i;
            if (slots[k]->paired_tree_rows(r, 8)) return 1;
            r.allow_paired_tree = true;
            if (slots[k]->paired_tree_rows(r, 8) < r.n_tokens) return 1;
        }
        need(slots[0]->decode_batch(slots, rq, 2));
        for (int k = 0; k < 2; ++k) {
            const int i = k ^ first;
            if (acc[k] < 0 || acc[k] >= rq[k].n_tokens) return 1;
            int len = acc[k] + 1;
            roots += len == 1;
            for (int j = 0; j < len; ++j) {
                int32_t tok = j ? out[k][j - 1] : win[k][0], pick = -1;
                divergent += tok != win[k][j];
                model::DecodeRequest r;
                r.pos = pos[i] + j;
                r.tokens = &tok;
                r.n_tokens = 1;
                r.next_token = &pick;
                auto sample = sp[i];
                sample.counter += j;
                r.sampling = &sample;
                need(s[i + 2]->decode_window(r));
                need(s[i + 2]->copy_logits(0, ref.data()));
                need(s[i]->copy_logits(j, logits.data()));
                if (pick != out[k][j] || std::memcmp(logits.data(), ref.data(), vocab * sizeof(float))) {
                    std::printf("mismatch at step %d slot %d row %d\n", step, i, j);
                    return 1;
                }
                ++checked;
            }
            if (step == 20 || step == 60) len = 1;   // rewind a partially consumed path
            pos[i] += len;
            sp[i].counter += len;
            next[i] = out[k][len - 1];
            if (step % 10 == 0 || step == 37 || step == 38 || step == 79) {
                if (!same_state(*s[i], *s[i + 2], pos[i])) return 1;
                ++snapshots;
            }
        }
    }
    std::printf("160 trees, %d root only, %d divergent rows, %d matched logit vectors, %d KV snapshots\n",
                roots, divergent, checked, snapshots);
    return !(roots && divergent && pos[0] > 4096);
}
