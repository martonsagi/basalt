// Check the cache layout used for allocation, dry runs and position growth without opening a device.
#include "models/mistral5/model.hpp"

#include <cstdio>

using namespace basalt::models::mistral5;

#define CHECK(c) do { if (!(c)) { std::printf("FAIL %d: %s\n", __LINE__, #c); return 1; } } while (0)

int main() {
    Geometry g;
    g.n_embd = 2048;
    g.n_ff = 4096;
    g.n_vocab = 131072;
    g.n_expert = 256;
    g.n_used = 8;
    g.n_ff_exp = g.n_latent = 1024;
    g.n_moe = 2;
    g.blocks = {{0, Kind::Gdp, 0}, {1, Kind::Sdsa, 1}};
    CHECK(cache_format("nvfp4") == KvFmt::Nvfp4);
    CHECK(cache_format("fp8") == KvFmt::Fp8);
    CHECK(cache_format("int8") == KvFmt::Int8);
    constexpr auto align = [](uint64_t n) { return (n + 15) / 16 * 16; };
    for (KvFmt kv : {KvFmt::Int8, KvFmt::Fp8, KvFmt::Nvfp4}) {
        for (bool tensor : {false, true}) {
            const KvFmt draft = tensor || kv != KvFmt::Nvfp4 ? KvFmt::Bf16 : kv;
            CHECK(draft_format(kv, tensor) == draft);
            for (bool mtp : {false, true}) {
                const auto cells = cell_sizes(g, kv, mtp, tensor);
                CHECK(cells.size() == (mtp ? 4 : 2));
                CHECK(cells[0] == kv_row_bytes(kv) && cells[1] == kIdxRowBytes);
                if (mtp) CHECK(cells[2] == kv_row_bytes(draft) && cells[3] == kIdxRowBytes);
                uint64_t stride = align(kv_row_bytes(kv)) + align(kIdxRowBytes);
                if (mtp) stride += align(kv_row_bytes(draft)) + align(kIdxRowBytes);
                CHECK(cell_bytes(g, kv, mtp, tensor) == stride);
                for (int slots : {1, 4}) {
                    basalt::model::LoadRequest req;
                    req.sessions = slots;
                    req.gpus.mode = tensor ? basalt::program::GpuMode::Tensor : basalt::program::GpuMode::Peer;
                    constexpr int64_t ctx = 2 * kDefaultContext;
                    const auto sz = size_start(g, kv, mtp, mtp ? kMaxDrafts : 0, ctx, req);
                    CHECK(sz.cells == stride * ctx + (uint64_t) slots * (4ull << 20));
                    CHECK(sz.slots == slots);
                    if (!tensor) continue;
                    Geometry local = g;
                    local.n_head /= 2;
                    local.gdp.heads /= 2;
                    local.n_ff /= 2;
                    const auto t = size_tensor(local, sz, kv, mtp, false, ctx, req);
                    CHECK(t.pool == sz.cells + tp_slot_bytes(local, mtp, sz.verify_rows) * slots);
                    CHECK(t.lendable == stride * (ctx - kDefaultContext));
                    CHECK(t.workspace[0] > 0 && t.workspace[1] > 0);
                    req.expert_cache = 16;
                    const auto fixed = size_tensor(local, sz, kv, mtp, false, ctx, req);
                    CHECK(fixed.lendable == 0 && fixed.pool == t.pool);
                }
            }
        }
    }
    using Mode = basalt::program::GpuMode;
    for (Mode mode : {Mode::One, Mode::Peer, Mode::Tensor}) {
        for (int slots : {1, 2, 4, 8}) {
            basalt::model::LoadRequest req;
            req.sessions = slots;
            req.gpus.mode = mode;
            req.gpus.cards.resize(mode == Mode::One ? 1 : 2);
            for (KvFmt kv : {KvFmt::Int8, KvFmt::Fp8, KvFmt::Nvfp4}) {
                for (int drafts = 0; drafts <= kMaxDrafts; ++drafts) {
                    const bool solo = slots == 1 && mode != Mode::Peer && drafts == kMaxDrafts;
                    const bool eligible = mode != Mode::One && kv == KvFmt::Nvfp4 && drafts == kMaxDrafts;
                    CHECK(series_supported(kv, drafts, req) == eligible);
                    for (bool on : {false, true}) {
                        req.series_draft = on;
                        const auto z = size_start(g, kv, drafts > 0, drafts, kDefaultContext, req);
                        CHECK(z.verify_rows == ((solo || (on && eligible)) ? kSoloRows : kRows));
                        CHECK(slots == 1 ? z.batch_rows == 0 : z.batch_rows >= z.verify_rows);
                    }
                }
            }
        }
    }
    basalt::model::LoadRequest many;
    many.gpus.cards.resize(3);
    many.gpus.mode = Mode::Peer;
    CHECK(!series_supported(KvFmt::Nvfp4, kMaxDrafts, many));
    return 0;
}
