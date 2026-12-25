// Check which samplers can safely omit the low end of the vocabulary.
#include "models/mistral5/head_policy.hpp"

#include <cstdio>
#include <initializer_list>

#define CHECK(c) do { if (!(c)) { std::printf("FAIL %d: %s\n", __LINE__, #c); return 1; } } while (0)

int main() {
    using namespace basalt::models::mistral5;
    using basalt::kernels::SamplerParams;
    auto plan = [](const SamplerParams& p) { return plan_head(&p, true, false, false); };
    auto full = [](HeadPlan h) { return !h.greedy && !h.narrow && !h.depth; };
    CHECK(plan_head(nullptr, true, false, false).greedy);
    CHECK(full(plan_head(nullptr, true, false, true)));
    SamplerParams p;
    p.top_k = 0;
    p.top_p = 1.f;
    p.min_p = 0.005f;
    CHECK(plan(p).depth && !plan(p).narrow);
    CHECK(full(plan_head(&p, false, false, false)));
    CHECK(full(plan_head(&p, true, true, false)));
    p.min_p = std::exp(-kVheadDepth);
    CHECK(plan(p).depth);
    p.min_p = std::nextafter(p.min_p, 0.f);
    CHECK(full(plan(p)));
    p.min_p = 0.005f;
    p.top_k = 64;
    CHECK(plan(p).narrow && !plan(p).depth);
    p.top_k = 65;
    CHECK(full(plan(p)));
    p.temperature = 0.f;
    CHECK(plan(p).greedy && plan(p).narrow);
    p.think_temperature = 1.f;
    CHECK(full(plan(p)));
    p.top_k = 0;
    CHECK(plan(p).depth && !plan(p).greedy);
    p.temperature = 1.f;
    p.penalty_last_n = 16;
    CHECK(plan(p).depth);
    auto q = p;
    q.min_keep = 2;
    CHECK(full(plan(q)));
    q = p;
    q.dyna_high = 1.f;
    CHECK(full(plan(q)));
    q = p;
    q.top_p = 0.99f;
    CHECK(full(plan(q)));
    for (auto item : {&SamplerParams::penalty_repeat, &SamplerParams::penalty_freq, &SamplerParams::penalty_present,
                      &SamplerParams::top_a, &SamplerParams::typical_p, &SamplerParams::tfs_z, &SamplerParams::xtc_prob,
                      &SamplerParams::smooth_factor}) {
        q = p;
        q.*item = 0.5f;
        CHECK(full(plan(q)));
    }
    uint32_t mask = 1;
    q = p;
    q.allow_mask = &mask;
    CHECK(full(plan(q)));
    q = p;
    q.logit_bias = &p.temperature;
    CHECK(full(plan(q)));
    int id = 0;
    q = p;
    q.top_ids = &id;
    CHECK(full(plan(q)));
    return 0;
}
