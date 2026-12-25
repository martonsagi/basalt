// src/models/mistral5/head_policy.hpp - which output logits a decode window needs.
#pragma once

#include "basalt/kernels/sampler.hpp"

#include <cmath>

namespace basalt::models::mistral5 {

constexpr float kVheadDepth = 7.0f;

struct HeadPlan {
    bool greedy = false;  // only the best token ID is needed
    bool narrow = false;  // the top 64 contain every possible pick
    bool depth = false;   // the sampler can only keep scores within kVheadDepth of the best
};

inline HeadPlan plan_head(const kernels::SamplerParams* p, bool picks_only, bool biased, bool history) {
    if (!picks_only || biased) return {};
    if (!p) return {!history, !history, false};
    if (p->logit_bias || p->allow_mask || p->top_ids) return {};
    if (p->penalty_last_n && (p->penalty_repeat != 1.f || p->penalty_freq != 0.f || p->penalty_present != 0.f))
        return {};

    const bool greedy = !history && (p->greedy || p->temperature <= 0.f) && p->think_temperature <= 0.f;
    const bool narrow = greedy || (p->top_k > 0 && p->top_k <= kernels::kSamplerNarrowMax);
    // The sampler applies min_p before temperature. The logit gap at the cut is -log(min_p).
    const bool depth = p->top_k <= 0 && p->top_p == 1.f && p->min_keep <= 1 && p->min_p <= 1.f &&
                       p->min_p >= std::exp(-kVheadDepth) && p->tfs_z <= 0.f &&
                       (p->typical_p <= 0.f || p->typical_p >= 1.f) && p->top_a <= 0.f &&
                       p->xtc_prob <= 0.f && p->smooth_factor <= 0.f && p->dyna_low == p->dyna_high;
    return {greedy, narrow, depth};
}

}  // namespace basalt::models::mistral5
