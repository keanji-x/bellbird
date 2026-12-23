#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

// Deterministic static-lifetime arena memory planner (zero Vulkan header dependency).
// Reusable across static compute graphs to alias buffers with disjoint [birth, death] intervals.

struct VkArenaAllocReq {
    const char* name = "";
    uint64_t size = 0;
    uint64_t align = 1;
    uint32_t birth = 0;
    uint32_t death = 0;
};

struct VkArenaSlot {
    uint64_t offset = 0;
    uint64_t size = 0;
};

struct VkArenaPlan {
    uint64_t total_bytes = 0;
    std::vector<VkArenaSlot> slots;
};

inline bool vk_align_up_u64(uint64_t value, uint64_t align, uint64_t* out) noexcept {
    if (align == 0u || !out) return false;
    const uint64_t rem = value % align;
    if (rem == 0u) {
        *out = value;
        return true;
    }
    const uint64_t pad = align - rem;
    if (value > std::numeric_limits<uint64_t>::max() - pad) return false;
    *out = value + pad;
    return true;
}

inline bool vk_lifetimes_overlap(const VkArenaAllocReq& a, const VkArenaAllocReq& b) noexcept {
    return a.birth <= b.death && b.birth <= a.death;
}

inline bool verify_arena_plan(
    const std::vector<VkArenaAllocReq>& reqs,
    const VkArenaPlan& plan,
    uint64_t min_align,
    std::string* err = nullptr
) {
    auto fail = [err](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    if (min_align == 0u) return fail("min_align must be > 0");
    if (plan.slots.size() != reqs.size()) {
        return fail("arena plan slot count does not match request count");
    }
    for (size_t i = 0; i < reqs.size(); ++i) {
        const auto& r = reqs[i];
        const auto& s = plan.slots[i];
        const std::string label = r.name ? r.name : ("#" + std::to_string(i));
        if (r.size == 0u) return fail("request '" + label + "' has zero size");
        if (r.align == 0u) return fail("request '" + label + "' has zero alignment");
        if (r.birth > r.death) return fail("request '" + label + "' has birth > death");
        if (s.size != r.size) return fail("slot '" + label + "' size does not match request size");
        const uint64_t eff_align = std::max(r.align, min_align);
        if ((s.offset % eff_align) != 0u) {
            return fail("slot '" + label + "' offset is not aligned to " + std::to_string(eff_align));
        }
        if (s.offset > plan.total_bytes || s.size > plan.total_bytes - s.offset) {
            return fail("slot '" + label + "' exceeds arena total_bytes");
        }
    }
    for (size_t i = 0; i < reqs.size(); ++i) {
        const uint64_t a_start = plan.slots[i].offset;
        const uint64_t a_end = a_start + plan.slots[i].size;
        for (size_t j = i + 1; j < reqs.size(); ++j) {
            if (!vk_lifetimes_overlap(reqs[i], reqs[j])) continue;
            const uint64_t b_start = plan.slots[j].offset;
            const uint64_t b_end = b_start + plan.slots[j].size;
            const bool disjoint = (a_end <= b_start) || (b_end <= a_start);
            if (!disjoint) {
                const std::string la = reqs[i].name ? reqs[i].name : ("#" + std::to_string(i));
                const std::string lb = reqs[j].name ? reqs[j].name : ("#" + std::to_string(j));
                return fail("overlapping arena slots with overlapping lifetimes: '" + la + "' and '" + lb + "'");
            }
        }
    }
    if (err) err->clear();
    return true;
}

inline bool plan_static_arena(
    const std::vector<VkArenaAllocReq>& reqs,
    uint64_t min_align,
    VkArenaPlan* out,
    std::string* err = nullptr
) {
    auto fail = [err](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    if (!out) return fail("arena output pointer is null");
    if (min_align == 0u) return fail("min_align must be > 0");
    for (size_t i = 0; i < reqs.size(); ++i) {
        const auto& r = reqs[i];
        const std::string label = r.name ? r.name : ("#" + std::to_string(i));
        if (r.size == 0u) return fail("request '" + label + "' has zero size");
        if (r.align == 0u) return fail("request '" + label + "' has zero alignment");
        if (r.birth > r.death) return fail("request '" + label + "' has birth > death");
    }

    VkArenaPlan plan;
    plan.slots.resize(reqs.size());
    if (reqs.empty()) {
        *out = std::move(plan);
        if (err) err->clear();
        return true;
    }

    std::vector<size_t> order(reqs.size());
    for (size_t i = 0; i < reqs.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (reqs[a].size != reqs[b].size) return reqs[a].size > reqs[b].size;
        if (reqs[a].birth != reqs[b].birth) return reqs[a].birth < reqs[b].birth;
        return a < b;
    });

    struct Placed {
        uint64_t start;
        uint64_t end;
        size_t req_idx;
    };
    std::vector<Placed> placed;
    placed.reserve(reqs.size());
    std::vector<std::pair<uint64_t, uint64_t>> conflicts;
    conflicts.reserve(reqs.size());

    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    for (size_t idx : order) {
        const auto& req = reqs[idx];
        const std::string label = req.name ? req.name : ("#" + std::to_string(idx));
        const uint64_t eff_align = std::max(req.align, min_align);

        conflicts.clear();
        for (const auto& p : placed) {
            if (vk_lifetimes_overlap(req, reqs[p.req_idx])) {
                conflicts.emplace_back(p.start, p.end);
            }
        }
        std::sort(conflicts.begin(), conflicts.end());

        uint64_t candidate = 0;
        if (!vk_align_up_u64(0u, eff_align, &candidate)) {
            return fail("alignment overflow for '" + label + "'");
        }
        for (const auto& iv : conflicts) {
            if (candidate > kMaxU64 - req.size) {
                return fail("arena offset overflow for '" + label + "'");
            }
            const uint64_t cand_end = candidate + req.size;
            if (cand_end <= iv.first) break;
            if (iv.second > candidate) {
                if (!vk_align_up_u64(iv.second, eff_align, &candidate)) {
                    return fail("arena alignment overflow for '" + label + "'");
                }
            }
        }
        if (candidate > kMaxU64 - req.size) {
            return fail("arena total size overflow for '" + label + "'");
        }
        const uint64_t end = candidate + req.size;
        plan.slots[idx] = {candidate, req.size};
        placed.push_back({candidate, end, idx});
        plan.total_bytes = std::max(plan.total_bytes, end);
    }

    std::string verify_err;
    if (!verify_arena_plan(reqs, plan, min_align, &verify_err)) {
        return fail("internal arena verification failed: " + verify_err);
    }
    *out = std::move(plan);
    if (err) err->clear();
    return true;
}
