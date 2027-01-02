#ifndef V41_STREAM_POLICY_H
#define V41_STREAM_POLICY_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Opt-in build profile for constrained AMD UMA deployments. Zero leaves
 * residency sizing and eviction unchanged. Never raise a planner limit. */
#ifndef V41_UMA_SLOTS
#define V41_UMA_SLOTS 0
#endif
#if V41_UMA_SLOTS < 0 || V41_UMA_SLOTS == 1 || V41_UMA_SLOTS > 65535
#error "V41_UMA_SLOTS must be 0 or 2..65535"
#endif
static inline long long v41_slot_limit(long long fit, int ceiling) {
    return ceiling > 0 && fit > ceiling ? ceiling : fit;
}

/* Rank only eligible victims. Keep the actual reservation clock untouched.
 * Four reuses buy at most four times the layer count in ticks. */
static inline uint64_t v41_rank(uint64_t used, unsigned hits, unsigned layers) {
    uint64_t bonus = (uint64_t)(hits > 4 ? 4 : hits) * layers;
    if (!used) return 0;
    return UINT64_MAX - used < bonus ? UINT64_MAX : used + bonus;
}

/* Use a short local history with up to 16 global observations as a prior.
 * Count suppressed guesses too so a cold layer can recover. */
typedef struct { uint32_t hits, samples; } V41History;
static inline int v41_recurrent(V41History h) {
    return h.samples < 8 || 2ULL * h.hits >= h.samples;
}
static inline void v41_observe(V41History *h, int hit) {
    if (h->samples >= 64) { h->samples /= 2; h->hits /= 2; }
    h->samples++;
    h->hits += hit != 0;
}
static inline int v41_predict(V41History h, uint32_t hits, uint32_t samples, int minimum) {
    if (minimum <= 0 || (samples < 64 && h.samples < 8)) return 1;
    double prior = samples < 16 ? samples : 16;
    double expected = h.hits + (samples ? prior * hits / samples : 0);
    return 100 * expected >= minimum * (h.samples + prior);
}

/* A speculative batch can use the slack above one full routing step.
 * Keep the best-ranked guesses first. */
static inline int v41_prefetch_count(int candidates, int slots, int topk) {
    if (slots <= topk) return 0;
    return candidates < slots - topk ? candidates : slots - topk;
}

static inline int v41_selected(int eid, const int *ids, int n) {
    for (int i = 0; i < n; i++) if (ids[i] == eid) return 1;
    return 0;
}

static inline int v41_uma_target_ok(const char *engine, const char *device) {
    if (!engine || (strcmp(engine, "deepseek_v41") && strcmp(engine, "deepseek_v4")))
        return 0;
    return device && (strstr(device, "AMD") || strstr(device, "Radeon"));
}

static inline double v41_uma_bytes(double spare, const char *engine, const char *device) {
    double base = spare / 4;
    if (spare <= 0 || !v41_uma_target_ok(engine, device)) return base;
    /* Unified AMD memory: CPU and GPU share one physical pool, so once duplicate
     * CPU expert slots are reclaimed down to the staging floor, give 88% of the
     * remaining spare pool to persistent Vulkan GPU experts while leaving 12%
     * proportional slack on top of the fixed 2.5 GiB host/prefill reserve. */
    double target = spare * 0.88;
    return target > base ? target : base;
}

static inline double v41_uma_reclaim_room(double avail, size_t ram_reserve, size_t ram_floor,
                                          size_t dense_bytes, size_t ram_later, double user_ram_gb) {
    const double gib = 1073741824.0;
    double room = avail - (double)ram_floor - (double)dense_bytes - (double)ram_later - 2.5 * gib;
    if (user_ram_gb > 0 && user_ram_gb * 1e9 < avail) {
        double lim = user_ram_gb * 1e9 - (double)ram_floor - (double)dense_bytes - (double)ram_later - 2.0 * gib;
        double min_reclaim = ram_reserve > ram_floor ? (double)(ram_reserve - ram_floor) : 0.0;
        if (lim < min_reclaim) lim = min_reclaim;
        if (room > lim) room = lim;
    }
    return room;
}

static inline size_t v41_uma_give_bytes(size_t tier_budget, size_t ram_reserve, size_t ram_floor) {
    if (!tier_budget || ram_reserve <= ram_floor) return 0;
    size_t max_give = ram_reserve - ram_floor;
    return tier_budget < max_give ? tier_budget : max_give;
}

static inline size_t v41_uma_prefix_budget(size_t budget, int uma_amd, int max_positions,
                                           const char *explicit_store, const char *explicit_mb) {
    if (explicit_store && *explicit_store == '0') return 0;
    if (!budget || !uma_amd || (explicit_mb && *explicit_mb)) return budget;
    const size_t cap = (size_t)512 << 20;
    if (max_positions > 0 && max_positions <= 16384 && budget > cap) return cap;
    return budget;
}

/* Activate bounded demand-reuse retention and 1-slot recurrent prefetch on AMD
 * UMA either when an explicit V41_UMA_SLOTS ceiling is compiled in or when UMA
 * slot reclaim shrinks the host staging cache down to <= 2 * topk slots/layer. */
static inline int v41_uma_reuse_active(int uma_amd, int slot_ceiling, int tier_ready,
                                       int ecap, int topk) {
    if (!uma_amd) return 0;
    if (slot_ceiling > 0) return 1;
    return tier_ready && topk > 0 && ecap > 0 && ecap <= 2 * topk;
}

/* Host RAM staging slots per layer kept when unified-memory reclaim transfers
 * duplicate host cache capacity to the persistent GPU tier: leave 4 spare slots
 * above topk on AMD UMA so 3 async look-ahead slots fit without evicting hot
 * reused slots, while remaining <= 2 * topk for v41_uma_reuse_active. */
static inline int v41_uma_floor_slots(int uma_amd, int topk) {
    if (topk < 1) return 0;
    return uma_amd ? topk + 4 : topk + 2;
}

/* Whether streamed routed GGUF experts should be repacked into 16-row CPU
 * interleaved layout (V41_ILV16): explicit V41_ILV16=0/1 always wins; when
 * unset and a GPU expert tier is requested, keep the file's native row layout
 * so expert reads land zero-copy via O_DIRECT, CPU misses use XT(host_pairs_w)
 * (gq_rows_f8), and GPU tier promotions avoid gq_r16_unpack. */
static inline int v41_gx_expert_ilv16(const char *env, int tier_wanted) {
    if (env && *env) return *env != '0';
    return tier_wanted ? 0 : 1;
}

/* Multi-turn live KV prefix reuse: opt-in elsewhere so cold-prefill parity is
 * preserved by default, but enabled by default on AMD UMA where routed experts
 * stream from disk and re-prefilling prior assistant replies dominates TTFT.
 * Explicit COLI_KV_PREFIX=0/1 always wins. */
static inline int v41_uma_kv_prefix_on(const char *env, int uma_amd) {
    if (env && *env) return *env != '0';
    return uma_amd ? 1 : 0;
}
#endif
