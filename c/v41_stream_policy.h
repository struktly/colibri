#ifndef V41_STREAM_POLICY_H
#define V41_STREAM_POLICY_H
#include <stdint.h>
#include <string.h>

/* Use a short local history with up to 16 global observations as a prior.
 * Count suppressed guesses too so a cold layer can recover. */
typedef struct { uint32_t hits, samples; } V41History;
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

static inline double v41_uma_bytes(double spare, const char *engine, const char *device) {
    double base = spare / 4;
    if (spare <= 0 || strcmp(engine, "deepseek_v41") || !device ||
        (!strstr(device, "AMD") && !strstr(device, "Radeon"))) return base;
    /* Bound expansion on small hosts. Never shrink a larger existing tier. */
    const double limit = 3.0 * 1073741824;
    double target = spare * 0.75;
    if (target > limit) target = limit;
    return target > base ? target : base;
}
#endif
