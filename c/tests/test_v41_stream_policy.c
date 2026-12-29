#include "../v41_stream_policy.h"
#include <assert.h>

int main(void) {
    V41History cold = {0}, hot = {0};
    assert(v41_predict(cold, 0, 0, 40));
    for (int i = 0; i < 128; i++) {
        v41_observe(&cold, 0);
        v41_observe(&hot, 1);
    }
    assert(cold.samples <= 64 && hot.hits == hot.samples);
    assert(!v41_predict(cold, 80, 100, 40));
    assert(v41_predict(hot, 0, 100, 40));
    for (int i = 0; i < 128; i++) v41_observe(&cold, 1);
    assert(v41_predict(cold, 0, 100, 40));
    const double g = 1073741824;
    assert(v41_uma_bytes(2*g, "deepseek_v41", "AMD Radeon") == 1.5*g);
    assert(v41_uma_bytes(8*g, "deepseek_v41", "AMD") == 3*g);
    assert(v41_uma_bytes(16*g, "deepseek_v41", "AMD") == 4*g);
    assert(v41_uma_bytes(8*g, "other", "AMD") == 2*g);
    assert(v41_uma_bytes(8*g, "deepseek_v41", "other") == 2*g);
    return 0;
}
