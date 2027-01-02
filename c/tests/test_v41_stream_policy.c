#include "../v41_stream_policy.h"
#include <assert.h>

int main(void) {
    assert(v41_slot_limit(955, 0) == 955);
    assert(v41_slot_limit(108, 160) == 108);
    assert(v41_slot_limit(955, 220) == 220);
    assert(v41_slot_limit(308, 308) == 308);
    assert(v41_rank(0, 4, 43) == 0);
    assert(v41_rank(10, 4, 2) > v41_rank(15, 0, 2));
    assert(v41_rank(10, 255, 2) < v41_rank(30, 0, 2));
    assert(v41_rank(UINT64_MAX - 1, 4, 2) == UINT64_MAX);
    assert(v41_rank(13, 4, 0) == 13);
    const int chosen[] = {7, 3, 5, 2, 1, 0};
    assert(v41_selected(0, chosen, 6));
    assert(!v41_selected(-1, chosen, 6));
    assert(!v41_selected(7, NULL, 0));
    assert(v41_prefetch_count(6, 8, 6) == 2);
    assert(v41_prefetch_count(6, 6, 6) == 0);
    assert(v41_prefetch_count(1, 8, 6) == 1);
    assert(v41_prefetch_count(6, 16, 6) == 6);
    assert(v41_recurrent((V41History){0,7}));
    assert(!v41_recurrent((V41History){3,8}));
    assert(v41_recurrent((V41History){4,8}));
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
    assert(v41_uma_target_ok("deepseek_v41", "AMD Radeon 8060S"));
    assert(v41_uma_target_ok("deepseek_v4", "AMD Radeon Graphics"));
    assert(!v41_uma_target_ok("other", "AMD Radeon"));
    assert(!v41_uma_target_ok("deepseek_v41", "llvmpipe"));
    assert(v41_uma_bytes(2*g, "deepseek_v41", "AMD Radeon") == 1.76*g);
    assert(v41_uma_bytes(8*g, "deepseek_v41", "AMD") == 7.04*g);
    assert(v41_uma_bytes(16*g, "deepseek_v41", "AMD") == 14.08*g);
    assert(v41_uma_bytes(12*g, "deepseek_v4", "AMD Radeon") == 10.56*g);
    assert(v41_uma_bytes(8*g, "other", "AMD") == 2*g);
    assert(v41_uma_bytes(8*g, "deepseek_v41", "other") == 2*g);

    const size_t mb = (size_t)1 << 20;
    assert(v41_uma_prefix_budget(5120 * mb, 1, 8192, NULL, NULL) == 512 * mb);
    assert(v41_uma_prefix_budget(5120 * mb, 1, 16384, "", "") == 512 * mb);
    assert(v41_uma_prefix_budget(5120 * mb, 1, 32768, NULL, NULL) == 5120 * mb);
    assert(v41_uma_prefix_budget(2048 * mb, 1, 8192, NULL, "2048") == 2048 * mb);
    assert(v41_uma_prefix_budget(5120 * mb, 1, 8192, "0", NULL) == 0);
    assert(v41_uma_prefix_budget(256 * mb, 1, 8192, NULL, NULL) == 256 * mb);
    assert(v41_uma_prefix_budget(5120 * mb, 0, 8192, NULL, NULL) == 5120 * mb);

    const size_t gb_i = (size_t)1 << 30;
    double room_vm = v41_uma_reclaim_room(18.0 * g, 6 * gb_i, 2 * gb_i, 0, 512 * mb, 24.0);
    assert(room_vm == 13.0 * g);
    double vm201_room = v41_uma_reclaim_room(19.32 * g, 6 * gb_i, (size_t)(2.82 * g), 0, 512 * mb, 24.0);
    double vm201_tier = v41_uma_bytes(vm201_room, "deepseek_v41", "AMD Radeon 8060S");
    assert(vm201_tier > 11.7 * g && vm201_tier < 12.0 * g);
    double room_capped = v41_uma_reclaim_room(48.0 * g, 3 * gb_i, 1 * gb_i, 0, 0, 8.0);
    assert(room_capped < 6.0 * g && room_capped > 4.0 * g);
    assert(v41_uma_give_bytes(9 * gb_i, 14 * gb_i, 3 * gb_i) == 9 * gb_i);
    assert(v41_uma_give_bytes(12 * gb_i, 8 * gb_i, 3 * gb_i) == 5 * gb_i);
    assert(v41_uma_give_bytes(4 * gb_i, 3 * gb_i, 3 * gb_i) == 0);

    assert(!v41_uma_reuse_active(0, 220, 1, 8, 6));
    assert(v41_uma_reuse_active(1, 220, 0, 16, 6));
    assert(v41_uma_reuse_active(1, 0, 1, 8, 6));
    assert(v41_uma_reuse_active(1, 0, 1, 12, 6));
    assert(!v41_uma_reuse_active(1, 0, 1, 13, 6));
    assert(!v41_uma_reuse_active(1, 0, 1, 16, 6));
    assert(!v41_uma_reuse_active(1, 0, 0, 8, 6));
    assert(!v41_uma_kv_prefix_on(NULL, 0));
    assert(!v41_uma_kv_prefix_on("", 0));
    assert(v41_uma_kv_prefix_on("1", 0));
    assert(!v41_uma_kv_prefix_on("0", 0));
    assert(v41_uma_kv_prefix_on(NULL, 1));
    assert(v41_uma_kv_prefix_on("", 1));
    assert(v41_uma_kv_prefix_on("1", 1));
    assert(!v41_uma_kv_prefix_on("0", 1));
    assert(v41_uma_floor_slots(0, 6) == 8);
    assert(v41_uma_floor_slots(1, 6) == 10);
    assert(v41_uma_reuse_active(1, 0, 1, v41_uma_floor_slots(1, 6), 6));
    assert(v41_uma_floor_slots(1, 0) == 0);
    assert(v41_gx_expert_ilv16(NULL, 0) == 1);
    assert(v41_gx_expert_ilv16("", 0) == 1);
    assert(v41_gx_expert_ilv16(NULL, 1) == 0);
    assert(v41_gx_expert_ilv16("", 1) == 0);
    assert(v41_gx_expert_ilv16("1", 1) == 1);
    assert(v41_gx_expert_ilv16("0", 0) == 0);
    return 0;
}
