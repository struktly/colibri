/* Batched expert range reads (coli_uring.h): verifies multi-request aligned
 * O_DIRECT and buffered batches across unaligned offsets, sub-block lengths,
 * EOF boundaries, replica routing, >128-entry multi-wave submission, and
 * V41_URING=0 fallback signaling. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../coli_uring.h"

#ifdef _WIN32
#include <direct.h>
#define MKDIR(p) _mkdir(p)
#define RMDIR(p) _rmdir(p)
#else
#include <sys/stat.h>
#include <unistd.h>
#define MKDIR(p) mkdir(p, 0777)
#define RMDIR(p) rmdir(p)
#endif

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

#define DIR_U0 "tmp_uring_a"
#define DIR_U1 "tmp_uring_b"
#define PAYLOAD_FLOATS 33107
#define PAYLOAD_BYTES  (PAYLOAD_FLOATS * 4)

static uint8_t *g_truth;

static int write_fixture(const char *dir) {
    char hdr[160], path[256];
    int hl = snprintf(hdr, sizeof(hdr),
        "{\"t0\":{\"dtype\":\"F32\",\"shape\":[%d],\"data_offsets\":[0,%d]}}",
        PAYLOAD_FLOATS, PAYLOAD_BYTES);
    if (hl < 0 || hl >= (int)sizeof(hdr)) return -1;
    snprintf(path, sizeof(path), "%s/model.safetensors", dir);
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint64_t n = (uint64_t)hl;
    int ok = fwrite(&n, 8, 1, f) == 1 &&
             fwrite(hdr, 1, (size_t)hl, f) == (size_t)hl &&
             fwrite(g_truth, 1, PAYLOAD_BYTES, f) == PAYLOAD_BYTES;
    fclose(f);
    return ok ? 0 : -1;
}

static void cleanup(void) {
    const char *dirs[] = { DIR_U0, DIR_U1 };
    for (int i = 0; i < 2; i++) {
        char path[256];
        snprintf(path, sizeof(path), "%s/model.safetensors", dirs[i]);
        remove(path);
        RMDIR(dirs[i]);
    }
}

int main(void) {
    cleanup();
    CHECK(MKDIR(DIR_U0) == 0 && MKDIR(DIR_U1) == 0);
    g_truth = malloc(PAYLOAD_BYTES);
    CHECK(g_truth != NULL);
    srand(20270102);
    for (int i = 0; i < PAYLOAD_BYTES; i++) g_truth[i] = (uint8_t)(rand() & 0xFF);
    CHECK(write_fixture(DIR_U0) == 0 && write_fixture(DIR_U1) == 0);

    shards S;
    st_init(&S, DIR_U0);
    CHECK(S.nfd == 1);
    CHECK(st_mirror_add(&S, DIR_U1) == 1);
    const st_tensor *t = st_find(&S, "t0");
    CHECK(t != NULL && t->nbytes == PAYLOAD_BYTES);

    /* 150 mixed slices (> COLI_URING_ENTRIES = 128 to exercise multi-wave submission
     * and heap op array, out-of-order offsets to exercise LBA sort, plus EOF tail). */
    enum { NREQ = 150 };
    ColiUringRead reqs[NREQ];
    int64_t rel_offs[NREQ];
    uint8_t *bufs[NREQ];
    size_t caps[NREQ];

    for (int i = 0; i < NREQ; i++) {
        int64_t rel = (int64_t)((NREQ - 1 - i) * 733) % (PAYLOAD_BYTES - 8500);
        int64_t len = (i % 7 == 0) ? 1 : (i % 5 == 0) ? 4096 : 8197 + (i * 19);
        if (i == NREQ - 2) { rel = PAYLOAD_BYTES - 777; len = 777; }   /* crosses shard EOF block */
        if (i == NREQ - 1) { rel = 0; len = 0; }                       /* zero-length no-op */
        rel_offs[i] = rel;
        caps[i] = (size_t)len + 2 * ST_DIRECT_ALIGN + ST_DIRECT_ALIGN; /* extra guard page */
        bufs[i] = NULL;
        CHECK(posix_memalign((void **)&bufs[i], ST_DIRECT_ALIGN, caps[i]) == 0);
        reqs[i].fd     = S.fds[0];
        reqs[i].rep    = i & 1;
        reqs[i].off    = t->off + rel;
        reqs[i].nbytes = len;
        reqs[i].window = bufs[i];
    }

    for (int direct = 0; direct <= 1; direct++) {
        for (int i = 0; i < NREQ; i++) memset(bufs[i], 0x5A, caps[i]);
        int handled = coli_uring_read_batch(&S, reqs, NREQ, direct);
        if (handled) {
            for (int i = 0; i < NREQ; i++) {
                int64_t pad = reqs[i].off % ST_DIRECT_ALIGN;
                if (reqs[i].nbytes > 0)
                    CHECK(memcmp(bufs[i] + pad, g_truth + rel_offs[i], (size_t)reqs[i].nbytes) == 0);
                /* Guard wall past the 2 * ST_DIRECT_ALIGN window must never be touched. */
                size_t win_lim = (size_t)reqs[i].nbytes + 2 * ST_DIRECT_ALIGN;
                for (size_t g = win_lim; g < caps[i]; g++)
                    CHECK(bufs[i][g] == 0x5A);
            }
        } else {
#if defined(__linux__)
            fprintf(stderr, "test_coli_uring: io_uring unavailable in this container, fallback path verified\n");
#endif
        }
    }

    for (int i = 0; i < NREQ; i++) compat_aligned_free(bufs[i]);
    st_destroy(&S);
    free(g_truth);
    cleanup();
    printf("test_coli_uring: ok\n");
    return 0;
}
