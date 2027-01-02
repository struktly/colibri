/* coli_uring.h -- dependency-free batched Linux io_uring expert reader.
 *
 * Submits an entire step's aligned O_DIRECT (or buffered) shard reads in one
 * io_uring_enter syscall, sorted by (fd, offset), with single-transfer O_DIRECT
 * block rounding whenever the caller's 2 * ST_DIRECT_ALIGN window stays inside
 * the shard file (eliminating the second synchronous 4 KiB buffered tail pread
 * and its page-cache allocation). Falls back transparently to st_read_range_rep
 * per request on short/refused O_DIRECT reads (e.g. tmpfs) or across the whole
 * batch when io_uring is disabled (V41_URING=0), restricted by seccomp/sysctl,
 * or built on non-Linux hosts. Lock-free pool so callers need no -pthread. */
#ifndef COLI_BATCH_URING_H
#define COLI_BATCH_URING_H

#include <stdint.h>
#include <stdlib.h>
#include "st.h"

typedef struct {
    int      fd;        /* primary shard fd indexed in shards *S */
    int      rep;       /* replica index (0 = primary) */
    int64_t  off;       /* byte offset in shard */
    int64_t  nbytes;    /* exact tensor payload byte count */
    uint8_t *window;    /* ST_DIRECT_ALIGN-aligned buffer of >= nbytes + 2 * ST_DIRECT_ALIGN bytes */
} ColiUringRead;

static inline int coli_uring_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("V41_URING");
        on = !(e && *e == '0');
    }
    return on;
}

#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/io_uring.h>) && __has_include(<sys/syscall.h>)
#define COLI_HAS_LINUX_URING 1
#endif
#endif

#ifdef COLI_HAS_LINUX_URING
#include <errno.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef MAP_POPULATE
#define MAP_POPULATE 0
#endif

#ifndef __NR_io_uring_setup
#if defined(__x86_64__) || defined(__aarch64__)
#define __NR_io_uring_setup    425
#define __NR_io_uring_enter    426
#define __NR_io_uring_register 427
#endif
#endif
#endif /* COLI_HAS_LINUX_URING */

#if defined(COLI_HAS_LINUX_URING) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)

#define COLI_URING_RINGS   4
#define COLI_URING_ENTRIES 128

/* Slot states: 0 = uninitialized, 1 = initializing, 2 = idle, 3 = busy, -1 = unusable */
typedef struct {
    int                  state;
    int                  fd;
    void                *sq_map, *cq_map;
    size_t               sq_map_sz, cq_map_sz;
    struct io_uring_sqe *sqes;
    size_t               sqes_sz;
    unsigned            *sq_head, *sq_tail, *sq_mask, *sq_array;
    unsigned            *cq_head, *cq_tail, *cq_mask;
    struct io_uring_cqe *cqes;
    unsigned             sq_entries;
} ColiUringSlot;

static ColiUringSlot g_coli_uring_pool[COLI_URING_RINGS];
static int           g_coli_uring_unavail;
static int           g_coli_uring_atexit;

static inline int coli_sys_io_uring_setup(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static inline int coli_sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, (size_t)0);
}

static void coli_uring_slot_close(ColiUringSlot *r) {
    if (!r || r->fd <= 0) return;
    if (r->sqes && r->sqes != MAP_FAILED) munmap(r->sqes, r->sqes_sz);
    if (r->cq_map && r->cq_map != MAP_FAILED && r->cq_map != r->sq_map) munmap(r->cq_map, r->cq_map_sz);
    if (r->sq_map && r->sq_map != MAP_FAILED) munmap(r->sq_map, r->sq_map_sz);
    close(r->fd);
    r->fd = -1;
    r->sq_map = r->cq_map = NULL;
    r->sqes = NULL;
}

static void coli_uring_shutdown_pool(void) {
    for (int i = 0; i < COLI_URING_RINGS; i++) {
        int expected = 2;
        if (__atomic_compare_exchange_n(&g_coli_uring_pool[i].state, &expected, -1,
                                        0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
            coli_uring_slot_close(&g_coli_uring_pool[i]);
    }
}

static int coli_uring_slot_init(ColiUringSlot *r) {
    struct io_uring_params p;
    memset(&p, 0, sizeof p);
    int fd = coli_sys_io_uring_setup(COLI_URING_ENTRIES, &p);
    if (fd < 0) return 0;
    if (fd == 0) {
        int nfd = dup(fd);
        close(fd);
        if (nfd <= 0) { if (nfd == 0) close(nfd); return 0; }
        fd = nfd;
    }
#if defined(__NR_io_uring_register) && defined(IORING_REGISTER_IOWQ_MAX_WORKERS)
    {
        unsigned limits[2] = {8, 8};
        (void)syscall(__NR_io_uring_register, fd, IORING_REGISTER_IOWQ_MAX_WORKERS, limits, 2);
    }
#endif
    size_t sq_sz = p.sq_off.array + (size_t)p.sq_entries * sizeof(unsigned);
    size_t cq_sz = p.cq_off.cqes + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (cq_sz > sq_sz) sq_sz = cq_sz;
        cq_sz = sq_sz;
    }
    void *sq_map = mmap(NULL, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    if (sq_map == MAP_FAILED) { close(fd); return 0; }
    void *cq_map = sq_map;
    if (!(p.features & IORING_FEAT_SINGLE_MMAP)) {
        cq_map = mmap(NULL, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
        if (cq_map == MAP_FAILED) { munmap(sq_map, sq_sz); close(fd); return 0; }
    }
    size_t sqes_sz = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
    struct io_uring_sqe *sqes = (struct io_uring_sqe *)mmap(
        NULL, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (sqes == MAP_FAILED) {
        if (cq_map != sq_map) munmap(cq_map, cq_sz);
        munmap(sq_map, sq_sz);
        close(fd);
        return 0;
    }
    r->fd         = fd;
    r->sq_map     = sq_map;
    r->cq_map     = cq_map;
    r->sq_map_sz  = sq_sz;
    r->cq_map_sz  = cq_sz;
    r->sqes       = sqes;
    r->sqes_sz    = sqes_sz;
    r->sq_head    = (unsigned *)((uint8_t *)sq_map + p.sq_off.head);
    r->sq_tail    = (unsigned *)((uint8_t *)sq_map + p.sq_off.tail);
    r->sq_mask    = (unsigned *)((uint8_t *)sq_map + p.sq_off.ring_mask);
    r->sq_array   = (unsigned *)((uint8_t *)sq_map + p.sq_off.array);
    r->cq_head    = (unsigned *)((uint8_t *)cq_map + p.cq_off.head);
    r->cq_tail    = (unsigned *)((uint8_t *)cq_map + p.cq_off.tail);
    r->cq_mask    = (unsigned *)((uint8_t *)cq_map + p.cq_off.ring_mask);
    r->cqes       = (struct io_uring_cqe *)((uint8_t *)cq_map + p.cq_off.cqes);
    r->sq_entries = p.sq_entries;
    for (unsigned i = 0; i < p.sq_entries; i++) r->sq_array[i] = i;
    return 1;
}

static ColiUringSlot *coli_uring_acquire(void) {
    if (__atomic_load_n(&g_coli_uring_unavail, __ATOMIC_RELAXED)) return NULL;
    for (int i = 0; i < COLI_URING_RINGS; i++) {
        int idle = 2;
        if (__atomic_compare_exchange_n(&g_coli_uring_pool[i].state, &idle, 3,
                                        0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
            return &g_coli_uring_pool[i];
    }
    for (int i = 0; i < COLI_URING_RINGS; i++) {
        int empty = 0;
        if (!__atomic_compare_exchange_n(&g_coli_uring_pool[i].state, &empty, 1,
                                         0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
            continue;
        if (coli_uring_slot_init(&g_coli_uring_pool[i])) {
            int expected = 0;
            if (__atomic_compare_exchange_n(&g_coli_uring_atexit, &expected, 1,
                                            0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                atexit(coli_uring_shutdown_pool);
            __atomic_store_n(&g_coli_uring_pool[i].state, 3, __ATOMIC_RELEASE);
            return &g_coli_uring_pool[i];
        }
        __atomic_store_n(&g_coli_uring_pool[i].state, -1, __ATOMIC_RELEASE);
        if (i == 0) __atomic_store_n(&g_coli_uring_unavail, 1, __ATOMIC_RELAXED);
        return NULL;
    }
    return NULL;
}

static void coli_uring_release(ColiUringSlot *r) {
    if (r) __atomic_store_n(&r->state, 2, __ATOMIC_RELEASE);
}

typedef struct {
    int      idx;
    int      io_fd;
    int      rfd;
    uint8_t *io_buf;
    int64_t  io_off;
    int64_t  io_len;
    int64_t  tail_off;
    int64_t  tail_len;
    uint8_t *tail_buf;
    int      is_buffered;
    int      fallback;
} ColiUringOp;

static int coli_uring_op_cmp(const void *a, const void *b) {
    const ColiUringOp *x = (const ColiUringOp *)a, *y = (const ColiUringOp *)b;
    if (x->io_fd != y->io_fd) return x->io_fd < y->io_fd ? -1 : 1;
    if (x->io_off != y->io_off) return x->io_off < y->io_off ? -1 : 1;
    return (x->idx > y->idx) - (x->idx < y->idx);
}

static int coli_uring_read_batch(shards *S, const ColiUringRead *reqs, int n, int direct) {
    if (n <= 0) return 1;
    if (!coli_uring_on()) return 0;
    for (int i = 0; i < n; i++) {
        int fidx = S ? st_fidx(S, reqs[i].fd) : -1;
        if (fidx < 0) { fprintf(stderr, "replica range uses an unindexed shard fd\n"); exit(1); }
        if (reqs[i].off < 0 || reqs[i].nbytes < 0 ||
            reqs[i].off > S->sizes[fidx] || reqs[i].nbytes > S->sizes[fidx] - reqs[i].off ||
            (uint64_t)reqs[i].nbytes > SIZE_MAX) {
            fprintf(stderr, "replica range [%lld,+%lld) exceeds file/destination bounds (file %lld) — refusing\n",
                    (long long)reqs[i].off, (long long)reqs[i].nbytes, (long long)S->sizes[fidx]);
            exit(1);
        }
        if (reqs[i].nbytes > 0 && !reqs[i].window) {
            fprintf(stderr, "replica range has a NULL destination\n");
            exit(1);
        }
    }
    ColiUringSlot *ring = coli_uring_acquire();
    if (!ring) return 0;

    ColiUringOp stack_ops[64];
    ColiUringOp *ops = n <= 64 ? stack_ops : (ColiUringOp *)malloc((size_t)n * sizeof *ops);
    if (!ops) { coli_uring_release(ring); return 0; }

    int nops = 0;
    for (int i = 0; i < n; i++) {
        const ColiUringRead *rq = &reqs[i];
        if (rq->nbytes == 0) continue;
        int fidx = st_fidx(S, rq->fd);
        int rep = rq->rep;
        int rfd = st_fd_rep(S, rq->fd, rep);
        if (rfd < 0) { rfd = rq->fd; rep = 0; }
        int64_t pad = rq->off % ST_DIRECT_ALIGN;
        int dfd = direct ? st_direct_fd_rep(S, rq->fd, rep) : -1;
        ColiUringOp op;
        memset(&op, 0, sizeof op);
        op.idx = i;
        op.rfd = rfd;
        if (rq->nbytes + pad > (int64_t)ST_PREAD_CHUNK) {
            op.fallback = 1;
            ops[nops++] = op;
            continue;
        }
        if (dfd >= 0 && ((uintptr_t)rq->window & (uintptr_t)(ST_DIRECT_ALIGN - 1)) == 0) {
            int64_t off_aligned = rq->off - pad;
            int64_t want = pad + rq->nbytes;
            int64_t want_up = (want + ST_DIRECT_ALIGN - 1) & ~(int64_t)(ST_DIRECT_ALIGN - 1);
            int64_t left = S->sizes[fidx] - off_aligned;
            if (want_up <= left) {
                op.io_fd  = dfd;
                op.io_buf = rq->window;
                op.io_off = off_aligned;
                op.io_len = want_up;
                ops[nops++] = op;
                continue;
            }
            int64_t bulk = left & ~(int64_t)(ST_DIRECT_ALIGN - 1);
            if (bulk > 0) {
                op.io_fd    = dfd;
                op.io_buf   = rq->window;
                op.io_off   = off_aligned;
                op.io_len   = bulk;
                op.tail_buf = rq->window + bulk;
                op.tail_off = off_aligned + bulk;
                op.tail_len = want - bulk;
                ops[nops++] = op;
                continue;
            }
        }
        op.io_fd       = rfd;
        op.io_buf      = rq->window + pad;
        op.io_off      = rq->off;
        op.io_len      = rq->nbytes;
        op.is_buffered = 1;
        ops[nops++]    = op;
    }

    if (nops > 1) qsort(ops, (size_t)nops, sizeof *ops, coli_uring_op_cmp);

    const int wave_cap = (int)ring->sq_entries;
    int at = 0;
    while (at < nops) {
        unsigned sq_tail = *ring->sq_tail;
        unsigned sq_mask = *ring->sq_mask;
        unsigned submitted = 0;
        while (at < nops && (int)submitted < wave_cap) {
            ColiUringOp *op = &ops[at++];
            if (op->fallback) continue;
            unsigned slot = sq_tail & sq_mask;
            struct io_uring_sqe *sqe = &ring->sqes[slot];
            memset(sqe, 0, sizeof *sqe);
            sqe->opcode    = IORING_OP_READ;
            sqe->flags     = op->is_buffered ? IOSQE_ASYNC : 0;
            sqe->fd        = op->io_fd;
            sqe->off       = (uint64_t)op->io_off;
            sqe->addr      = (uint64_t)(uintptr_t)op->io_buf;
            sqe->len       = (uint32_t)op->io_len;
            sqe->user_data = (uint64_t)(op - ops);
            ring->sq_array[slot] = slot;
            sq_tail++;
            submitted++;
        }
        if (!submitted) continue;
        __atomic_store_n(ring->sq_tail, sq_tail, __ATOMIC_RELEASE);

        unsigned need = submitted, to_sub = submitted;
        while (need > 0) {
            int ret = coli_sys_io_uring_enter(ring->fd, to_sub, need, IORING_ENTER_GETEVENTS);
            if (ret < 0) {
                if (errno == EINTR) continue;
                for (int k = 0; k < nops; k++) ops[k].fallback = 1;
                unsigned ct = __atomic_load_n(ring->cq_tail, __ATOMIC_ACQUIRE);
                __atomic_store_n(ring->cq_head, ct, __ATOMIC_RELEASE);
                at = nops;
                break;
            }
            if (to_sub > 0) to_sub = (unsigned)ret < to_sub ? to_sub - (unsigned)ret : 0;
            unsigned cq_head = *ring->cq_head;
            unsigned cq_tail = __atomic_load_n(ring->cq_tail, __ATOMIC_ACQUIRE);
            unsigned cq_mask = *ring->cq_mask;
            while (cq_head != cq_tail) {
                struct io_uring_cqe *cqe = &ring->cqes[cq_head & cq_mask];
                uint64_t pos = cqe->user_data;
                int32_t res = cqe->res;
                cq_head++;
                if (need > 0) need--;
                if (pos < (uint64_t)nops && (int64_t)res != ops[pos].io_len)
                    ops[pos].fallback = 1;
            }
            __atomic_store_n(ring->cq_head, cq_head, __ATOMIC_RELEASE);
        }
    }

    coli_uring_release(ring);

    for (int k = 0; k < nops; k++) {
        const ColiUringOp *op = &ops[k];
        const ColiUringRead *rq = &reqs[op->idx];
        int64_t pad = rq->off % ST_DIRECT_ALIGN;
        if (op->fallback) {
            st_read_range_rep(S, rq->fd, rq->rep, rq->off, rq->nbytes,
                              rq->window + pad, rq->nbytes, 1, direct, "pread expert");
        } else {
            if (op->tail_len > 0) {
                st_pread_full(op->rfd, op->tail_buf, op->tail_len, op->tail_off, "pread expert tail");
                posix_fadvise(op->rfd, op->tail_off, op->tail_len, POSIX_FADV_DONTNEED);
            }
            if (op->is_buffered) {
                posix_fadvise(op->rfd, rq->off, rq->nbytes, POSIX_FADV_DONTNEED);
            }
        }
    }

    if (ops != stack_ops) free(ops);
    return 1;
}

#else /* non-Linux or headers absent */

static inline int coli_uring_read_batch(shards *S, const ColiUringRead *reqs, int n, int direct) {
    (void)S; (void)reqs; (void)n; (void)direct;
    return 0;
}

#endif

#endif /* COLI_BATCH_URING_H */
