// SPDX-License-Identifier: MIT
/*
 * Restore one conversation from a raw spare NVMe namespace into a pool
 * of GPU pages, with no host memory tier, for one page layout.
 *
 * The conversation is SEQ bytes stored contiguously on the drive. It is
 * read as pieces of PIECE bytes. Each piece goes to its own place in a
 * pool buffer that is registered once with io_uring: the place is next
 * to the previous piece (adjacent) or a random pool slot (scattered),
 * as the pages of a sequence are after other sequences have come and
 * gone. QD pieces are kept in flight. The piece size stands for what a
 * design hands the drive: a small per-layer page read in place, or a
 * large block or staged chunk.
 *
 * Pool kinds:
 *   gpu   AMD GPU memory (HIP) exported as a dma-buf and registered
 *         with io_uring
 *   heap  system-heap dma-buf registered the same way (host RAM)
 *   host  ordinary registered host buffer
 *
 * A second stream can run beside the restore, to stand for a weight or
 * expert-pool load on the same drive: RESTORE_BG_PIECE and RESTORE_BG_QD
 * keep that many reads of that size in flight, into their own part of
 * the registered buffer, while the conversation is restored.
 *
 * By default the tool only reads: it restores. With RESTORE_DIR=write in
 * the environment it stores instead: the pool is filled with random
 * data and each piece is written from its place in the pool to the
 * contiguous extent on the drive. It prints one JSON line with the time
 * of each repeat, the process CPU time, and a byte comparison of the
 * pool with the drive after the last repeat. The caller runs the device
 * guard and, for writes, saves and restores the window.
 *
 * RESTORE_CPU_LATENCY_US=N holds the kernel's PM QoS file
 * /dev/cpu_dma_latency at N microseconds for the life of the process,
 * so no CPU enters an idle state with a longer exit. With one read in
 * flight the time of a small read is close to that exit time; this
 * tells a CPU idle exit apart from the storage path. The bound ends
 * when the process exits.
 *
 * RESTORE_SUBMIT_DELAY_NS=N spins for N nanoseconds before each submit.
 * With one read in flight this moves the arrival of each command at
 * the drive by a known time, to tell a timing effect of the drive
 * apart from the I/O path. The delay is inside the timed interval;
 * the JSON line reports it so that it can be subtracted.
 *
 * The dma-buf kinds register the buffer through the io_uring interface
 * of the development kernel branch that ../README.md names (register
 * opcodes 15 and 16 with a dma-buf descriptor). A kernel without
 * that interface refuses the registration; the host kind needs
 * only io_uring.
 *
 * Build, as one command:
 *   gcc -O2 -g -Wall -o restore_bench restore_bench.c
 *       -lamdhip64 -lhsa-runtime64 -luring
 */
#define _GNU_SOURCE
#define __HIP_PLATFORM_AMD__
#include <hip/hip_runtime_api.h>
#include <hsa/hsa_ext_amd.h>
#include <liburing.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

struct rsrc_register { uint32_t nr, flags; uint64_t resv2, data, tags; };
struct rsrc_update2 { uint32_t offset, flags; uint64_t data, tags; uint32_t nr, resv2; };
struct regbuf_desc { uint32_t type, flags; uint64_t size, uaddr;
                    int32_t dmabuf_fd, target_fd; uint64_t resv[6]; };

#define REQUIRE(cond) do { if (!(cond)) { fprintf(stderr, "FAIL line=%d %s errno=%d\n", __LINE__, #cond, errno); return 1; } } while (0)
#define MAX_REPEATS 16

static uint64_t now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ULL + t.tv_nsec;
}

static double cpu_s(void)
{
    struct rusage r;
    getrusage(RUSAGE_SELF, &r);
    return r.ru_utime.tv_sec + r.ru_utime.tv_usec / 1e6 +
           r.ru_stime.tv_sec + r.ru_stime.tv_usec / 1e6;
}

static int reg_call(int fd, unsigned op, void *arg, unsigned len)
{
    int rc = syscall(__NR_io_uring_register, fd, op, arg, len);
    return rc < 0 ? -errno : rc;
}

/*
 * The operator names the target twice. The serial on the command line
 * must equal the environment variable PKV_RAW_SPARE_SERIAL and the
 * serial that the kernel reports for the open device.
 */
static int check_raw_identity(int fd, const char *expected_serial)
{
    struct stat s;
    if (fstat(fd, &s) || !S_ISBLK(s.st_mode)) return -1;
    char path[128], serial[128];
    snprintf(path, sizeof(path), "/sys/dev/block/%u:%u/device/serial", major(s.st_rdev), minor(s.st_rdev));
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int got = fscanf(f, "%127s", serial);
    fclose(f);
    const char *opt_in = getenv("PKV_RAW_SPARE_SERIAL");
    int permitted = opt_in && !strcmp(expected_serial, opt_in);
    return got == 1 && permitted && !strcmp(serial, expected_serial) ? 0 : -1;
}

static int cmp_dbl(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

int main(int argc, char **argv)
{
    if (argc != 11) {
        fprintf(stderr, "usage: %s gpu|heap|host PIECE QD SEQ_BYTES POOL_BYTES adjacent|scattered REPEATS WINDOW_BYTES by-id serial\n", argv[0]);
        return 2;
    }
    const char *kind = argv[1], *pattern = argv[6];
    uint64_t piece = strtoull(argv[2], NULL, 0);
    unsigned qd = strtoul(argv[3], NULL, 0);
    uint64_t seq = strtoull(argv[4], NULL, 0);
    uint64_t pool = strtoull(argv[5], NULL, 0);
    unsigned repeats = strtoul(argv[7], NULL, 0);
    uint64_t window = strtoull(argv[8], NULL, 0);
    int gpu = !strcmp(kind, "gpu"), heap = !strcmp(kind, "heap"), host = !strcmp(kind, "host");
    int scattered = !strcmp(pattern, "scattered");
    REQUIRE(gpu || heap || host);
    REQUIRE(scattered || !strcmp(pattern, "adjacent"));
    REQUIRE(piece >= 4096 && piece % 4096 == 0 && piece <= (64ULL << 20));
    REQUIRE(qd >= 1 && qd <= 1024);
    REQUIRE(seq >= piece && seq % piece == 0);
    REQUIRE(pool >= seq && pool % piece == 0 && pool % (2ULL << 20) == 0);
    REQUIRE(pool < (4094ULL << 20));
    REQUIRE(repeats >= 1 && repeats <= MAX_REPEATS);
    REQUIRE(window >= 2 * seq && window <= (64ULL << 30));
    uint64_t pieces = seq / piece, pool_slots = pool / piece;
    uint64_t bg_piece = getenv("RESTORE_BG_PIECE") ? strtoull(getenv("RESTORE_BG_PIECE"), NULL, 0) : 0;
    unsigned bg_qd = getenv("RESTORE_BG_QD") ? strtoul(getenv("RESTORE_BG_QD"), NULL, 0) : 0;
    if (!bg_piece || !bg_qd) { bg_piece = 0; bg_qd = 0; }
    REQUIRE(bg_piece % 4096 == 0 && bg_piece <= (64ULL << 20) && bg_qd <= 64);
    /* The registered buffer is the pool followed by the second stream's part. */
    uint64_t total = pool + (uint64_t)bg_qd * bg_piece;
    total = (total + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
    REQUIRE(total < (4094ULL << 20));

    int qos_fd = -1;
    int32_t qos_us = -1;
    if (getenv("RESTORE_CPU_LATENCY_US")) {
        qos_us = (int32_t)strtol(getenv("RESTORE_CPU_LATENCY_US"), NULL, 0);
        REQUIRE(qos_us >= 0 && qos_us <= 1000000);
        qos_fd = open("/dev/cpu_dma_latency", O_WRONLY | O_CLOEXEC);
        REQUIRE(qos_fd >= 0);
        REQUIRE(write(qos_fd, &qos_us, sizeof(qos_us)) == sizeof(qos_us));
    }

    uint64_t submit_delay_ns = getenv("RESTORE_SUBMIT_DELAY_NS") ? strtoull(getenv("RESTORE_SUBMIT_DELAY_NS"), NULL, 0) : 0;
    REQUIRE(submit_delay_ns <= 1000000);

    const char *dir_env = getenv("RESTORE_DIR");
    int do_write = dir_env && !strcmp(dir_env, "write");
    int fd = open(argv[9], (do_write ? O_RDWR : O_RDONLY) | O_DIRECT | O_CLOEXEC | O_EXCL);
    REQUIRE(fd >= 0);
    if (check_raw_identity(fd, argv[10]) != 0) {
        fprintf(stderr, "FAIL identity: the serial argument must equal PKV_RAW_SPARE_SERIAL and the serial of the device\n");
        return 1;
    }

    void *buf = NULL, *view = NULL;
    int export_fd = -1;
    uint64_t base = 0;
    if (gpu) {
        int count;
        REQUIRE(hipGetDeviceCount(&count) == hipSuccess && count == 1);
        REQUIRE(hipSetDevice(0) == hipSuccess);
        REQUIRE(hipMalloc(&buf, total) == hipSuccess);
        REQUIRE(hipMemset(buf, 0x5a, total) == hipSuccess);
        REQUIRE(hipDeviceSynchronize() == hipSuccess);
        uint64_t off = 0;
        REQUIRE(hsa_amd_portable_export_dmabuf(buf, total, &export_fd, &off) == HSA_STATUS_SUCCESS);
        REQUIRE(off == 0);
    } else if (heap) {
        int heap_fd = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
        REQUIRE(heap_fd >= 0);
        struct dma_heap_allocation_data alloc = { .len = total, .fd_flags = O_RDWR | O_CLOEXEC };
        REQUIRE(ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &alloc) == 0);
        export_fd = alloc.fd;
        close(heap_fd);
        view = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_SHARED, export_fd, 0);
        REQUIRE(view != MAP_FAILED);
        memset(view, 0x5a, total);
    } else {
        buf = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(buf != MAP_FAILED);
        madvise(buf, total, MADV_HUGEPAGE);
        memset(buf, 0x5a, total);
        base = (uintptr_t)buf;
        view = buf;
    }

    /* A store needs known contents in the pool; keep a host reference. */
    unsigned char *ref = NULL;
    if (do_write) {
        if (gpu) {
            ref = malloc(pool);
            REQUIRE(ref);
        } else {
            ref = view;
        }
        uint64_t seed = 0x2545f4914f6cdd1dULL ^ piece, *w = (uint64_t *)ref;
        for (uint64_t i = 0; i < pool / 8; i++) {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            w[i] = seed;
        }
        if (gpu) {
            REQUIRE(hipMemcpy(buf, ref, pool, hipMemcpyHostToDevice) == hipSuccess);
            REQUIRE(hipDeviceSynchronize() == hipSuccess);
        }
    }

    struct io_uring ring;
    unsigned entries = 1;
    while (entries < qd + bg_qd) entries <<= 1;
    REQUIRE(io_uring_queue_init(entries, &ring, 0) == 0);
    uint64_t t_reg = now_ns();
    if (host) {
        struct iovec iov = { .iov_base = buf, .iov_len = total };
        REQUIRE(io_uring_register_buffers(&ring, &iov, 1) == 0);
    } else {
        struct rsrc_register reg = { .nr = 1, .flags = 1 };
        REQUIRE(reg_call(ring.ring_fd, 15, &reg, sizeof(reg)) == 0);
        struct regbuf_desc desc = { .type = 2, .dmabuf_fd = export_fd, .target_fd = fd };
        struct rsrc_update2 up = { .offset = 0, .flags = 2, .data = (uintptr_t)&desc, .nr = 1 };
        int rc = reg_call(ring.ring_fd, 16, &up, sizeof(up));
        if (rc != 1) { fprintf(stderr, "FAIL dmabuf register rc=%d\n", rc); return 1; }
    }
    double reg_ms = (now_ns() - t_reg) / 1e6;

    /* Destination slot of each piece in the pool. */
    uint64_t *dst = malloc(pieces * sizeof(*dst));
    REQUIRE(dst);
    if (scattered) {
        uint64_t *perm = malloc(pool_slots * sizeof(*perm));
        REQUIRE(perm);
        for (uint64_t i = 0; i < pool_slots; i++) perm[i] = i;
        uint64_t seed = 0x9e3779b97f4a7c15ULL ^ piece;
        for (uint64_t i = pool_slots - 1; i > 0; i--) {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            uint64_t j = seed % (i + 1), t = perm[i];
            perm[i] = perm[j]; perm[j] = t;
        }
        memcpy(dst, perm, pieces * sizeof(*dst));
        free(perm);
    } else {
        for (uint64_t i = 0; i < pieces; i++) dst[i] = i;
    }
    uint64_t runs = 1;
    for (uint64_t i = 1; i < pieces; i++) runs += dst[i] != dst[i - 1] + 1;

    /* Optional probe: can one vectored fixed-buffer read fill two
     * separate places of the registered buffer? Reports the result
     * code of one such read (bytes read, or a negative errno). */
    int vec_probe = 0, vec_probed = 0;
    if (getenv("RESTORE_PROBE_VEC") && !do_write && pieces >= 2) {
        struct iovec iov[2] = {
            { .iov_base = (void *)(uintptr_t)(base + dst[0] * piece), .iov_len = piece },
            { .iov_base = (void *)(uintptr_t)(base + dst[1] * piece), .iov_len = piece },
        };
        struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
        REQUIRE(sqe);
        io_uring_prep_readv_fixed(sqe, fd, iov, 2, 0, 0, 0);
        REQUIRE(io_uring_submit_and_wait(&ring, 1) >= 0);
        struct io_uring_cqe *cqe;
        REQUIRE(io_uring_wait_cqe(&ring, &cqe) == 0);
        vec_probe = cqe->res;
        vec_probed = 1;
        io_uring_cqe_seen(&ring, cqe);
    }

    double secs[MAX_REPEATS], cpus[MAX_REPEATS], bg_rate[MAX_REPEATS];
    uint64_t bg_issued = 0, bg_half = window / 2;
    unsigned bg_inflight = 0;
    unsigned *bg_free = malloc((bg_qd + 1) * sizeof(*bg_free)), bg_nfree = bg_qd;
    REQUIRE(bg_free);
    for (unsigned i = 0; i < bg_qd; i++) bg_free[i] = i;
#define BG_FLAG (1ULL << 63)
    uint64_t errors = 0, src_base = 0;
    int first_err = 0;
    for (unsigned rep = 0; rep < repeats; rep++) {
        /* Each repeat reads a different stored copy inside the window. */
        src_base = ((uint64_t)rep * seq) % (window - seq);
        src_base -= src_base % piece;
        uint64_t next = 0, done = 0, bg_done_bytes = 0;
        unsigned inflight = 0;
        double c0 = cpu_s();
        uint64_t t0 = now_ns();
        while (done < pieces) {
            /* Keep the second stream at its depth. */
            while (bg_nfree) {
                struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
                if (!sqe) break;
                unsigned slot = bg_free[--bg_nfree];
                void *addr = (void *)(uintptr_t)(base + pool + (uint64_t)slot * bg_piece);
                uint64_t off = bg_half + (bg_issued * bg_piece) % (bg_half - bg_piece);
                off -= off % 4096;
                io_uring_prep_read_fixed(sqe, fd, addr, bg_piece, off, 0);
                sqe->user_data = BG_FLAG | slot;
                bg_issued++; bg_inflight++;
            }
            while (next < pieces && inflight < qd) {
                struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
                if (!sqe) break;
                void *addr = (void *)(uintptr_t)(base + dst[next] * piece);
                if (do_write)
                    io_uring_prep_write_fixed(sqe, fd, addr, piece, src_base + next * piece, 0);
                else
                    io_uring_prep_read_fixed(sqe, fd, addr, piece, src_base + next * piece, 0);
                sqe->user_data = next;
                next++; inflight++;
            }
            if (submit_delay_ns) {
                uint64_t until = now_ns() + submit_delay_ns;
                while (now_ns() < until)
                    ;
            }
            int rc = io_uring_submit_and_wait(&ring, 1);
            if (rc < 0) { fprintf(stderr, "FAIL submit rc=%d\n", rc); return 1; }
            struct io_uring_cqe *cqe;
            while (io_uring_peek_cqe(&ring, &cqe) == 0) {
                if (cqe->user_data & BG_FLAG) {
                    if (cqe->res != (int)bg_piece) { errors++; if (!first_err) first_err = cqe->res; }
                    else bg_done_bytes += bg_piece;
                    bg_free[bg_nfree++] = (unsigned)(cqe->user_data & ~BG_FLAG);
                    bg_inflight--;
                } else {
                    if (cqe->res != (int)piece) { errors++; if (!first_err) first_err = cqe->res; }
                    inflight--; done++;
                }
                io_uring_cqe_seen(&ring, cqe);
            }
        }
        secs[rep] = (now_ns() - t0) / 1e9;
        cpus[rep] = cpu_s() - c0;
        bg_rate[rep] = bg_done_bytes / 1073741824.0 / secs[rep];
        /* Let the second stream drain before the next repeat. */
        while (bg_inflight) {
            struct io_uring_cqe *cqe;
            REQUIRE(io_uring_wait_cqe(&ring, &cqe) == 0);
            if (cqe->user_data & BG_FLAG) { bg_free[bg_nfree++] = (unsigned)(cqe->user_data & ~BG_FLAG); bg_inflight--; }
            io_uring_cqe_seen(&ring, cqe);
        }
    }

    /* Compare the pool with the drive for the last repeat. A profiling
     * run can skip this with RESTORE_NO_VERIFY=1. */
    uint64_t mismatches = 0, compared = 0;
    if (!getenv("RESTORE_NO_VERIFY")) {
        unsigned char *hostcopy = NULL;
        if (do_write) {
            hostcopy = ref;
        } else if (gpu) {
            hostcopy = malloc(pool);
            REQUIRE(hostcopy);
            REQUIRE(hipMemcpy(hostcopy, buf, pool, hipMemcpyDeviceToHost) == hipSuccess);
        } else {
            hostcopy = view;
        }
        void *tmp;
        REQUIRE(posix_memalign(&tmp, 4096, piece) == 0);
        for (uint64_t i = 0; i < pieces; i++) {
            ssize_t got = pread(fd, tmp, piece, src_base + i * piece);
            if (got != (ssize_t)piece) { mismatches++; continue; }
            mismatches += memcmp(tmp, hostcopy + dst[i] * piece, piece) != 0;
            compared++;
        }
        free(tmp);
        if (gpu && !do_write) free(hostcopy);
    }

    double sorted[MAX_REPEATS];
    memcpy(sorted, secs, repeats * sizeof(double));
    qsort(sorted, repeats, sizeof(double), cmp_dbl);
    double med = sorted[repeats / 2], cpu_med;
    memcpy(sorted, cpus, repeats * sizeof(double));
    qsort(sorted, repeats, sizeof(double), cmp_dbl);
    cpu_med = sorted[repeats / 2];
    printf("{\"dir\":\"%s\",\"kind\":\"%s\",\"piece\":%llu,\"qd\":%u,\"pattern\":\"%s\",\"pieces\":%llu,\"runs\":%llu,"
           "\"seq_bytes\":%llu,\"pool_bytes\":%llu,\"median_s\":%.4f,\"median_gib_s\":%.2f,\"cpu_median_s\":%.4f,"
           "\"errors\":%llu,\"first_error\":%d,\"compared\":%llu,\"mismatches\":%llu,\"register_ms\":%.3f,\"secs\":[",
           do_write ? "write" : "read", kind, (unsigned long long)piece, qd, pattern, (unsigned long long)pieces, (unsigned long long)runs,
           (unsigned long long)seq, (unsigned long long)pool, med, seq / 1073741824.0 / med, cpu_med,
           (unsigned long long)errors, first_err, (unsigned long long)compared, (unsigned long long)mismatches, reg_ms);
    for (unsigned i = 0; i < repeats; i++) printf("%s%.4f", i ? "," : "", secs[i]);
    printf("]");
    if (vec_probed) printf(",\"vectored_read_result\":%d", vec_probe);
    if (qos_fd >= 0) printf(",\"cpu_latency_us\":%d", qos_us);
    if (submit_delay_ns) printf(",\"submit_delay_ns\":%llu", (unsigned long long)submit_delay_ns);
    if (bg_qd) {
        memcpy(sorted, bg_rate, repeats * sizeof(double));
        qsort(sorted, repeats, sizeof(double), cmp_dbl);
        printf(",\"bg_piece\":%llu,\"bg_qd\":%u,\"bg_median_gib_s\":%.2f",
               (unsigned long long)bg_piece, bg_qd, sorted[repeats / 2]);
    }
    printf("}\n");
    io_uring_queue_exit(&ring);
    if (export_fd >= 0) close(export_fd);
    close(fd);
    if (qos_fd >= 0) close(qos_fd);
    if (gpu) hipFree(buf);
    return errors || mismatches ? 3 : 0;
}
