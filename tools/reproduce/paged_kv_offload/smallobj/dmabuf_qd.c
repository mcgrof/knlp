// SPDX-License-Identifier: MIT
/*
 * Whole-object I/O at a fixed queue depth against one raw spare NVMe
 * namespace, with one of three buffer kinds:
 *
 *   gpu   AMD GPU memory (HIP) exported as a dma-buf and registered
 *         with io_uring
 *   heap  system-heap dma-buf registered the same way (host RAM)
 *   host  ordinary registered host buffer (classic fixed buffer)
 *
 * Each operation moves one object of BS bytes between its own slice of
 * the buffer and a random BS-aligned offset inside the test window.
 * The tool keeps QD operations in flight until a time or byte limit,
 * then prints one JSON line. It checks sizes, not payload bytes;
 * restore_bench.c compares the bytes.
 *
 * The caller saves and restores the window and runs the device guard.
 *
 * Build, as one command:
 *   gcc -O2 -g -Wall -o dmabuf_qd dmabuf_qd.c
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

static uint64_t now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ULL + t.tv_nsec;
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

static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

int main(int argc, char **argv)
{
    if (argc != 10) {
        fprintf(stderr, "usage: %s gpu|heap|host read|write|rw BS QD WINDOW_BYTES SECONDS CAP_BYTES by-id serial\n", argv[0]);
        return 2;
    }
    const char *kind = argv[1], *pat = argv[2];
    uint64_t bs = strtoull(argv[3], NULL, 0);
    unsigned qd = strtoul(argv[4], NULL, 0);
    uint64_t window = strtoull(argv[5], NULL, 0);
    double seconds = atof(argv[6]);
    uint64_t cap = strtoull(argv[7], NULL, 0);
    int gpu = !strcmp(kind, "gpu"), heap = !strcmp(kind, "heap"), host = !strcmp(kind, "host");
    int do_read = !strcmp(pat, "read"), do_write = !strcmp(pat, "write"), do_rw = !strcmp(pat, "rw");
    REQUIRE(gpu || heap || host);
    REQUIRE(do_read || do_write || do_rw);
    REQUIRE(bs >= 4096 && bs % 4096 == 0 && bs <= (64ULL << 20));
    REQUIRE(qd >= 1 && qd <= 256);
    REQUIRE(window >= bs && window <= (64ULL << 30));
    uint64_t total = bs * qd;
    total = (total + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
    REQUIRE(total < (4094ULL << 20));

    int fd = open(argv[8], O_RDWR | O_DIRECT | O_CLOEXEC | O_EXCL);
    REQUIRE(fd >= 0);
    if (check_raw_identity(fd, argv[9]) != 0) {
        fprintf(stderr, "FAIL identity: the serial argument must equal PKV_RAW_SPARE_SERIAL and the serial of the device\n");
        return 1;
    }

    void *buf = NULL;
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
    } else {
        buf = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(buf != MAP_FAILED);
        madvise(buf, total, MADV_HUGEPAGE);
        memset(buf, 0x5a, total);
        base = (uintptr_t)buf;
    }

    struct io_uring ring;
    unsigned entries = 1;
    while (entries < qd) entries <<= 1;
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

    uint64_t slots = window / bs;
    size_t max_ops = 1 << 22, n = 0;
    uint64_t *lat = malloc(max_ops * sizeof(*lat));
    uint64_t *start = calloc(qd, sizeof(*start));
    REQUIRE(lat && start);
    uint64_t seed = 0x9e3779b97f4a7c15ULL ^ bs ^ ((uint64_t)qd << 32);
    uint64_t done_r = 0, done_w = 0, issued = 0, bytes_w_issued = 0, errors = 0;
    int first_err = 0;
    unsigned inflight = 0;
    uint64_t t0 = now_ns(), deadline = t0 + (uint64_t)(seconds * 1e9);
    int stop = 0;
    unsigned *free_slot = malloc(qd * sizeof(*free_slot));
    unsigned nfree = qd;
    for (unsigned i = 0; i < qd; i++) free_slot[i] = qd - 1 - i;

    while (!stop || inflight) {
        unsigned queued = 0;
        while (!stop && nfree) {
            if (now_ns() >= deadline || (cap && bytes_w_issued >= cap) || issued >= max_ops) { stop = 1; break; }
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            int w = do_write || (do_rw && ((seed >> 40) & 1));
            unsigned s = free_slot[--nfree];
            struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
            if (!sqe) { nfree++; break; }
            void *addr = (void *)(uintptr_t)(base + (uint64_t)s * bs);
            uint64_t off = (seed % slots) * bs;
            if (w) io_uring_prep_write_fixed(sqe, fd, addr, bs, off, 0);
            else io_uring_prep_read_fixed(sqe, fd, addr, bs, off, 0);
            sqe->user_data = ((uint64_t)s << 1) | (unsigned)w;
            start[s] = now_ns();
            issued++; queued++; inflight++;
            if (w) bytes_w_issued += bs;
        }
        if (queued || inflight) {
            int rc = io_uring_submit_and_wait(&ring, inflight ? 1 : 0);
            if (rc < 0) { fprintf(stderr, "FAIL submit rc=%d\n", rc); return 1; }
        }
        struct io_uring_cqe *cqe;
        while (io_uring_peek_cqe(&ring, &cqe) == 0) {
            unsigned s = cqe->user_data >> 1;
            int w = cqe->user_data & 1;
            uint64_t t = now_ns();
            if (cqe->res != (int)bs) { errors++; if (!first_err) first_err = cqe->res; }
            else { if (w) done_w++; else done_r++; if (n < max_ops) lat[n++] = t - start[s]; }
            io_uring_cqe_seen(&ring, cqe);
            free_slot[nfree++] = s;
            inflight--;
        }
    }
    uint64_t t1 = now_ns();
    double el = (t1 - t0) / 1e9;
    qsort(lat, n, sizeof(*lat), cmp_u64);
    double mean = 0;
    for (size_t i = 0; i < n; i++) mean += lat[i];
    mean = n ? mean / n : 0;
    printf("{\"kind\":\"%s\",\"pattern\":\"%s\",\"bs\":%llu,\"qd\":%u,\"window\":%llu,"
           "\"elapsed_s\":%.4f,\"reads\":%llu,\"writes\":%llu,\"errors\":%llu,\"first_error\":%d,"
           "\"read_mib_s\":%.1f,\"write_mib_s\":%.1f,\"objects_s\":%.1f,"
           "\"lat_us_mean\":%.1f,\"lat_us_p50\":%.1f,\"lat_us_p99\":%.1f,\"lat_us_max\":%.1f,"
           "\"register_ms\":%.3f,\"buffer_bytes\":%llu}\n",
           kind, pat, (unsigned long long)bs, qd, (unsigned long long)window, el,
           (unsigned long long)done_r, (unsigned long long)done_w, (unsigned long long)errors, first_err,
           done_r * bs / 1048576.0 / el, done_w * bs / 1048576.0 / el, (done_r + done_w) / el,
           mean / 1e3, n ? lat[n / 2] / 1e3 : 0, n ? lat[(size_t)(n * 0.99)] / 1e3 : 0, n ? lat[n - 1] / 1e3 : 0,
           reg_ms, (unsigned long long)total);
    io_uring_queue_exit(&ring);
    if (export_fd >= 0) close(export_fd);
    close(fd);
    if (gpu) hipFree(buf);
    return errors ? 3 : 0;
}
