// SPDX-License-Identifier: MIT
/*
 * Cost of one register, read, release cycle of a dma-buf registered
 * buffer against a raw spare NVMe namespace.
 *
 * A program that registers a buffer for each load, as an expert-pool
 * or weight loader may, pays this cycle every time. The tool repeats:
 * register the buffer with io_uring, read one piece into it, release
 * the registration. It times the three steps. It only reads.
 *
 * Buffer kinds:
 *   gpu   AMD GPU memory (HIP) exported as a dma-buf
 *   heap  system-heap dma-buf (host RAM)
 *   host  ordinary host buffer, registered the classic way
 *
 * Usage: regcycle gpu|heap|host BUFFER_BYTES PIECE CYCLES by-id serial
 *
 * Build, as one command:
 *   gcc -O2 -g -Wall -o regcycle regcycle.c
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
#define MAX_CYCLES 4096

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

static int cmp_dbl(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static void stats(const char *name, double *v, unsigned n)
{
    qsort(v, n, sizeof(*v), cmp_dbl);
    double sum = 0;
    for (unsigned i = 0; i < n; i++) sum += v[i];
    printf("\"%s_ms\":{\"median\":%.4f,\"mean\":%.4f,\"p99\":%.4f,\"max\":%.4f,\"min\":%.4f},",
           name, v[n / 2], sum / n, v[(unsigned)(n * 0.99)], v[n - 1], v[0]);
}

int main(int argc, char **argv)
{
    if (argc != 7) {
        fprintf(stderr, "usage: %s gpu|heap|host BUFFER_BYTES PIECE CYCLES by-id serial\n", argv[0]);
        return 2;
    }
    const char *kind = argv[1];
    uint64_t total = strtoull(argv[2], NULL, 0);
    uint64_t piece = strtoull(argv[3], NULL, 0);
    unsigned cycles = strtoul(argv[4], NULL, 0);
    int gpu = !strcmp(kind, "gpu"), heap = !strcmp(kind, "heap"), host = !strcmp(kind, "host");
    REQUIRE(gpu || heap || host);
    REQUIRE(total % (2ULL << 20) == 0 && total < (4094ULL << 20));
    REQUIRE(piece >= 4096 && piece % 4096 == 0 && piece <= total);
    REQUIRE(cycles >= 1 && cycles <= MAX_CYCLES);

    int fd = open(argv[5], O_RDONLY | O_DIRECT | O_CLOEXEC | O_EXCL);
    REQUIRE(fd >= 0);
    if (check_raw_identity(fd, argv[6]) != 0) {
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
    REQUIRE(io_uring_queue_init(8, &ring, 0) == 0);
    static double reg[MAX_CYCLES], rd[MAX_CYCLES], rel[MAX_CYCLES], cyc[MAX_CYCLES];
    int errors = 0, first_err = 0;
    uint64_t t_all = now_ns();
    for (unsigned i = 0; i < cycles; i++) {
        uint64_t t0 = now_ns();
        if (host) {
            struct iovec iov = { .iov_base = buf, .iov_len = total };
            REQUIRE(io_uring_register_buffers(&ring, &iov, 1) == 0);
        } else {
            struct rsrc_register r = { .nr = 1, .flags = 1 };
            REQUIRE(reg_call(ring.ring_fd, 15, &r, sizeof(r)) == 0);
            struct regbuf_desc desc = { .type = 2, .dmabuf_fd = export_fd, .target_fd = fd };
            struct rsrc_update2 up = { .offset = 0, .flags = 2, .data = (uintptr_t)&desc, .nr = 1 };
            int rc = reg_call(ring.ring_fd, 16, &up, sizeof(up));
            if (rc != 1) { fprintf(stderr, "FAIL dmabuf register rc=%d cycle=%u\n", rc, i); return 1; }
        }
        uint64_t t1 = now_ns();
        struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
        REQUIRE(sqe);
        io_uring_prep_read_fixed(sqe, fd, (void *)(uintptr_t)base, piece, (uint64_t)i * piece % (1ULL << 30), 0);
        REQUIRE(io_uring_submit_and_wait(&ring, 1) >= 0);
        struct io_uring_cqe *cqe;
        REQUIRE(io_uring_wait_cqe(&ring, &cqe) == 0);
        if (cqe->res != (int)piece) { errors++; if (!first_err) first_err = cqe->res; }
        io_uring_cqe_seen(&ring, cqe);
        uint64_t t2 = now_ns();
        REQUIRE(io_uring_unregister_buffers(&ring) == 0);
        uint64_t t3 = now_ns();
        reg[i] = (t1 - t0) / 1e6; rd[i] = (t2 - t1) / 1e6; rel[i] = (t3 - t2) / 1e6; cyc[i] = (t3 - t0) / 1e6;
    }
    double total_s = (now_ns() - t_all) / 1e9;
    printf("{\"kind\":\"%s\",\"buffer_bytes\":%llu,\"piece\":%llu,\"cycles\":%u,\"errors\":%d,\"first_error\":%d,",
           kind, (unsigned long long)total, (unsigned long long)piece, cycles, errors, first_err);
    stats("register", reg, cycles);
    stats("read", rd, cycles);
    stats("release", rel, cycles);
    stats("cycle", cyc, cycles);
    printf("\"total_s\":%.4f}\n", total_s);
    io_uring_queue_exit(&ring);
    if (export_fd >= 0) close(export_fd);
    close(fd);
    if (gpu) hipFree(buf);
    return errors ? 3 : 0;
}
