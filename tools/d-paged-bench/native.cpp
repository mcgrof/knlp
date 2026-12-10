// CPU/POSIX analogues of fragmented KV transfer strategies. The default
// build measures host memory and regular files only. Optional parts add
// io_uring queue depth and DMA-BUF destinations, including GPU memory.
// Build: g++ -O2 -std=c++17 -Wall -Wextra -Werror native.cpp -o native
//   -DDPB_URING -luring                    --io uring, --dest dmabuf-heap
//   -DDPB_GPU_HIP -lamdhip64 -lhsa-runtime64 -lhiprtc -pthread
//                                          --dest dmabuf-gpu on AMD (needs DPB_URING),
//                                          --dest gpu-via-host, --gpu-keepalive-us
//   -DDPB_GPU_PROVIDER='"file.h"'          another GPU memory provider
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <thread>
#ifdef __linux__
#include <sys/vfs.h>
#endif
#include <time.h>
#include <unistd.h>
#include <vector>
#ifdef DPB_URING
#include <liburing.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#endif

// GPU memory providers. A provider defines struct GpuMemory: it allocates
// GPU memory, exports it as one DMA-BUF, and can fill it, copy it to the
// host and scatter fragments inside it. It can also pin host memory and
// queue driver copies from it, for the route through host staging. A
// provider that defines DPB_GPU_PULSE and struct GpuPulse (one small GPU
// fill with its wait) gives the build --gpu-keepalive-us.
#if defined(DPB_GPU_PROVIDER)
// The header defines struct GpuMemory with the interface of the built-in one.
#include DPB_GPU_PROVIDER
#define DPB_HAVE_GPU 1
#elif defined(DPB_GPU_HIP)
#define __HIP_PLATFORM_AMD__
#include <hip/hip_runtime_api.h>
#include <hip/hiprtc.h>
#include <hsa/hsa_ext_amd.h>
namespace {
#define DPB_HAVE_GPU 1
// One block of threads copies one fragment, 8 bytes per step.
const char *scatter_source =
    "extern \"C\" __global__ void dpb_scatter(const unsigned long long *src,\n"
    "    unsigned long long *dst, const unsigned long long *map,\n"
    "    unsigned long long words) {\n"
    "  const unsigned long long *s = src + (unsigned long long)blockIdx.x * words;\n"
    "  unsigned long long *d = dst + map[blockIdx.x] * words;\n"
    "  for (unsigned long long i = threadIdx.x; i < words; i += blockDim.x) d[i] = s[i];\n"
    "}\n";

// GPU memory of an AMD GPU, exported as one DMA-BUF.
struct GpuMemory {
  void *base = nullptr;
  int fd = -1;
  size_t bytes;
  bool kernel;
  hipModule_t module = nullptr;
  hipFunction_t function = nullptr;
  void *map_device = nullptr;
  size_t map_capacity = 0;
  std::vector<char> code;
  static const char *provider() { return "hip"; }
  static void check(hipError_t rc, const char *what) {
    if (rc != hipSuccess)
      throw std::runtime_error(std::string("HIP ") + what + ": " + hipGetErrorString(rc));
  }
  GpuMemory(size_t n, bool use_kernel) : bytes(n), kernel(use_kernel) {
    check(hipInit(0), "init");
    check(hipSetDevice(0), "select device 0");
    check(hipMalloc(&base, bytes), "allocate");
    check(hipMemset(base, 0xa5, bytes), "clear");
    check(hipDeviceSynchronize(), "synchronize");
    uint64_t offset = 0;
    if (hsa_amd_portable_export_dmabuf(base, bytes, &fd, &offset) != HSA_STATUS_SUCCESS || offset)
      throw std::runtime_error("export of GPU memory as a DMA-BUF failed");
    if (!kernel) return;
    hiprtcProgram program = nullptr;
    if (hiprtcCreateProgram(&program, scatter_source, "dpb_scatter.cu", 0, nullptr, nullptr) != HIPRTC_SUCCESS)
      throw std::runtime_error("create the scatter kernel program");
    if (hiprtcCompileProgram(program, 0, nullptr) != HIPRTC_SUCCESS) {
      size_t log_size = 0;
      (void)hiprtcGetProgramLogSize(program, &log_size);
      std::string log(log_size, '\0');
      if (log_size) (void)hiprtcGetProgramLog(program, log.data());
      throw std::runtime_error("compile the scatter kernel: " + log);
    }
    size_t code_size = 0;
    if (hiprtcGetCodeSize(program, &code_size) != HIPRTC_SUCCESS)
      throw std::runtime_error("size of the scatter kernel");
    code.resize(code_size);
    if (hiprtcGetCode(program, code.data()) != HIPRTC_SUCCESS)
      throw std::runtime_error("code of the scatter kernel");
    (void)hiprtcDestroyProgram(&program);
    check(hipModuleLoadData(&module, code.data()), "load the scatter kernel");
    check(hipModuleGetFunction(&function, module, "dpb_scatter"), "find the scatter kernel");
  }
  ~GpuMemory() {
    if (map_device) (void)hipFree(map_device);
    if (module) (void)hipModuleUnload(module);
    if (fd >= 0) (void)hsa_amd_portable_close_dmabuf(fd);
    if (base) (void)hipFree(base);
  }
  GpuMemory(const GpuMemory &) = delete;
  GpuMemory &operator=(const GpuMemory &) = delete;
  int dmabuf_fd() const { return fd; }
  void fill(size_t offset, size_t n, unsigned char value) {
    check(hipMemset(static_cast<char *>(base) + offset, value, n), "fill");
    check(hipDeviceSynchronize(), "synchronize");
  }
  void download(unsigned char *host, size_t offset, size_t n) {
    check(hipMemcpy(host, static_cast<char *>(base) + offset, n, hipMemcpyDeviceToHost), "download");
  }
  // Pin host memory, so that the driver copies from it without a bounce.
  void pin(void *host, size_t n) {
    check(hipHostRegister(host, n, hipHostRegisterDefault), "pin host memory");
  }
  void unpin(void *host) { (void)hipHostUnregister(host); }
  // Queue one copy from host memory to the same offset in GPU memory.
  void upload(const unsigned char *host, size_t offset, size_t n) {
    check(hipMemcpyAsync(static_cast<char *>(base) + offset, host, n, hipMemcpyHostToDevice, nullptr),
          "upload");
  }
  void synchronize() { check(hipDeviceSynchronize(), "synchronize"); }
  // Copy n fragments from the staging area to their slots; returns launches.
  uint64_t scatter(size_t staging_offset, const uint64_t *map, size_t n, size_t fragment) {
    if (!n) return 0;
    char *b = static_cast<char *>(base);
    if (!kernel) {
      for (size_t j = 0; j < n; ++j)
        check(hipMemcpyAsync(b + map[j] * fragment, b + staging_offset + j * fragment, fragment,
                             hipMemcpyDeviceToDevice, nullptr), "device copy");
      check(hipDeviceSynchronize(), "synchronize");
      return 0;
    }
    if (n > map_capacity) {
      if (map_device) check(hipFree(map_device), "free the slot table");
      map_device = nullptr;
      check(hipMalloc(&map_device, n * sizeof(uint64_t)), "allocate the slot table");
      map_capacity = n;
    }
    check(hipMemcpy(map_device, map, n * sizeof(uint64_t), hipMemcpyHostToDevice), "upload the slot table");
    void *src = b + staging_offset;
    void *dst = b;
    unsigned long long words = fragment / 8;
    void *args[] = {&src, &dst, &map_device, &words};
    uint64_t launches = 0;
    // A grid dimension is limited; launch in parts for very many fragments.
    const size_t part = size_t{1} << 30;
    for (size_t first = 0; first < n; first += part) {
      size_t count = std::min(part, n - first);
      void *part_src = b + staging_offset + first * fragment;
      void *part_map = static_cast<char *>(map_device) + first * sizeof(uint64_t);
      args[0] = &part_src;
      args[2] = &part_map;
      check(hipModuleLaunchKernel(function, static_cast<unsigned>(count), 1, 1,
                                  static_cast<unsigned>(std::min<unsigned long long>(words, 256)), 1, 1,
                                  0, nullptr, args, nullptr), "launch the scatter kernel");
      ++launches;
    }
    (void)src;
    check(hipDeviceSynchronize(), "synchronize");
    return launches;
  }
};

// One small GPU fill with its wait, on a stream of its own, for the
// keepalive thread. The thread that creates it is the thread that uses it.
#define DPB_GPU_PULSE 1
struct GpuPulse {
  void *memory = nullptr;
  hipStream_t stream = nullptr;
  GpuPulse() {
    GpuMemory::check(hipInit(0), "init");
    GpuMemory::check(hipSetDevice(0), "select device 0");
    GpuMemory::check(hipMalloc(&memory, 4096), "allocate");
    GpuMemory::check(hipStreamCreate(&stream), "create a stream");
  }
  ~GpuPulse() {
    if (stream) (void)hipStreamDestroy(stream);
    if (memory) (void)hipFree(memory);
  }
  GpuPulse(const GpuPulse &) = delete;
  GpuPulse &operator=(const GpuPulse &) = delete;
  void fire() {
    GpuMemory::check(hipMemsetAsync(memory, 0x5a, 4096, stream), "fill");
    GpuMemory::check(hipStreamSynchronize(stream), "wait for the fill");
  }
};
} // namespace
#endif

namespace {
constexpr size_t alignment = 4096;
constexpr size_t max_bytes = size_t{2} * 1024 * 1024 * 1024;
constexpr size_t huge = size_t{2} * 1024 * 1024;
// The development kernel refuses a DMA-BUF of 4 GiB or more.
constexpr size_t max_dmabuf = size_t{4094} * 1024 * 1024;
struct Config {
  size_t bytes = 16 * 1024 * 1024;
  size_t fragment = 4096;
  size_t block = 65536;
  size_t max_read = 4 * 1024 * 1024;
  double active_fraction = 1;
  std::string selection = "random";
  size_t iterations = 3;
  uint64_t seed = 1;
  std::string directory = "/tmp";
  bool direct = false;
  bool drop = false;
  bool memory = false;
  std::string io = "sync";
  size_t queue_depth = 1;
  std::string dest = "host";
  std::string order = "random";
  std::string descriptor_reads = "vector";
  std::string gpu_scatter = "kernel";
  // When a host-staged destination copies to GPU memory: after the last
  // read, or for each read as soon as it completes.
  std::string upload_order = "after";
  bool reuse_blocks = false;
  size_t spoil = 32 * 1024 * 1024;
  size_t idle_ms = 0;
  // Period of a small GPU fill that runs beside the whole cell; 0 is none.
  size_t keepalive_us = 0;
  // A block device statistics file, to count the requests of each run.
  std::string stat_path;
  // A source file that stays after the run, so that a later run can read it.
  std::string source_file;
  // Paced mode: restores of one path at an offered rate for a set time.
  double pace_gib_s = 0;
  size_t pace_seconds = 0;
  size_t pace_regions = 8;
  std::string pace_path = "descriptor";
  bool paced() const { return pace_seconds > 0; }
  // Direct reads use fresh blocks for every timed run unless told otherwise.
  bool cold() const { return direct && !reuse_blocks; }
  bool dmabuf() const { return dest == "dmabuf-heap" || dest == "dmabuf-gpu"; }
  bool pipelined() const { return upload_order == "pipelined"; }
  size_t regions() const { return paced() ? pace_regions : cold() ? 3 : 1; }
  size_t file_bytes() const { return regions() * bytes + (cold() ? spoil : 0); }
};

[[noreturn]] void fail_errno(const std::string &what) {
  throw std::runtime_error(what + ": " + std::strerror(errno));
}

struct Buffer {
  unsigned char *data = nullptr;
  size_t size;
  explicit Buffer(size_t n) : size(n) {
    if (posix_memalign(reinterpret_cast<void **>(&data), alignment,
                       std::max(n, alignment)) != 0)
      throw std::runtime_error("aligned allocation failed");
  }
  ~Buffer() { std::free(data); }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
};

// By default this file is private, newly created, and removed on exit. Never
// accept a raw device as a target, and never write to a file that exists.
// --source-file names a file that stays: it is created and filled if it does
// not exist, and only read if it does.
struct TempFile {
  int fd = -1;
  bool memory_backed = false;
  bool existing = false;
  explicit TempFile(const Config &c) {
    struct stat st {};
    if (!c.source_file.empty()) {
      fd = open(c.source_file.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
      if (fd < 0 && errno == EEXIST) {
        // Read only: nothing in an existing file is ever changed. Its bytes
        // are checked by the first verified run.
        fd = open(c.source_file.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) fail_errno("open the source file");
        if (fstat(fd, &st) != 0) fail_errno("stat the source file");
        if (!S_ISREG(st.st_mode) || static_cast<size_t>(st.st_size) != c.file_bytes()) {
          close(fd);
          fd = -1;
          throw std::runtime_error("--source-file exists and is not a regular file of " +
                                   std::to_string(c.file_bytes()) + " bytes for this geometry");
        }
        existing = true;
      } else if (fd < 0) fail_errno("create the source file");
    } else {
      if (stat(c.directory.c_str(), &st) != 0) fail_errno("stat directory");
      if (!S_ISDIR(st.st_mode))
        throw std::runtime_error("--directory must name a directory");
      std::string name = c.directory + "/d-paged-bench-XXXXXX";
      std::vector<char> path(name.begin(), name.end());
      path.push_back('\0');
      fd = mkstemp(path.data());
      if (fd < 0) fail_errno("create temporary benchmark file");
      // An open unlinked file survives until its descriptor is closed; a crash
      // cannot leave a named benchmark file behind.
      if (unlink(path.data()) != 0) {
        int saved = errno;
        close(fd);
        fd = -1;
        errno = saved;
        fail_errno("unlink temporary benchmark file");
      }
    }
#ifdef __linux__
    struct statfs fs {};
    if (fstatfs(fd, &fs) != 0) {
      int saved = errno;
      close(fd);
      fd = -1;
      errno = saved;
      fail_errno("inspect benchmark filesystem");
    }
    memory_backed = (static_cast<unsigned long>(fs.f_type) == 0x01021994UL ||
                     static_cast<unsigned long>(fs.f_type) == 0x858458f6UL);
    if (c.direct && memory_backed) {
      close(fd);
      fd = -1;
      throw std::runtime_error("O_DIRECT on tmpfs/ramfs is not a storage test; select a storage-backed directory");
    }
#endif
  }
  ~TempFile() { if (fd >= 0) close(fd); }
  TempFile(const TempFile &) = delete;
  TempFile &operator=(const TempFile &) = delete;
};

uint64_t parse_uint(const std::string &s) {
  if (s.empty() || s[0] == '-') throw std::runtime_error("expected a nonnegative integer");
  size_t end = 0;
  auto value = std::stoull(s, &end);
  if (end != s.size()) throw std::runtime_error("integer arguments use decimal bytes, without suffixes");
  return value;
}

Config parse(int argc, char **argv) {
  Config c;
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    if (key == "--help") {
      std::cout << "Usage: native [--bytes N] [--fragment-bytes N] [--block-bytes N]\n"
                   "  [--max-read-bytes N] [--active-fraction F] [--selection random|clustered]\n"
                   "  [--iterations N] [--seed N] [--directory DIR | --source-file FILE]\n"
                   "  [--direct | --drop-cache-hint | --memory]\n"
                   "  [--order random|rotate] [--reuse-blocks] [--spoil-bytes N]\n"
                   "  [--idle-ms N] [--blockdev-stat /sys/block/DEV/stat]\n"
                   "  [--pace-gib-s R --pace-seconds T [--pace-path descriptor|staged|block]\n"
                   "   [--pace-regions N]]\n"
                   "  [--io sync|uring] [--queue-depth N]\n"
                   "  [--dest host|dmabuf-heap|dmabuf-gpu|gpu-via-host]\n"
                   "  [--descriptor-reads vector|single] [--gpu-scatter kernel|memcpy]\n"
                   "  [--upload-order after|pipelined] [--gpu-keepalive-us N]\n"
                   "Defaults: 16 MiB, 4096-byte fragments, 65536-byte blocks,\n"
                   "all fragments, random selection, 3 iterations, seed 1.\n"
                   "Buffered mode measures a warm page-cache replay. --direct fails\n"
                   "if unavailable; --drop-cache-hint is advisory, not a cold-cache guarantee.\n"
                   "With --direct each path reads its own copy of the data, each\n"
                   "repetition selects new fragments, and unrelated blocks are read\n"
                   "before each timed run, so no path reads blocks that were read\n"
                   "just before. --reuse-blocks restores one shared copy and one\n"
                   "selection; drives can answer such repeated reads much faster.\n"
                   "--idle-ms waits before each timed run, for a drive that was idle.\n"
                   "--source-file keeps the data in the named file: the file is created\n"
                   "and filled when it does not exist, and only read when it does.\n"
                   "--blockdev-stat reads the named statistics file around each timed\n"
                   "run and reports the read requests and bytes that the device\n"
                   "completed; other readers of the same device are counted too.\n"
                   "--pace-gib-s with --pace-seconds runs one path as a stream of\n"
                   "restores at an offered rate of useful bytes and reports the\n"
                   "achieved rate and the time of each restore from its due time.\n"
                   "--io uring keeps --queue-depth reads in flight (needs a build\n"
                   "with -DDPB_URING). --dest dmabuf-heap and dmabuf-gpu read with\n"
                   "io_uring straight into a registered DMA-BUF and need --direct,\n"
                   "--io uring and a kernel with that interface.\n"
                   "--dest gpu-via-host reads into pinned host memory as --dest host\n"
                   "does and then copies to GPU memory with one driver copy for each\n"
                   "read unit; it needs a build with a GPU memory provider.\n"
                   "--upload-order after starts those copies when the last read is\n"
                   "complete, as an engine that reads everything first. pipelined\n"
                   "starts the copy of each read unit when its read completes, beside\n"
                   "the later reads.\n"
                   "--gpu-keepalive-us fills 4 KiB of GPU memory every N microseconds\n"
                   "in a second thread for the whole cell, with any destination, so\n"
                   "that the GPU is never without work for long. Some GPUs take longer\n"
                   "for the first read or kernel after a time without work. The CPU\n"
                   "times of such a cell include that thread. It needs the AMD build.\n"
                   "The dataset is limited to 2 GiB; output contains no device identity.\n";
      std::exit(0);
    }
    if (key == "--direct") { c.direct = true; continue; }
    if (key == "--drop-cache-hint") { c.drop = true; continue; }
    if (key == "--memory") { c.memory = true; continue; }
    if (key == "--reuse-blocks") { c.reuse_blocks = true; continue; }
    if (i + 1 >= argc) throw std::runtime_error("missing value for " + key);
    std::string value = argv[++i];
    if (key == "--bytes") c.bytes = parse_uint(value);
    else if (key == "--fragment-bytes") c.fragment = parse_uint(value);
    else if (key == "--block-bytes") c.block = parse_uint(value);
    else if (key == "--max-read-bytes") c.max_read = parse_uint(value);
    else if (key == "--iterations") c.iterations = parse_uint(value);
    else if (key == "--seed") c.seed = parse_uint(value);
    else if (key == "--queue-depth") c.queue_depth = parse_uint(value);
    else if (key == "--spoil-bytes") c.spoil = parse_uint(value);
    else if (key == "--idle-ms") c.idle_ms = parse_uint(value);
    else if (key == "--gpu-keepalive-us") c.keepalive_us = parse_uint(value);
    else if (key == "--pace-seconds") c.pace_seconds = parse_uint(value);
    else if (key == "--pace-regions") c.pace_regions = parse_uint(value);
    else if (key == "--pace-path") c.pace_path = value;
    else if (key == "--pace-gib-s") {
      size_t end = 0;
      c.pace_gib_s = std::stod(value, &end);
      if (end != value.size()) throw std::runtime_error("invalid pace rate");
    }
    else if (key == "--directory") c.directory = value;
    else if (key == "--blockdev-stat") c.stat_path = value;
    else if (key == "--source-file") c.source_file = value;
    else if (key == "--selection") c.selection = value;
    else if (key == "--io") c.io = value;
    else if (key == "--dest") c.dest = value;
    else if (key == "--order") c.order = value;
    else if (key == "--descriptor-reads") c.descriptor_reads = value;
    else if (key == "--gpu-scatter") c.gpu_scatter = value;
    else if (key == "--upload-order") c.upload_order = value;
    else if (key == "--active-fraction") {
      size_t end = 0;
      c.active_fraction = std::stod(value, &end);
      if (end != value.size()) throw std::runtime_error("invalid active fraction");
    } else throw std::runtime_error("unknown option: " + key);
  }
  if (!c.bytes || c.bytes > max_bytes || c.fragment < 64 || c.fragment > c.bytes ||
      c.bytes % c.fragment || c.block < c.fragment || c.block % c.fragment ||
      c.block > max_bytes)
    throw std::runtime_error("require 0 < bytes <= 2 GiB, fragment >= 64, bytes divisible by fragment, and block a positive fragment multiple <= 2 GiB");
  if (!std::isfinite(c.active_fraction) || c.active_fraction < 0 || c.active_fraction > 1)
    throw std::runtime_error("active fraction must be between 0 and 1");
  if (c.max_read < c.fragment || c.max_read > max_bytes || c.max_read % c.fragment)
    throw std::runtime_error("max read size must be a fragment multiple, at least one fragment and at most 2 GiB");
  if (!c.iterations || c.iterations > 10000)
    throw std::runtime_error("iterations must be between 1 and 10000");
  if (c.selection != "random" && c.selection != "clustered")
    throw std::runtime_error("selection must be random or clustered");
  if (c.bytes / c.fragment > 16 * 1024 * 1024)
    throw std::runtime_error("too many fragments; maximum is 16 million");
  if ((c.memory && (c.direct || c.drop)) || (c.direct && c.drop))
    throw std::runtime_error("--memory, --direct and --drop-cache-hint are mutually exclusive");
  if (c.direct && (c.bytes % alignment || c.fragment % alignment || c.block % alignment))
    throw std::runtime_error("direct I/O requires byte counts and fragment/block sizes aligned to 4096 bytes");
  if (c.order != "random" && c.order != "rotate")
    throw std::runtime_error("order must be random or rotate");
  if (c.io != "sync" && c.io != "uring")
    throw std::runtime_error("io must be sync or uring");
  if (c.dest != "host" && c.dest != "dmabuf-heap" && c.dest != "dmabuf-gpu" && c.dest != "gpu-via-host")
    throw std::runtime_error("dest must be host, dmabuf-heap, dmabuf-gpu or gpu-via-host");
  if (c.descriptor_reads != "vector" && c.descriptor_reads != "single")
    throw std::runtime_error("descriptor-reads must be vector or single");
  if (c.gpu_scatter != "kernel" && c.gpu_scatter != "memcpy")
    throw std::runtime_error("gpu-scatter must be kernel or memcpy");
  if (c.upload_order != "after" && c.upload_order != "pipelined")
    throw std::runtime_error("upload-order must be after or pipelined");
  if (c.pipelined() && c.dest != "gpu-via-host")
    throw std::runtime_error("--upload-order pipelined applies to --dest gpu-via-host");
  if (!c.queue_depth || c.queue_depth > 4096)
    throw std::runtime_error("queue depth must be between 1 and 4096");
  if (c.io == "sync" && c.queue_depth != 1)
    throw std::runtime_error("--queue-depth above 1 needs --io uring");
  if (c.io == "sync" && c.descriptor_reads != "vector")
    throw std::runtime_error("--descriptor-reads single needs --io uring");
  if (c.memory && (c.io != "sync" || c.dest != "host"))
    throw std::runtime_error("--memory performs no I/O; it excludes --io uring and every destination but host");
  if (c.reuse_blocks && !c.direct)
    throw std::runtime_error("--reuse-blocks applies to --direct only");
  if (c.spoil % alignment || c.spoil > max_bytes)
    throw std::runtime_error("spoil bytes must be a multiple of 4096 and at most 2 GiB");
  if ((!c.stat_path.empty() || !c.source_file.empty()) && c.memory)
    throw std::runtime_error("--blockdev-stat and --source-file apply to file reads");
  if (!c.source_file.empty() && c.drop)
    throw std::runtime_error("--source-file excludes --drop-cache-hint");
  if (c.idle_ms > 10000 || (c.idle_ms && c.memory))
    throw std::runtime_error("idle time is at most 10000 ms and applies to file reads");
  if (c.pace_path != "descriptor" && c.pace_path != "staged" && c.pace_path != "block")
    throw std::runtime_error("pace-path must be descriptor, staged or block");
  if ((c.pace_gib_s > 0) != (c.pace_seconds > 0))
    throw std::runtime_error("--pace-gib-s and --pace-seconds go together");
  if (c.paced() && (c.memory || !std::isfinite(c.pace_gib_s) || c.pace_seconds > 3600 ||
                    !c.pace_regions || c.pace_regions > 4096 || c.active_fraction <= 0))
    throw std::runtime_error("paced mode reads a file for at most 3600 s over 1 to 4096 regions, with a selection");
  if (c.paced() && c.pace_regions * c.bytes > size_t{64} * 1024 * 1024 * 1024)
    throw std::runtime_error("paced mode: regions times bytes must stay within 64 GiB");
  if (c.dmabuf() && (c.io != "uring" || !c.direct))
    throw std::runtime_error("a DMA-BUF destination needs --io uring and --direct; it has no buffered path");
  if (c.dmabuf() && c.fragment % 8)
    throw std::runtime_error("a DMA-BUF destination needs fragments that are a multiple of 8 bytes");
#ifndef DPB_URING
  if (c.io == "uring")
    throw std::runtime_error("this build has no io_uring support; rebuild with -DDPB_URING -luring");
#endif
  if (c.keepalive_us && (c.keepalive_us < 50 || c.keepalive_us > 1000000 || c.paced()))
    throw std::runtime_error("the GPU keepalive period is 50 to 1000000 microseconds, and it does not apply to paced mode");
#ifndef DPB_GPU_PULSE
  if (c.keepalive_us)
    throw std::runtime_error("this build has no GPU keepalive; rebuild with -DDPB_GPU_HIP");
#endif
  return c;
}

unsigned char byte_at(size_t offset) {
  // Depends on the fragment address as well as the within-fragment offset.
  uint64_t x = offset * UINT64_C(0x9e3779b97f4a7c15);
  x ^= x >> 29;
  x *= UINT64_C(0xbf58476d1ce4e5b9);
  return static_cast<unsigned char>((x ^ (x >> 32)) & 255);
}

uint64_t mix(uint64_t a, uint64_t b) {
  uint64_t x = a + UINT64_C(0x9e3779b97f4a7c15) * (b + 1);
  x ^= x >> 30;
  x *= UINT64_C(0xbf58476d1ce4e5b9);
  x ^= x >> 27;
  x *= UINT64_C(0x94d049bb133111eb);
  return x ^ (x >> 31);
}

// Every region holds the same logical bytes. The last part is scratch data
// that only the read before each timed run touches.
void enable_direct(int fd, const Config &c) {
  if (!c.direct) return;
#ifdef O_DIRECT
  int flags = fcntl(fd, F_GETFL);
  if (flags < 0 || fcntl(fd, F_SETFL, flags | O_DIRECT) != 0)
    fail_errno("enable O_DIRECT (no buffered fallback)");
#else
  throw std::runtime_error("O_DIRECT is unavailable on this platform");
#endif
}

void initialize_file(int fd, const Config &c) {
  Buffer chunk(1024 * 1024);
  const size_t total = c.file_bytes();
  for (size_t off = 0; off < total;) {
    size_t n = std::min(chunk.size, total - off);
    for (size_t j = 0; j < n; ++j) chunk.data[j] = byte_at((off + j) % c.bytes);
    size_t done = 0;
    while (done < n) {
      ssize_t written = pwrite(fd, chunk.data + done, n - done, off + done);
      if (written < 0 && errno == EINTR) continue;
      if (written <= 0) fail_errno("initialize benchmark file");
      done += static_cast<size_t>(written);
    }
    off += n;
  }
  if (fsync(fd) != 0) fail_errno("fsync benchmark file");
  enable_direct(fd, c);
}

struct Run { size_t first, count; };

void shuffle_ids(std::vector<size_t> &ids, std::mt19937_64 &rng) {
  // Explicit Fisher-Yates avoids implementation-dependent std::shuffle output.
  for (size_t n = ids.size(); n > 1; --n)
    std::swap(ids[n - 1], ids[static_cast<size_t>(rng() % n)]);
}

std::vector<Run> runs(const std::vector<size_t> &ids, size_t max_count) {
  std::vector<Run> out;
  for (size_t id : ids) {
    if (!out.empty() && out.back().first + out.back().count == id &&
        out.back().count < max_count) ++out.back().count;
    else out.push_back({id, 1});
  }
  return out;
}

struct Sample {
  double wall_ms = 0;
  double cpu_ms = 0;
  uint64_t read_bytes = 0;
  uint64_t syscalls = 0;
  uint64_t submissions = 0;
  uint64_t descriptors = 0;
  uint64_t memcpy_calls = 0;
  uint64_t memcpy_bytes = 0;
  uint64_t kernel_launches = 0;
  // Driver copies from host staging to GPU memory, and the time they took.
  uint64_t upload_calls = 0;
  uint64_t upload_bytes = 0;
  double upload_ms = 0;
  // The part of upload_ms after the last copy call: the wait for the driver.
  double upload_wait_ms = 0;
  uint64_t checksum = 0;
  uint64_t selected = 0;
  uint64_t touched = 0;
  // Read requests and bytes that the block device completed, if asked.
  int64_t device_reads = -1;
  int64_t device_bytes = -1;
  int position = -1;
  int after = -1;
};

void read_all(int fd, unsigned char *dst, size_t n, size_t offset, Sample &s) {
  size_t done = 0;
  while (done < n) {
    ++s.syscalls;
    ++s.submissions;
    ssize_t got = pread(fd, dst + done, n - done, static_cast<off_t>(offset + done));
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) fail_errno("pread (no I/O mode fallback)");
    if (got == 0) throw std::runtime_error("unexpected short file / EOF");
    done += static_cast<size_t>(got);
    s.read_bytes += static_cast<size_t>(got);
  }
}

void read_vector(int fd, std::vector<iovec> &iov, size_t offset, Sample &s) {
  size_t head = 0;
  while (head < iov.size()) {
    ++s.syscalls;
    ++s.submissions;
    s.descriptors += iov.size() - head;
    ssize_t got = preadv(fd, iov.data() + head, static_cast<int>(iov.size() - head),
                         static_cast<off_t>(offset));
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) fail_errno("preadv (no I/O mode fallback)");
    if (got == 0) throw std::runtime_error("unexpected short vector read / EOF");
    offset += static_cast<size_t>(got);
    s.read_bytes += static_cast<size_t>(got);
    size_t remaining = static_cast<size_t>(got);
    while (head < iov.size() && remaining >= iov[head].iov_len) {
      remaining -= iov[head].iov_len;
      ++head;
    }
    if (remaining) {
      iov[head].iov_base = static_cast<unsigned char *>(iov[head].iov_base) + remaining;
      iov[head].iov_len -= remaining;
    }
  }
}

// The read requests and the 512-byte sectors read, from a block device
// statistics file (fields 1 and 3).
bool device_stat(const std::string &path, uint64_t &reads, uint64_t &sectors) {
  if (path.empty()) return false;
  FILE *f = std::fopen(path.c_str(), "r");
  if (!f) fail_errno("open the block device statistics file");
  unsigned long long r = 0, merged = 0, sec = 0;
  int got = std::fscanf(f, "%llu %llu %llu", &r, &merged, &sec);
  std::fclose(f);
  if (got != 3) throw std::runtime_error("the block device statistics file has an unknown layout");
  reads = r;
  sectors = sec;
  return true;
}

double cpu_seconds() {
  struct timespec ts {};
  if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) fail_errno("process clock");
  return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}

// Where the fragments land. Reads take an address: a host pointer, or an
// offset inside the registered DMA-BUF.
struct Destination {
  size_t pool_bytes, staging_bytes;
  unsigned char *pool = nullptr;     // host view of the pool, if any
  unsigned char *staging = nullptr;  // host view of the staging area, if any
  uint64_t io_pool = 0;
  uint64_t io_staging = 0;
  int dmabuf_fd = -1;
  Destination(size_t pool_size, size_t staging_size)
      : pool_bytes(pool_size), staging_bytes(staging_size) {}
  virtual ~Destination() = default;
  virtual void clear() = 0;
  virtual const unsigned char *readable() = 0;
  virtual bool gpu() const { return false; }
  virtual uint64_t gpu_scatter(const uint64_t *, size_t, size_t) {
    throw std::runtime_error("this destination has no GPU scatter");
  }
  // A destination behind host staging: what the reads bring into the host
  // pool is then copied to the same offsets of GPU memory.
  virtual bool uploads() const { return false; }
  virtual void upload(size_t, size_t) {}
  virtual void upload_done() {}
  Destination(const Destination &) = delete;
  Destination &operator=(const Destination &) = delete;
};

struct HostDestination : Destination {
  Buffer pool_buffer, staging_buffer;
  HostDestination(size_t pool_size, size_t staging_size)
      : Destination(pool_size, staging_size), pool_buffer(pool_size), staging_buffer(staging_size) {
    pool = pool_buffer.data;
    staging = staging_buffer.data;
    io_pool = reinterpret_cast<uintptr_t>(pool);
    io_staging = reinterpret_cast<uintptr_t>(staging);
  }
  void clear() override { std::memset(pool, 0xa5, pool_bytes); }
  const unsigned char *readable() override { return pool; }
};

#ifdef DPB_HAVE_GPU
// GPU memory behind pinned host memory, the route of an engine that stages
// storage reads in host memory. Reads land in the host pool as with
// --dest host; driver copies then move them to the same offsets on the GPU.
struct HostGpuDestination : Destination {
  static size_t whole(size_t n) { return (n + huge - 1) / huge * huge; }
  Buffer pool_buffer, staging_buffer;
  GpuMemory memory;
  Buffer shadow;
  HostGpuDestination(size_t pool_size, size_t staging_size)
      : Destination(pool_size, staging_size), pool_buffer(whole(pool_size)),
        staging_buffer(staging_size), memory(whole(pool_size), false), shadow(pool_size) {
    pool = pool_buffer.data;
    staging = staging_buffer.data;
    io_pool = reinterpret_cast<uintptr_t>(pool);
    io_staging = reinterpret_cast<uintptr_t>(staging);
    memory.pin(pool, pool_buffer.size);
  }
  ~HostGpuDestination() override { memory.unpin(pool); }
  void clear() override {
    std::memset(pool, 0xa5, pool_bytes);
    memory.fill(0, pool_bytes, 0xa5);
  }
  // The bytes that reached GPU memory, not the host copy of them.
  const unsigned char *readable() override {
    memory.download(shadow.data, 0, pool_bytes);
    return shadow.data;
  }
  bool uploads() const override { return true; }
  void upload(size_t offset, size_t n) override { memory.upload(pool + offset, offset, n); }
  void upload_done() override { memory.synchronize(); }
};
#endif

#ifdef DPB_URING
size_t dmabuf_size(size_t pool_size, size_t staging_size) {
  size_t total = (pool_size + staging_size + huge - 1) / huge * huge;
  if (total >= max_dmabuf)
    throw std::runtime_error("pool plus staging must stay below 4094 MiB for one DMA-BUF");
  return total;
}

// Host RAM from the kernel's system heap, as a DMA-BUF.
struct HeapDestination : Destination {
  unsigned char *view = nullptr;
  size_t total;
  HeapDestination(size_t pool_size, size_t staging_size)
      : Destination(pool_size, staging_size), total(dmabuf_size(pool_size, staging_size)) {
    int heap = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    if (heap < 0) fail_errno("open /dev/dma_heap/system (usually needs root)");
    struct dma_heap_allocation_data alloc {};
    alloc.len = total;
    alloc.fd_flags = O_RDWR | O_CLOEXEC;
    int rc = ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &alloc);
    int saved = errno;
    close(heap);
    errno = saved;
    if (rc != 0) fail_errno("allocate a system-heap DMA-BUF");
    dmabuf_fd = static_cast<int>(alloc.fd);
    void *map = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, dmabuf_fd, 0);
    if (map == MAP_FAILED) fail_errno("map the system-heap DMA-BUF");
    view = static_cast<unsigned char *>(map);
    pool = view;
    staging = view + pool_bytes;
    io_pool = 0;
    io_staging = pool_bytes;
  }
  ~HeapDestination() override {
    if (view) munmap(view, total);
    if (dmabuf_fd >= 0) close(dmabuf_fd);
  }
  void clear() override { std::memset(pool, 0xa5, pool_bytes); }
  const unsigned char *readable() override { return pool; }
};

#ifdef DPB_HAVE_GPU
// GPU memory: no host view. The staging area follows the pool.
struct GpuDestination : Destination {
  GpuMemory memory;
  Buffer shadow;
  GpuDestination(size_t pool_size, size_t staging_size, bool kernel)
      : Destination(pool_size, staging_size), memory(dmabuf_size(pool_size, staging_size), kernel),
        shadow(pool_size) {
    dmabuf_fd = memory.dmabuf_fd();
    io_pool = 0;
    io_staging = pool_bytes;
  }
  void clear() override { memory.fill(0, pool_bytes, 0xa5); }
  const unsigned char *readable() override {
    memory.download(shadow.data, 0, pool_bytes);
    return shadow.data;
  }
  bool gpu() const override { return true; }
  uint64_t gpu_scatter(const uint64_t *map, size_t n, size_t fragment) override {
    return memory.scatter(pool_bytes, map, n, fragment);
  }
};
#endif

// Layouts of the DMA-BUF registration calls of the development kernel.
struct RsrcRegister { uint32_t nr, flags; uint64_t resv2, data, tags; };
struct RsrcUpdate2 { uint32_t offset, flags; uint64_t data, tags; uint32_t nr, resv2; };
struct RegbufDesc { uint32_t type, flags; uint64_t size, uaddr; int32_t dmabuf_fd, target_fd; uint64_t resv[6]; };

struct Op {
  uint64_t offset;
  uint64_t address;
  uint32_t length;
  uint32_t iov_first;
  uint32_t iov_count;
  uint32_t run;
  // The fragments of the run that this read covers; a count of 0 means all.
  uint32_t part_first = 0;
  uint32_t part_count = 0;
};

struct Ring {
  struct io_uring ring {};
  bool ready = false;
  bool fixed = false;
  double register_ms = 0;
  int vector_probe = 0;
  bool vector_probed = false;
  explicit Ring(size_t depth) {
    unsigned entries = 1;
    while (entries < depth) entries <<= 1;
    int rc = io_uring_queue_init(entries, &ring, 0);
    if (rc < 0) { errno = -rc; fail_errno("io_uring setup"); }
    ready = true;
  }
  ~Ring() { if (ready) io_uring_queue_exit(&ring); }
  Ring(const Ring &) = delete;
  Ring &operator=(const Ring &) = delete;
  void register_dmabuf(int dmabuf_fd, int file_fd) {
    auto start = std::chrono::steady_clock::now();
    RsrcRegister reg {};
    reg.nr = 1;
    reg.flags = 1;
    if (syscall(__NR_io_uring_register, ring.ring_fd, 15, &reg, sizeof(reg)) != 0)
      fail_errno("create the registered-buffer table");
    RegbufDesc desc {};
    desc.type = 2;
    desc.dmabuf_fd = dmabuf_fd;
    desc.target_fd = file_fd;
    RsrcUpdate2 update {};
    update.flags = 2;
    update.data = reinterpret_cast<uintptr_t>(&desc);
    update.nr = 1;
    long rc = syscall(__NR_io_uring_register, ring.ring_fd, 16, &update, sizeof(update));
    if (rc != 1) {
      if (rc >= 0) errno = EINVAL;
      fail_errno("register the DMA-BUF with io_uring for this file (needs a kernel with that interface)");
    }
    fixed = true;
    register_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
  }
#if IO_URING_VERSION_MAJOR > 2 || (IO_URING_VERSION_MAJOR == 2 && IO_URING_VERSION_MINOR >= 10)
  // Can one vectored read fill two separate places of the DMA-BUF?
  void probe_vector(int fd, uint64_t first, uint64_t second, size_t length, size_t offset) {
    struct iovec iov[2] = {
        {reinterpret_cast<void *>(static_cast<uintptr_t>(first)), length},
        {reinterpret_cast<void *>(static_cast<uintptr_t>(second)), length}};
    struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
    if (!sqe) return;
    io_uring_prep_readv_fixed(sqe, fd, iov, 2, offset, 0, 0);
    if (io_uring_submit_and_wait(&ring, 1) < 0) return;
    struct io_uring_cqe *cqe = nullptr;
    if (io_uring_wait_cqe(&ring, &cqe) != 0) return;
    vector_probe = cqe->res;
    vector_probed = true;
    io_uring_cqe_seen(&ring, cqe);
  }
#else
  void probe_vector(int, uint64_t, uint64_t, size_t, size_t) {}
#endif
  // Keep depth reads in flight until all complete. done(op) runs per read.
  template <typename Done>
  void run(int fd, std::vector<Op> &ops, std::vector<iovec> &iovs, size_t depth, Sample &s, Done done) {
    std::vector<uint32_t> retry;
    size_t next = 0, inflight = 0, finished = 0;
    while (finished < ops.size()) {
      while (inflight < depth && (!retry.empty() || next < ops.size())) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
        if (!sqe) break;
        uint32_t index;
        if (!retry.empty()) { index = retry.back(); retry.pop_back(); }
        else index = static_cast<uint32_t>(next++);
        const Op &op = ops[index];
        void *address = reinterpret_cast<void *>(static_cast<uintptr_t>(op.address));
        if (op.iov_count)
          io_uring_prep_readv(sqe, fd, iovs.data() + op.iov_first, op.iov_count, op.offset);
        else if (fixed)
          io_uring_prep_read_fixed(sqe, fd, address, op.length, op.offset, 0);
        else
          io_uring_prep_read(sqe, fd, address, op.length, op.offset);
        io_uring_sqe_set_data64(sqe, index);
        ++inflight;
        ++s.submissions;
      }
      int rc = io_uring_submit_and_wait(&ring, 1);
      ++s.syscalls;
      if (rc < 0 && rc != -EINTR) { errno = -rc; fail_errno("io_uring submit"); }
      struct io_uring_cqe *cqe = nullptr;
      unsigned head = 0, seen = 0;
      io_uring_for_each_cqe(&ring, head, cqe) {
        ++seen;
        uint32_t index = static_cast<uint32_t>(io_uring_cqe_get_data64(cqe));
        Op &op = ops[index];
        --inflight;
        if (cqe->res == -EINTR || cqe->res == -EAGAIN) { retry.push_back(index); continue; }
        if (cqe->res < 0) { errno = -cqe->res; fail_errno("io_uring read (no I/O mode fallback)"); }
        if (cqe->res == 0) throw std::runtime_error("unexpected short file / EOF");
        uint32_t got = static_cast<uint32_t>(cqe->res);
        s.read_bytes += got;
        if (got < op.length) {
          // Continue a short read where it stopped.
          op.offset += got;
          op.length -= got;
          if (op.iov_count) {
            uint32_t remaining = got;
            while (op.iov_count && remaining >= iovs[op.iov_first].iov_len) {
              remaining -= static_cast<uint32_t>(iovs[op.iov_first].iov_len);
              ++op.iov_first;
              --op.iov_count;
            }
            if (remaining) {
              iovec &v = iovs[op.iov_first];
              v.iov_base = static_cast<unsigned char *>(v.iov_base) + remaining;
              v.iov_len -= remaining;
            }
          } else op.address += got;
          retry.push_back(index);
          continue;
        }
        ++finished;
        done(op);
      }
      io_uring_cq_advance(&ring, seen);
    }
  }
};
#endif

uint64_t verify(const Config &c, const unsigned char *dst, const std::vector<size_t> &selected,
                const std::vector<size_t> &slots, bool contiguous) {
  uint64_t hash = UINT64_C(14695981039346656037);
  for (size_t id : selected) {
    size_t dest = (contiguous ? id : slots[id]) * c.fragment;
    size_t source = id * c.fragment;
    for (size_t j = 0; j < c.fragment; ++j) {
      if (dst[dest + j] != byte_at(source + j))
        throw std::runtime_error("byte validation failed at logical offset " + std::to_string(source + j));
      hash ^= dst[dest + j];
      hash *= UINT64_C(1099511628211);
    }
  }
  return hash;
}

// The selection of one repetition and the reads of the fine and coarse paths.
struct Plan {
  std::vector<size_t> selected;
  std::vector<Run> fine_runs;
  std::vector<Run> coarse_runs;
  size_t coarse_fragments = 0;
};

struct Experiment {
  Config c;
  std::vector<size_t> slots;
  size_t limit;
  size_t count;
  std::unique_ptr<Destination> dest;
  Buffer source;
  Buffer spoil_buffer;
  int fd;
#ifdef DPB_URING
  std::unique_ptr<Ring> ring;
#endif

  Experiment(const Config &config, int file_fd)
      : c(config), limit(1), count(0), source(c.memory ? c.bytes : 1),
        spoil_buffer(c.cold() ? size_t{1} << 20 : 1), fd(file_fd) {
    // Use the same transfer ceiling for all paths. This is an application read
    // size, not the drive's maximum command size.
    long supported = sysconf(_SC_IOV_MAX);
    limit = static_cast<size_t>(supported > 0 ? std::min<long>(supported, 1024) : 16);
    limit = std::min(limit, c.max_read / c.fragment);
    const size_t fragments = c.bytes / c.fragment;
    slots.resize(fragments);
    std::iota(slots.begin(), slots.end(), 0);
    std::mt19937_64 physical(c.seed ^ UINT64_C(0xd1b54a32d192ed03));
    shuffle_ids(slots, physical);
    count = static_cast<size_t>(std::ceil(c.active_fraction * double(fragments)));
    count = std::min(count, fragments);
    // With one read at a time the staging area is one read long, as a small
    // reusable buffer. With reads in flight it holds the whole selection.
    size_t staging = c.io == "uring" ? std::max(count * c.fragment, c.fragment) : limit * c.fragment;
    if (c.dest == "host") dest = std::make_unique<HostDestination>(c.bytes, staging);
#ifdef DPB_HAVE_GPU
    else if (c.dest == "gpu-via-host") dest = std::make_unique<HostGpuDestination>(c.bytes, staging);
#endif
#ifdef DPB_URING
    else if (c.dest == "dmabuf-heap") dest = std::make_unique<HeapDestination>(c.bytes, staging);
#ifdef DPB_HAVE_GPU
    else if (c.dest == "dmabuf-gpu")
      dest = std::make_unique<GpuDestination>(c.bytes, staging, c.gpu_scatter == "kernel");
#endif
#endif
    if (!dest) throw std::runtime_error("this build has no support for --dest " + c.dest);
#ifdef DPB_URING
    if (c.io == "uring") {
      ring = std::make_unique<Ring>(c.queue_depth);
      if (c.dmabuf()) {
        ring->register_dmabuf(dest->dmabuf_fd, fd);
        if (fragments >= 2)
          ring->probe_vector(fd, dest->io_pool + slots[0] * c.fragment,
                             dest->io_pool + slots[1] * c.fragment, c.fragment, 0);
      }
    }
#endif
    if (c.memory)
      for (size_t i = 0; i < c.bytes; ++i) source.data[i] = byte_at(i);
  }

  Plan plan(uint64_t selection_seed) const {
    Plan p;
    const size_t fragments = c.bytes / c.fragment;
    p.selected.resize(fragments);
    std::iota(p.selected.begin(), p.selected.end(), 0);
    std::mt19937_64 random(selection_seed);
    if (c.selection == "random") shuffle_ids(p.selected, random);
    else if (count && count < fragments) {
      size_t start = static_cast<size_t>(random() % (fragments - count + 1));
      std::iota(p.selected.begin(), p.selected.end(), start);
    }
    p.selected.resize(count);
    std::sort(p.selected.begin(), p.selected.end());
    p.fine_runs = runs(p.selected, limit);
    const size_t per_block = c.block / c.fragment;
    std::vector<size_t> expanded;
    size_t previous = std::numeric_limits<size_t>::max();
    for (size_t id : p.selected) {
      size_t block_id = id / per_block;
      if (block_id == previous) continue;
      previous = block_id;
      size_t first = block_id * per_block;
      size_t end = std::min(first + per_block, fragments);
      for (size_t j = first; j < end; ++j) expanded.push_back(j);
    }
    p.coarse_fragments = expanded.size();
    p.coarse_runs = runs(expanded, limit);
    return p;
  }

  // Read blocks that no path uses, so that the drive holds none of the blocks
  // of the next timed run from an earlier read.
  void spoil() {
    const size_t base = c.regions() * c.bytes;
    for (size_t off = 0; off < c.spoil;) {
      size_t n = std::min(spoil_buffer.size, c.spoil - off);
      ssize_t got = pread(fd, spoil_buffer.data, n, static_cast<off_t>(base + off));
      if (got < 0 && errno == EINTR) continue;
      if (got <= 0) fail_errno("read of unrelated blocks before a timed run");
      off += static_cast<size_t>(got);
    }
  }

  Sample execute(size_t method, const Plan &p, bool prepare,
                 size_t region_index = std::numeric_limits<size_t>::max()) {
    if (prepare) {
      dest->clear();
      if (c.drop) {
        int ret = posix_fadvise(fd, 0, static_cast<off_t>(c.bytes), POSIX_FADV_DONTNEED);
        if (ret) { errno = ret; fail_errno("posix_fadvise drop-cache hint"); }
      }
      if (c.cold() && c.spoil) spoil();
      // A drive that has had no request for some time can answer slower.
      if (c.idle_ms) usleep(static_cast<useconds_t>(c.idle_ms * 1000));
    }
    Sample result;
    result.selected = p.selected.size();
    result.touched = method == 2 ? p.coarse_fragments : p.selected.size();
    const size_t region =
        region_index != std::numeric_limits<size_t>::max() ? region_index * c.bytes
        : c.cold() ? method * c.bytes : 0;
    const auto &work = method == 2 ? p.coarse_runs : p.fine_runs;
    uint64_t reads_before = 0, sectors_before = 0, reads_after = 0, sectors_after = 0;
    bool counted = device_stat(c.stat_path, reads_before, sectors_before);
    double cpu_start = cpu_seconds();
    auto start = std::chrono::steady_clock::now();
    if (c.io == "uring") execute_uring(method, work, region, result);
    else execute_sync(method, work, region, result);
    if (dest->uploads()) upload(method, work, result);
    auto end = std::chrono::steady_clock::now();
    if (counted && device_stat(c.stat_path, reads_after, sectors_after)) {
      result.device_reads = static_cast<int64_t>(reads_after - reads_before);
      result.device_bytes = static_cast<int64_t>((sectors_after - sectors_before) * 512);
    }
    result.wall_ms = std::chrono::duration<double, std::milli>(end - start).count();
    result.cpu_ms = (cpu_seconds() - cpu_start) * 1000;
    return result;
  }

  // The second hop of a host-staged restore. The driver copies what the
  // reads brought into pinned host memory to GPU memory: one copy for each
  // read unit of the path (a block run, or one fragment), then one wait for
  // all of them. With --upload-order after the reads are complete before
  // the first copy starts; with pipelined each read unit is copied when
  // its read completes.
  void upload_part(size_t method, const Run &run, size_t first, size_t count, Sample &result) {
    if (method == 2) {
      dest->upload(run.first * c.fragment, run.count * c.fragment);
      ++result.upload_calls;
      result.upload_bytes += run.count * c.fragment;
      return;
    }
    for (size_t j = first; j < first + count; ++j) {
      dest->upload(slots[run.first + j] * c.fragment, c.fragment);
      ++result.upload_calls;
      result.upload_bytes += c.fragment;
    }
  }

  static double ms_since(std::chrono::steady_clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
  }

  // Pipelined order: the copy of one completed read, timed.
  void upload_now(size_t method, const Run &run, size_t first, size_t count, Sample &result) {
    auto begin = std::chrono::steady_clock::now();
    upload_part(method, run, first, count, result);
    result.upload_ms += ms_since(begin);
  }

  void upload(size_t method, const std::vector<Run> &work, Sample &result) {
    auto begin = std::chrono::steady_clock::now();
    if (!c.pipelined())
      for (const Run &run : work) upload_part(method, run, 0, run.count, result);
    auto wait = std::chrono::steady_clock::now();
    dest->upload_done();
    result.upload_wait_ms = ms_since(wait);
    result.upload_ms += ms_since(begin);
  }

  void execute_sync(size_t method, const std::vector<Run> &work, size_t region, Sample &result) {
    std::vector<iovec> iov;
    iov.reserve(limit);
    unsigned char *pool = dest->pool, *staging = dest->staging;
    const bool pipelined = dest->uploads() && c.pipelined();
    for (const auto &run : work) {
      size_t offset = run.first * c.fragment;
      size_t bytes = run.count * c.fragment;
      if (method == 0) {
        if (c.memory) {
          for (size_t j = 0; j < run.count; ++j) {
            size_t id = run.first + j;
            std::memcpy(pool + slots[id] * c.fragment, source.data + id * c.fragment, c.fragment);
            ++result.memcpy_calls;
            result.memcpy_bytes += c.fragment;
            ++result.descriptors;
          }
        } else {
          iov.clear();
          for (size_t j = 0; j < run.count; ++j)
            iov.push_back({pool + slots[run.first + j] * c.fragment, c.fragment});
          read_vector(fd, iov, region + offset, result);
        }
      } else if (method == 1) {
        if (c.memory) {
          std::memcpy(staging, source.data + offset, bytes);
          ++result.memcpy_calls;
          result.memcpy_bytes += bytes;
        } else read_all(fd, staging, bytes, region + offset, result);
        for (size_t j = 0; j < run.count; ++j) {
          std::memcpy(pool + slots[run.first + j] * c.fragment,
                      staging + j * c.fragment, c.fragment);
          ++result.memcpy_calls;
          result.memcpy_bytes += c.fragment;
        }
      } else {
        if (c.memory) {
          std::memcpy(pool + offset, source.data + offset, bytes);
          ++result.memcpy_calls;
          result.memcpy_bytes += bytes;
        } else read_all(fd, pool + offset, bytes, region + offset, result);
      }
      if (pipelined) upload_now(method, run, 0, run.count, result);
    }
  }

#ifdef DPB_URING
  void execute_uring(size_t method, const std::vector<Run> &work, size_t region, Sample &result) {
    std::vector<Op> ops;
    std::vector<iovec> iovs;
    ops.reserve(work.size());
    const bool single = c.dmabuf() || c.descriptor_reads == "single";
    const bool pipelined = dest->uploads() && c.pipelined();
    // Pipelined order: copy what a read brought as soon as it completes.
    auto copy_now = [&](const Op &op) {
      if (!pipelined) return;
      const Run &run = work[op.run];
      upload_now(method, run, op.part_first, op.part_count ? op.part_count : run.count, result);
    };
    if (method == 0) {
      for (size_t r = 0; r < work.size(); ++r) {
        const Run &run = work[r];
        if (!single) {
          // One vectored read fills the scattered slots of a source run.
          Op op {region + run.first * c.fragment, 0, static_cast<uint32_t>(run.count * c.fragment),
                 static_cast<uint32_t>(iovs.size()), static_cast<uint32_t>(run.count),
                 static_cast<uint32_t>(r)};
          for (size_t j = 0; j < run.count; ++j)
            iovs.push_back({dest->pool + slots[run.first + j] * c.fragment, c.fragment});
          ops.push_back(op);
          result.descriptors += run.count;
          continue;
        }
        // One read per piece of the destination: a DMA-BUF takes no vectored
        // read. Slots that happen to be adjacent share a read.
        for (size_t j = 0; j < run.count;) {
          size_t n = 1;
          while (j + n < run.count && slots[run.first + j + n] == slots[run.first + j] + n) ++n;
          ops.push_back({region + (run.first + j) * c.fragment,
                         dest->io_pool + slots[run.first + j] * c.fragment,
                         static_cast<uint32_t>(n * c.fragment), 0, 0, static_cast<uint32_t>(r),
                         static_cast<uint32_t>(j), static_cast<uint32_t>(n)});
          ++result.descriptors;
          j += n;
        }
      }
      ring->run(fd, ops, iovs, c.queue_depth, result, copy_now);
    } else if (method == 1) {
      // Each source run is read into the staging area in selection order.
      std::vector<size_t> packed(work.size());
      size_t position = 0;
      for (size_t r = 0; r < work.size(); ++r) {
        packed[r] = position;
        ops.push_back({region + work[r].first * c.fragment, dest->io_staging + position * c.fragment,
                       static_cast<uint32_t>(work[r].count * c.fragment), 0, 0,
                       static_cast<uint32_t>(r)});
        position += work[r].count;
      }
      if (dest->gpu()) {
        ring->run(fd, ops, iovs, c.queue_depth, result, [](const Op &) {});
        // The slot of every staged fragment, then one scatter on the GPU.
        std::vector<uint64_t> map;
        map.reserve(position);
        for (const Run &run : work)
          for (size_t j = 0; j < run.count; ++j) map.push_back(slots[run.first + j]);
        result.kernel_launches += dest->gpu_scatter(map.data(), map.size(), c.fragment);
        result.descriptors += map.size();
      } else {
        unsigned char *pool = dest->pool, *staging = dest->staging;
        ring->run(fd, ops, iovs, c.queue_depth, result, [&](const Op &op) {
          const Run &run = work[op.run];
          for (size_t j = 0; j < run.count; ++j) {
            std::memcpy(pool + slots[run.first + j] * c.fragment,
                        staging + (packed[op.run] + j) * c.fragment, c.fragment);
            ++result.memcpy_calls;
            result.memcpy_bytes += c.fragment;
          }
          copy_now(op);
        });
      }
    } else {
      for (size_t r = 0; r < work.size(); ++r)
        ops.push_back({region + work[r].first * c.fragment, dest->io_pool + work[r].first * c.fragment,
                       static_cast<uint32_t>(work[r].count * c.fragment), 0, 0,
                       static_cast<uint32_t>(r)});
      ring->run(fd, ops, iovs, c.queue_depth, result, copy_now);
    }
  }
#else
  void execute_uring(size_t, const std::vector<Run> &, size_t, Sample &) {
    throw std::runtime_error("this build has no io_uring support");
  }
#endif
};

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  size_t n = values.size();
  return n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
}

struct Control {
  bool present = false;
  double cold_ms = 0;
  std::vector<double> repeat_ms;
};

// What the GPU keepalive thread did during the cell.
struct Keepalive {
  bool present = false;
  uint64_t fills = 0;
  double seconds = 0;
  double longest_gap_ms = 0;
};

#ifdef DPB_GPU_PULSE
// A thread that runs one small GPU fill at a fixed period. A GPU with this
// work is never without a kernel for much longer than the period, as a GPU
// that serves requests. It counts the fills that it completed and keeps
// the longest time between the ends of two of them.
struct KeepaliveThread {
  std::chrono::microseconds period;
  std::atomic<bool> stop{false};
  std::atomic<bool> ready{false};
  std::atomic<bool> failed{false};
  Keepalive done;
  std::string error;
  std::thread thread;
  explicit KeepaliveThread(size_t period_us) : period(period_us) {
    thread = std::thread([this] { run(); });
    // The first fill is complete before any run is timed.
    while (!ready.load()) std::this_thread::sleep_for(std::chrono::microseconds(100));
    if (failed.load()) {
      thread.join();
      throw std::runtime_error("GPU keepalive: " + error);
    }
  }
  ~KeepaliveThread() {
    stop.store(true);
    if (thread.joinable()) thread.join();
  }
  KeepaliveThread(const KeepaliveThread &) = delete;
  KeepaliveThread &operator=(const KeepaliveThread &) = delete;
  // Stop the thread and return what it did.
  Keepalive finish() {
    stop.store(true);
    if (thread.joinable()) thread.join();
    if (failed.load()) throw std::runtime_error("GPU keepalive: " + error);
    return done;
  }
  void run() {
    try {
      GpuPulse pulse;
      auto begin = std::chrono::steady_clock::now();
      auto last = begin, due = begin;
      while (!stop.load()) {
        pulse.fire();
        auto now = std::chrono::steady_clock::now();
        if (done.fills)
          done.longest_gap_ms =
              std::max(done.longest_gap_ms, std::chrono::duration<double, std::milli>(now - last).count());
        last = now;
        if (!done.fills++) ready.store(true);
        due += period;
        // A late fill does not shorten the periods that follow.
        if (due < now) due = now;
        std::this_thread::sleep_until(due);
      }
      done.present = true;
      done.seconds = std::chrono::duration<double>(last - begin).count();
    } catch (const std::exception &e) {
      error = e.what();
      failed.store(true);
    }
    ready.store(true);
  }
};
#endif

void emit(const Config &c, const Experiment &e, const std::array<std::vector<Sample>, 3> &results,
          bool memory_backed_file, const Control &control, const Keepalive &alive) {
  const bool gpu = e.dest->gpu();
  const bool via_host = e.dest->uploads();
  std::cout << std::setprecision(12);
  std::cout << "{\n  \"schema_version\": 2,\n  \"measurement_kind\": \""
            << (c.memory ? "cpu_memory_replay" : gpu ? "gpu_dmabuf_replay"
                : via_host ? "gpu_host_staged_replay" : "cpu_posix_replay") << "\",\n"
            << "  \"gpu_measured\": " << (gpu || via_host ? "true" : "false") << ",\n  \"cache_mode\": \""
            << (c.memory ? "memory" : c.direct ? "direct" : c.drop ? "buffered_drop_hint" : "buffered_warm")
            << "\",\n  \"filesystem_class\": \""
            << (c.memory ? "not_used" : memory_backed_file ? "tmpfs_or_ramfs" : "unclassified")
            << "\",\n  \"io\": \"" << c.io << "\",\n  \"queue_depth\": " << c.queue_depth
            << ",\n  \"destination\": \"" << c.dest << "\",\n  \"order\": \"" << c.order
            << "\",\n  \"read_protocol\": \""
            << (c.memory ? "not_used" : c.cold() ? "fresh_blocks" : "reused_blocks") << "\",\n";
#ifdef DPB_HAVE_GPU
  if (gpu)
    std::cout << "  \"gpu_provider\": \"" << GpuMemory::provider() << "\",\n  \"gpu_scatter\": \""
              << c.gpu_scatter << "\",\n";
  else if (via_host)
    std::cout << "  \"gpu_provider\": \"" << GpuMemory::provider() << "\",\n  \"upload_order\": \""
              << c.upload_order << "\",\n";
#endif
  if (alive.present)
    std::cout << "  \"gpu_keepalive\": {\"period_us\": " << c.keepalive_us << ", \"fills\": " << alive.fills
              << ", \"seconds\": " << alive.seconds << ", \"longest_gap_ms\": " << alive.longest_gap_ms
              << "},\n";
#ifdef DPB_URING
  if (e.ring && e.ring->fixed) {
    std::cout << "  \"dmabuf_register_ms\": " << e.ring->register_ms << ",\n";
    if (e.ring->vector_probed)
      std::cout << "  \"dmabuf_vectored_read_result\": " << e.ring->vector_probe << ",\n";
  }
#endif
  if (control.present) {
    std::cout << "  \"repeat_control\": {\"path\": \"descriptor_batch\", \"fresh_wall_ms\": "
              << control.cold_ms << ", \"repeated_wall_ms\": [";
    for (size_t i = 0; i < control.repeat_ms.size(); ++i)
      std::cout << (i ? ", " : "") << control.repeat_ms[i];
    std::cout << "]},\n";
  }
  std::cout << "  \"correctness\": \"all_selected_bytes_verified\",\n"
            << "  \"config\": {\"bytes\": " << c.bytes << ", \"fragment_bytes\": " << c.fragment
            << ", \"block_bytes\": " << c.block << ", \"active_fraction\": " << c.active_fraction
            << ", \"selection\": \"" << c.selection << "\", \"iterations\": " << c.iterations
            << ", \"seed\": " << c.seed << ", \"requested_max_read_bytes\": " << c.max_read
            << ", \"max_read_bytes\": " << e.limit * c.fragment
            << ", \"iov_max_used\": " << e.limit
            << ", \"descriptor_reads\": \"" << (c.dmabuf() ? "single" : c.descriptor_reads)
            << "\", \"file_regions\": " << (c.memory ? 0 : c.regions())
            << ", \"spoil_bytes\": " << (c.cold() ? c.spoil : 0)
            << ", \"idle_ms\": " << c.idle_ms << "},\n"
            << "  \"selected_fragments\": " << e.count << ",\n"
            << "  \"useful_bytes\": " << e.count * c.fragment << ",\n"
            << "  \"notes\": [\"" << (gpu ? "Reads land in GPU memory through a registered DMA-BUF; the staged path scatters on the GPU"
                                  : via_host ? (c.pipelined()
                                                    ? "Reads land in pinned host memory; a driver copy moves each read unit to GPU memory when its read completes, inside timing"
                                                    : "Reads land in pinned host memory; driver copies move them to GPU memory after the last read, inside timing")
                                           : "CPU/POSIX analogues, not engine or CUDA timings")
            << "\", \"" << (c.io == "uring" ? "io_uring keeps queue_depth reads in flight; submissions count reads, syscalls count io_uring_enter calls"
                                            : "One synchronous request at a time; syscall counts are not NVMe command counts")
            << "\", \"Selection and physical slot permutation are prepared outside timing\", "
               "\"Descriptor construction and scatter are inside timing\", "
               "\"One warmup per path; position and predecessor of each sample are recorded\", "
               "\"Byte validation and buffer clearing are outside timing\"";
  if (c.cold())
    std::cout << ", \"Each path reads its own copy of the data, each repetition selects new fragments, "
                 "and unrelated blocks are read before each timed run\"";
  else if (c.direct)
    std::cout << ", \"All paths and repetitions read the same blocks; a drive can answer repeated reads faster\"";
  if (alive.present)
    std::cout << ", \"A second thread fills 4 KiB of GPU memory at the keepalive period for the whole cell; "
                 "the CPU times include that thread\"";
  std::cout << "],\n  \"results\": [\n";
  const std::array<const char *, 3> names = {"descriptor_batch", "staged_scatter", "block_contiguous"};
  for (size_t method = 0; method < 3; ++method) {
    const auto &samples = results[method];
    std::vector<double> wall, cpu;
    uint64_t touched = 0, selected = 0;
    for (const auto &sample : samples) {
      wall.push_back(sample.wall_ms);
      cpu.push_back(sample.cpu_ms);
      touched += sample.touched;
      selected += sample.selected;
    }
    std::cout << "    {\"path\": \"" << names[method] << "\", \"source_bytes\": "
              << (samples.empty() ? 0 : touched / samples.size() * c.fragment)
              << ", \"read_amplification\": ";
    if (!selected) std::cout << "null";
    else std::cout << double(touched) / double(selected);
    std::cout << ", \"destination_bytes\": " << c.bytes
              << ", \"staging_bytes\": " << (method == 1 ? e.dest->staging_bytes : 0)
              << ", \"median_wall_ms\": " << median(wall)
              << ", \"median_cpu_ms\": " << median(cpu)
              << ", \"min_wall_ms\": " << *std::min_element(wall.begin(), wall.end())
              << ", \"max_wall_ms\": " << *std::max_element(wall.begin(), wall.end())
              << ", \"samples\": [";
    for (size_t i = 0; i < samples.size(); ++i) {
      const auto &s = samples[i];
      if (i) std::cout << ", ";
      std::cout << "{\"wall_ms\": " << s.wall_ms << ", \"cpu_ms\": " << s.cpu_ms
                << ", \"read_bytes\": " << s.read_bytes << ", \"syscalls\": " << s.syscalls
                << ", \"submissions\": " << s.submissions
                << ", \"descriptors\": " << s.descriptors << ", \"memcpy_calls\": " << s.memcpy_calls
                << ", \"memcpy_bytes\": " << s.memcpy_bytes
                << ", \"kernel_launches\": " << s.kernel_launches;
      if (via_host)
        std::cout << ", \"upload_calls\": " << s.upload_calls << ", \"upload_bytes\": "
                  << s.upload_bytes << ", \"upload_ms\": " << s.upload_ms
                  << ", \"upload_wait_ms\": " << s.upload_wait_ms;
      if (s.device_reads >= 0)
        std::cout << ", \"device_reads\": " << s.device_reads
                  << ", \"device_bytes\": " << s.device_bytes;
      std::cout << ", \"position\": " << s.position << ", \"after\": ";
      if (s.after < 0) std::cout << "null";
      else std::cout << "\"" << names[static_cast<size_t>(s.after)] << "\"";
      std::cout << ", \"checksum\": \"" << s.checksum << "\"}";
    }
    std::cout << "]}" << (method == 2 ? "\n" : ",\n");
  }
  std::cout << "  ]\n}\n";
}
volatile std::sig_atomic_t stop_requested = 0;
void request_stop(int) { stop_requested = 1; }

double quantile(std::vector<double> values, double q) {
  // Nearest rank: no value that was not observed.
  std::sort(values.begin(), values.end());
  size_t rank = static_cast<size_t>(std::ceil(q * double(values.size())));
  return values[std::min(values.size() - 1, rank ? rank - 1 : 0)];
}

// One path as a stream of restores at an offered rate. Arrivals are open
// loop: a restore is due at its time whether or not the one before it is
// done, and its time counts from when it was due.
int run_paced(const Config &c, Experiment &e) {
  const size_t method = c.pace_path == "descriptor" ? 0 : c.pace_path == "staged" ? 1 : 2;
  const std::array<const char *, 3> names = {"descriptor_batch", "staged_scatter", "block_contiguous"};
  std::vector<Plan> plans;
  for (uint64_t i = 0; i < 16; ++i) plans.push_back(e.plan(mix(c.seed, i)));
  // One checked restore first: a wrong byte stops the run before it starts.
  e.execute(method, plans[0], true, 0);
  verify(c, e.dest->readable(), plans[0].selected, e.slots, method == 2);
  const double useful = double(e.count * c.fragment);
  const double interval = useful / (c.pace_gib_s * 1073741824.0);
  const double window = double(c.pace_seconds);
  std::vector<double> latency, waited, service, uploads, upload_waits;
  // A stop signal ends the stream after the restore in progress.
  std::signal(SIGTERM, request_stop);
  std::signal(SIGINT, request_stop);
  double cpu_start = cpu_seconds();
  auto start = std::chrono::steady_clock::now();
  const auto start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      start.time_since_epoch()).count();
  auto elapsed = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  };
  size_t due = 0, last = 0;
  uint64_t read_bytes = 0, submissions = 0;
  for (;; ++due) {
    double at = double(due) * interval;
    if (at >= window || stop_requested) break;
    double now = elapsed();
    // Restores that are still due after 1.5 windows count as not served.
    if (now > 1.5 * window) break;
    if (now < at) {
      struct timespec pause {};
      double wait = at - now;
      pause.tv_sec = static_cast<time_t>(wait);
      pause.tv_nsec = static_cast<long>((wait - double(pause.tv_sec)) * 1e9);
      nanosleep(&pause, nullptr);
      if (stop_requested) break;
    }
    double begin = elapsed();
    last = due % plans.size();
    Sample s = e.execute(method, plans[last], false, due % c.pace_regions);
    double end = elapsed();
    latency.push_back((end - at) * 1e3);
    waited.push_back((begin - at) * 1e3);
    service.push_back(s.wall_ms);
    uploads.push_back(s.upload_ms);
    upload_waits.push_back(s.upload_wait_ms);
    read_bytes += s.read_bytes;
    submissions += s.submissions;
  }
  double total = elapsed();
  double cpu = cpu_seconds() - cpu_start;
  size_t scheduled = static_cast<size_t>(std::ceil(window / interval));
  size_t served = latency.size();
  size_t in_window = 0;
  for (size_t i = 0; i < served; ++i)
    if (double(i) * interval + latency[i] / 1e3 <= window) ++in_window;
  if (served) verify(c, e.dest->readable(), plans[last].selected, e.slots, method == 2);
  std::cout << std::setprecision(10);
  std::cout << "{\n  \"schema_version\": 2,\n  \"measurement_kind\": \"paced_replay\",\n"
            << "  \"gpu_measured\": " << (e.dest->gpu() || e.dest->uploads() ? "true" : "false") << ",\n"
            << "  \"cache_mode\": \"" << (c.direct ? "direct" : "buffered_warm") << "\",\n"
            << "  \"io\": \"" << c.io << "\",\n  \"queue_depth\": " << c.queue_depth << ",\n"
            << "  \"destination\": \"" << c.dest << "\",\n  \"path\": \"" << names[method] << "\",\n";
  if (e.dest->uploads()) std::cout << "  \"upload_order\": \"" << c.upload_order << "\",\n";
  std::cout << "  \"correctness\": \"first_and_last_restore_verified\",\n"
            << "  \"config\": {\"bytes\": " << c.bytes << ", \"fragment_bytes\": " << c.fragment
            << ", \"block_bytes\": " << c.block << ", \"active_fraction\": " << c.active_fraction
            << ", \"selection\": \"" << c.selection << "\", \"seed\": " << c.seed
            << ", \"file_regions\": " << c.pace_regions << "},\n"
            << "  \"useful_bytes_per_restore\": " << static_cast<uint64_t>(useful) << ",\n"
            << "  \"paced\": {\"offered_gib_s\": " << c.pace_gib_s
            << ", \"window_s\": " << window << ", \"interval_ms\": " << interval * 1e3
            << ", \"start_monotonic_ns\": " << start_ns
            << ", \"stopped_early\": " << (stop_requested ? "true" : "false")
            << ", \"restores_due\": " << scheduled << ", \"restores_served\": " << served
            << ", \"restores_done_in_window\": " << in_window
            << ", \"achieved_gib_s\": " << double(in_window) * useful / 1073741824.0 / window
            << ", \"elapsed_s\": " << total << ", \"cpu_s\": " << cpu
            << ", \"read_bytes\": " << read_bytes << ", \"reads_submitted\": " << submissions;
  if (served) {
    std::cout << ", \"time_from_due_ms\": {\"p50\": " << quantile(latency, 0.5)
              << ", \"p90\": " << quantile(latency, 0.9);
    if (served >= 100) std::cout << ", \"p99\": " << quantile(latency, 0.99);
    std::cout << ", \"max\": " << quantile(latency, 1.0) << "}"
              << ", \"wait_before_start_ms\": {\"p50\": " << quantile(waited, 0.5)
              << ", \"max\": " << quantile(waited, 1.0) << "}"
              << ", \"service_ms\": {\"p50\": " << quantile(service, 0.5)
              << ", \"p90\": " << quantile(service, 0.9) << ", \"max\": " << quantile(service, 1.0) << "}";
    if (e.dest->uploads())
      std::cout << ", \"upload_ms\": {\"p50\": " << quantile(uploads, 0.5)
                << ", \"p90\": " << quantile(uploads, 0.9) << ", \"max\": " << quantile(uploads, 1.0) << "}"
                << ", \"upload_wait_ms\": {\"p50\": " << quantile(upload_waits, 0.5)
                << ", \"p90\": " << quantile(upload_waits, 0.9) << ", \"max\": "
                << quantile(upload_waits, 1.0) << "}";
  }
  std::cout << "},\n  \"restores\": [";
  for (size_t i = 0; i < served; ++i)
    std::cout << (i ? ", " : "") << "[" << double(i) * interval << ", " << latency[i] << ", " << service[i] << "]";
  std::cout << "],\n  \"notes\": [\"Open-loop arrivals; each restore is timed from when it was due\", "
               "\"restores holds due time in s, time from due in ms and service time in ms\", "
               "\"The regions of the file are read in turn; the first and the last restore are byte checked\"]\n}\n";
  return 0;
}
} // namespace

int main(int argc, char **argv) {
  try {
    Config c = parse(argc, argv);
    // Memory mode avoids creating a file or touching a storage device.
    std::unique_ptr<TempFile> file;
    if (!c.memory) {
      file = std::make_unique<TempFile>(c);
      if (file->existing) enable_direct(file->fd, c);
      else initialize_file(file->fd, c);
    }
    Experiment e(c, file ? file->fd : -1);
    if (c.paced()) return run_paced(c, e);
    Keepalive alive;
#ifdef DPB_GPU_PULSE
    std::unique_ptr<KeepaliveThread> keepalive;
    if (c.keepalive_us) keepalive = std::make_unique<KeepaliveThread>(c.keepalive_us);
#endif
    std::array<std::vector<Sample>, 3> results;
    std::mt19937_64 order_rng(c.seed ^ UINT64_C(0x6a09e667f3bcc909));
    // With fresh blocks, repetition r selects from its own seed. Otherwise
    // every repetition uses the selection of the seed.
    auto plan_of = [&](size_t repetition) {
      return e.plan(c.cold() ? mix(c.seed, repetition) : c.seed);
    };
    auto checked = [&](size_t method, const Plan &p) {
      Sample s = e.execute(method, p, true);
      s.checksum = verify(c, e.dest->readable(), p.selected, e.slots, method == 2);
      return s;
    };
    {
      Plan p = plan_of(c.iterations);
      uint64_t checksum = 0;
      for (size_t method = 0; method < 3; ++method) {
        Sample warmup = checked(method, p);
        if (method == 0) checksum = warmup.checksum;
        else if (warmup.checksum != checksum) throw std::runtime_error("path checksums differ");
      }
    }
    int previous = 2;
    uint64_t first_checksum = 0;
    for (size_t iteration = 0; iteration < c.iterations; ++iteration) {
      Plan p = plan_of(iteration);
      std::array<size_t, 3> order = {iteration % 3, (iteration + 1) % 3, (iteration + 2) % 3};
      if (c.order == "random") {
        order = {0, 1, 2};
        for (size_t n = 3; n > 1; --n)
          std::swap(order[n - 1], order[static_cast<size_t>(order_rng() % n)]);
      }
      uint64_t checksum = 0;
      for (size_t position = 0; position < 3; ++position) {
        size_t method = order[position];
        Sample result = checked(method, p);
        result.position = static_cast<int>(position);
        result.after = previous;
        previous = static_cast<int>(method);
        if (position == 0) checksum = result.checksum;
        else if (result.checksum != checksum) throw std::runtime_error("path checksums differ");
        if (!c.cold()) {
          if (iteration == 0 && position == 0) first_checksum = checksum;
          else if (result.checksum != first_checksum) throw std::runtime_error("repeat checksum differs");
        }
        results[method].push_back(result);
      }
    }
    // How much faster does this drive answer reads of blocks it has just
    // read? One fresh run of the descriptor path, then the same reads again.
    Control control;
    if (c.cold()) {
      Plan p = plan_of(c.iterations + 1);
      control.present = true;
      control.cold_ms = e.execute(0, p, true).wall_ms;
      for (int i = 0; i < 3; ++i) control.repeat_ms.push_back(e.execute(0, p, false).wall_ms);
      verify(c, e.dest->readable(), p.selected, e.slots, false);
    }
#ifdef DPB_GPU_PULSE
    if (keepalive) alive = keepalive->finish();
#endif
    emit(c, e, results, file && file->memory_backed, control, alive);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "d-paged-bench native: " << e.what() << '\n';
    return 1;
  }
}
