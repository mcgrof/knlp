// A stand-in for a GPU memory provider, for unit tests on a CPU. Its "GPU
// memory" is host memory, so that a test can check which bytes the route
// through host staging uploads. It exports no DMA-BUF and its times mean
// nothing: never use it for a measurement.
namespace {
struct GpuMemory {
  unsigned char *base = nullptr;
  size_t bytes;
  size_t pinned = 0;
  static const char *provider() { return "host_memory_stand_in"; }
  GpuMemory(size_t n, bool) : bytes(n) {
    if (posix_memalign(reinterpret_cast<void **>(&base), 4096, n) != 0)
      throw std::runtime_error("stand-in allocation failed");
    std::memset(base, 0xa5, n);
  }
  ~GpuMemory() { std::free(base); }
  GpuMemory(const GpuMemory &) = delete;
  GpuMemory &operator=(const GpuMemory &) = delete;
  int dmabuf_fd() const { return -1; }
  void fill(size_t offset, size_t n, unsigned char value) { std::memset(base + offset, value, n); }
  void download(unsigned char *host, size_t offset, size_t n) { std::memcpy(host, base + offset, n); }
  void pin(void *, size_t n) { pinned = n; }
  void unpin(void *) { pinned = 0; }
  void upload(const unsigned char *host, size_t offset, size_t n) {
    if (!pinned || offset + n > pinned || offset + n > bytes)
      throw std::runtime_error("stand-in upload outside the pinned pool");
    std::memcpy(base + offset, host, n);
  }
  void synchronize() {}
  uint64_t scatter(size_t staging_offset, const uint64_t *map, size_t n, size_t fragment) {
    for (size_t j = 0; j < n; ++j)
      std::memmove(base + map[j] * fragment, base + staging_offset + j * fragment, fragment);
    return 0;
  }
};

// The stand-in for one small GPU fill of the keepalive thread.
#define DPB_GPU_PULSE 1
struct GpuPulse {
  unsigned char memory[4096];
  void fire() { std::memset(memory, 0x5a, sizeof(memory)); }
};
} // namespace
