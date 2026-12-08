// CPU/POSIX analogues of fragmented KV transfer strategies, not GPU benchmarks.
// Build: g++ -O2 -std=c++17 -Wall -Wextra -Werror native.cpp -o native
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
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
#ifdef __linux__
#include <sys/vfs.h>
#endif
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {
constexpr size_t alignment = 4096;
constexpr size_t max_bytes = size_t{2} * 1024 * 1024 * 1024;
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

// This file is private, newly created, and removed on exit. Never accept a raw
// device or a pre-existing file as a target.
struct TempFile {
  int fd = -1;
  bool memory_backed = false;
  explicit TempFile(const Config &c) {
    struct stat st {};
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
                   "  [--iterations N] [--seed N] [--directory DIR]\n"
                   "  [--direct | --drop-cache-hint | --memory]\n"
                   "Defaults: 16 MiB, 4096-byte fragments, 65536-byte blocks,\n"
                   "all fragments, random selection, 3 iterations, seed 1.\n"
                   "No GPU is used. File mode has one synchronous request at a time.\n"
                   "Buffered mode measures a warm page-cache replay. --direct fails\n"
                   "if unavailable; --drop-cache-hint is advisory, not a cold-cache guarantee.\n"
                   "The dataset is limited to 2 GiB; output contains no device identity.\n";
      std::exit(0);
    }
    if (key == "--direct") { c.direct = true; continue; }
    if (key == "--drop-cache-hint") { c.drop = true; continue; }
    if (key == "--memory") { c.memory = true; continue; }
    if (i + 1 >= argc) throw std::runtime_error("missing value for " + key);
    std::string value = argv[++i];
    if (key == "--bytes") c.bytes = parse_uint(value);
    else if (key == "--fragment-bytes") c.fragment = parse_uint(value);
    else if (key == "--block-bytes") c.block = parse_uint(value);
    else if (key == "--max-read-bytes") c.max_read = parse_uint(value);
    else if (key == "--iterations") c.iterations = parse_uint(value);
    else if (key == "--seed") c.seed = parse_uint(value);
    else if (key == "--directory") c.directory = value;
    else if (key == "--selection") c.selection = value;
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
  return c;
}

unsigned char byte_at(size_t offset) {
  // Depends on the fragment address as well as the within-fragment offset.
  uint64_t x = offset * UINT64_C(0x9e3779b97f4a7c15);
  x ^= x >> 29;
  x *= UINT64_C(0xbf58476d1ce4e5b9);
  return static_cast<unsigned char>((x ^ (x >> 32)) & 255);
}

void initialize_file(int fd, const Config &c) {
  Buffer chunk(1024 * 1024);
  for (size_t off = 0; off < c.bytes;) {
    size_t n = std::min(chunk.size, c.bytes - off);
    for (size_t j = 0; j < n; ++j) chunk.data[j] = byte_at(off + j);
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
  if (c.direct) {
#ifdef O_DIRECT
    int flags = fcntl(fd, F_GETFL);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_DIRECT) != 0)
      fail_errno("enable O_DIRECT (no buffered fallback)");
#else
    throw std::runtime_error("O_DIRECT is unavailable on this platform");
#endif
  }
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
  uint64_t descriptors = 0;
  uint64_t memcpy_calls = 0;
  uint64_t memcpy_bytes = 0;
  uint64_t checksum = 0;
};

void read_all(int fd, unsigned char *dst, size_t n, size_t offset, Sample &s) {
  size_t done = 0;
  while (done < n) {
    ++s.syscalls;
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

double cpu_seconds() {
  struct timespec ts {};
  if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) fail_errno("process clock");
  return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}

uint64_t verify(const Config &c, const Buffer &dst, const std::vector<size_t> &selected,
                const std::vector<size_t> &slots, bool contiguous) {
  uint64_t hash = UINT64_C(14695981039346656037);
  for (size_t id : selected) {
    size_t dest = (contiguous ? id : slots[id]) * c.fragment;
    size_t source = id * c.fragment;
    for (size_t j = 0; j < c.fragment; ++j) {
      if (dst.data[dest + j] != byte_at(source + j))
        throw std::runtime_error("byte validation failed at logical offset " + std::to_string(source + j));
      hash ^= dst.data[dest + j];
      hash *= UINT64_C(1099511628211);
    }
  }
  return hash;
}

struct Experiment {
  Config c;
  std::vector<size_t> selected;
  std::vector<size_t> slots;
  std::vector<Run> fine_runs;
  std::vector<Run> coarse_runs;
  size_t limit;
  size_t coarse_fragments = 0;
  Buffer dst;
  Buffer source;
  int fd;

  Experiment(const Config &config, int file_fd)
      : c(config), limit(1), dst(c.bytes), source(c.memory ? c.bytes : 1), fd(file_fd) {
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
    size_t count = static_cast<size_t>(std::ceil(c.active_fraction * double(fragments)));
    count = std::min(count, fragments);
    selected.resize(fragments);
    std::iota(selected.begin(), selected.end(), 0);
    std::mt19937_64 random(c.seed);
    if (c.selection == "random") shuffle_ids(selected, random);
    else if (count && count < fragments) {
      size_t start = static_cast<size_t>(random() % (fragments - count + 1));
      std::iota(selected.begin(), selected.end(), start);
    }
    selected.resize(count);
    std::sort(selected.begin(), selected.end());
    fine_runs = runs(selected, limit);
    const size_t per_block = c.block / c.fragment;
    std::vector<size_t> expanded;
    size_t previous = std::numeric_limits<size_t>::max();
    for (size_t id : selected) {
      size_t block_id = id / per_block;
      if (block_id == previous) continue;
      previous = block_id;
      size_t first = block_id * per_block;
      size_t end = std::min(first + per_block, fragments);
      for (size_t j = first; j < end; ++j) expanded.push_back(j);
    }
    coarse_fragments = expanded.size();
    coarse_runs = runs(expanded, limit);
    if (c.memory)
      for (size_t i = 0; i < c.bytes; ++i) source.data[i] = byte_at(i);
  }

  Sample execute(size_t method, Buffer &staging, bool validate) {
    std::memset(dst.data, 0xa5, dst.size);
    if (c.drop) {
      int ret = posix_fadvise(fd, 0, static_cast<off_t>(c.bytes), POSIX_FADV_DONTNEED);
      if (ret) { errno = ret; fail_errno("posix_fadvise drop-cache hint"); }
    }
    Sample result;
    std::vector<iovec> iov;
    iov.reserve(limit);
    double cpu_start = cpu_seconds();
    auto start = std::chrono::steady_clock::now();
    const auto &work = method == 2 ? coarse_runs : fine_runs;
    for (const auto &run : work) {
      size_t offset = run.first * c.fragment;
      size_t bytes = run.count * c.fragment;
      if (method == 0) {
        if (c.memory) {
          for (size_t j = 0; j < run.count; ++j) {
            size_t id = run.first + j;
            std::memcpy(dst.data + slots[id] * c.fragment, source.data + id * c.fragment, c.fragment);
            ++result.memcpy_calls;
            result.memcpy_bytes += c.fragment;
            ++result.descriptors;
          }
        } else {
          iov.clear();
          for (size_t j = 0; j < run.count; ++j)
            iov.push_back({dst.data + slots[run.first + j] * c.fragment, c.fragment});
          read_vector(fd, iov, offset, result);
        }
      } else if (method == 1) {
        if (c.memory) {
          std::memcpy(staging.data, source.data + offset, bytes);
          ++result.memcpy_calls;
          result.memcpy_bytes += bytes;
        } else read_all(fd, staging.data, bytes, offset, result);
        for (size_t j = 0; j < run.count; ++j) {
          std::memcpy(dst.data + slots[run.first + j] * c.fragment,
                      staging.data + j * c.fragment, c.fragment);
          ++result.memcpy_calls;
          result.memcpy_bytes += c.fragment;
        }
      } else {
        if (c.memory) {
          std::memcpy(dst.data + offset, source.data + offset, bytes);
          ++result.memcpy_calls;
          result.memcpy_bytes += bytes;
        } else read_all(fd, dst.data + offset, bytes, offset, result);
      }
    }
    auto end = std::chrono::steady_clock::now();
    result.wall_ms = std::chrono::duration<double, std::milli>(end - start).count();
    result.cpu_ms = (cpu_seconds() - cpu_start) * 1000;
    if (validate) result.checksum = verify(c, dst, selected, slots, method == 2);
    return result;
  }
};

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  size_t n = values.size();
  return n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
}

void emit(const Config &c, const Experiment &e, const std::array<std::vector<Sample>, 3> &results,
          bool memory_backed_file) {
  std::cout << std::setprecision(12);
  std::cout << "{\n  \"schema_version\": 1,\n  \"measurement_kind\": \""
            << (c.memory ? "cpu_memory_replay" : "cpu_posix_replay") << "\",\n"
            << "  \"gpu_measured\": false,\n  \"cache_mode\": \""
            << (c.memory ? "memory" : c.direct ? "direct" : c.drop ? "buffered_drop_hint" : "buffered_warm")
            << "\",\n  \"filesystem_class\": \""
            << (c.memory ? "not_used" : memory_backed_file ? "tmpfs_or_ramfs" : "unclassified")
            << "\",\n  \"queue_depth\": 1,\n  \"correctness\": \"all_selected_bytes_verified\",\n"
            << "  \"config\": {\"bytes\": " << c.bytes << ", \"fragment_bytes\": " << c.fragment
            << ", \"block_bytes\": " << c.block << ", \"active_fraction\": " << c.active_fraction
            << ", \"selection\": \"" << c.selection << "\", \"iterations\": " << c.iterations
            << ", \"seed\": " << c.seed << ", \"requested_max_read_bytes\": " << c.max_read
            << ", \"max_read_bytes\": " << e.limit * c.fragment
            << ", \"iov_max_used\": " << e.limit << "},\n"
            << "  \"selected_fragments\": " << e.selected.size() << ",\n"
            << "  \"useful_bytes\": " << e.selected.size() * c.fragment << ",\n"
            << "  \"notes\": [\"CPU/POSIX analogues, not engine or CUDA timings\", "
               "\"One synchronous request at a time; syscall counts are not NVMe command counts\", "
               "\"Selection and physical slot permutation are prepared outside timing\", "
               "\"Descriptor construction and CPU scatter are inside timing\", "
               "\"One warmup per path; path order rotates across timed repetitions\", "
               "\"Byte validation and buffer clearing are outside timing\"],\n  \"results\": [\n";
  const std::array<const char *, 3> names = {"descriptor_batch", "staged_scatter", "block_contiguous"};
  for (size_t method = 0; method < 3; ++method) {
    const auto &samples = results[method];
    std::vector<double> wall, cpu;
    for (const auto &sample : samples) { wall.push_back(sample.wall_ms); cpu.push_back(sample.cpu_ms); }
    size_t touched = method == 2 ? e.coarse_fragments : e.selected.size();
    std::cout << "    {\"path\": \"" << names[method] << "\", \"source_bytes\": " << touched * c.fragment
              << ", \"read_amplification\": ";
    if (e.selected.empty()) std::cout << "null";
    else std::cout << double(touched) / double(e.selected.size());
    std::cout << ", \"destination_bytes\": " << c.bytes
              << ", \"staging_bytes\": " << (method == 1 ? e.limit * c.fragment : 0)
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
                << ", \"descriptors\": " << s.descriptors << ", \"memcpy_calls\": " << s.memcpy_calls
                << ", \"memcpy_bytes\": " << s.memcpy_bytes << ", \"checksum\": \"" << s.checksum << "\"}";
    }
    std::cout << "]}" << (method == 2 ? "\n" : ",\n");
  }
  std::cout << "  ]\n}\n";
}
} // namespace

int main(int argc, char **argv) {
  try {
    Config c = parse(argc, argv);
    // Memory mode avoids creating a file or touching a storage device.
    std::unique_ptr<TempFile> file;
    if (!c.memory) {
      file = std::make_unique<TempFile>(c);
      initialize_file(file->fd, c);
    }
    Experiment e(c, file ? file->fd : -1);
    Buffer staging(e.limit * c.fragment);
    std::array<std::vector<Sample>, 3> results;
    uint64_t checksum = 0;
    for (size_t method = 0; method < 3; ++method) {
      Sample warmup = e.execute(method, staging, true);
      if (method == 0) checksum = warmup.checksum;
      else if (warmup.checksum != checksum) throw std::runtime_error("path checksums differ");
    }
    for (size_t iteration = 0; iteration < c.iterations; ++iteration) {
      for (size_t position = 0; position < 3; ++position) {
        size_t method = (iteration + position) % 3;
        Sample result = e.execute(method, staging, true);
        if (result.checksum != checksum) throw std::runtime_error("repeat checksum differs");
        results[method].push_back(result);
      }
    }
    emit(c, e, results, file && file->memory_backed);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "d-paged-bench native: " << e.what() << '\n';
    return 1;
  }
}
