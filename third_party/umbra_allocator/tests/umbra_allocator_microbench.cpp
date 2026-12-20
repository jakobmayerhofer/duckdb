//===----------------------------------------------------------------------===//
//          Standalone microbenchmark for the ported Umbra allocator
//===----------------------------------------------------------------------===//

#include "umbra_allocator/memory_buffer.hpp"
#include "umbra_allocator/memory_region.hpp"
#include "umbra_allocator/memory_source.hpp"
#include "umbra_allocator/stats.hpp"

#include <atomic>
#include <chrono>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using umbra_allocator::MemoryBuffer;
using umbra_allocator::MemoryBufferStats;
using umbra_allocator::MemoryRegionBase;
using umbra_allocator::MemoryRegionStats;
using umbra_allocator::MovableMemoryRegion;

enum class Workload { Buffer, Region, Mixed };

struct Config {
	Workload workload = Workload::Mixed;
	uint64_t threads = 1;
	uint64_t ops = 200000;
	uint64_t arena_size = 256ull * 1024ull * 1024ull;
	uint64_t page_size = 65536;
	uint64_t min_size = 16;
	uint64_t max_size = 65536;
	uint64_t seed = 42;
	double live_fraction = 0.25;
	bool cross_free = false;
};

struct Rng {
	uint64_t state;
	explicit Rng(uint64_t seed) : state(seed) {
	}
	uint64_t next() {
		uint64_t z = (state += 0x9e3779b97f4a7c15ull);
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
		z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
		return z ^ (z >> 31);
	}
	uint64_t below(uint64_t bound) {
		return bound == 0 ? 0 : next() % bound;
	}
};

static inline uint64_t mix64(uint64_t x) {
	x += 0x9e3779b97f4a7c15ull;
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
	x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
	return x ^ (x >> 31);
}

static inline uint64_t patternWord(uint64_t tag, uintptr_t offset) {
	return mix64(tag ^ (static_cast<uint64_t>(offset) * 0x9e3779b97f4a7c15ull));
}

static inline uintptr_t sampleOffsets(uintptr_t size, uintptr_t *offsets) {
	// Start, start of each quarter, and end word; aligned to 8 bytes.
	uintptr_t count = 0;
	const uintptr_t quarter = size / 4;
	const uintptr_t raw[5] = {0, quarter, quarter * 2, quarter * 3, size - 8};
	for (int i = 0; i < 5; i++) {
		uintptr_t off = raw[i] & ~static_cast<uintptr_t>(7);
		if (off + 8 > size) {
			continue;
		}
		bool duplicate = false;
		for (uintptr_t j = 0; j < count; j++) {
			if (offsets[j] == off) {
				duplicate = true;
				break;
			}
		}
		if (!duplicate) {
			offsets[count++] = off;
		}
	}
	return count;
}

static inline void fillPattern(void *ptr, uintptr_t size, uint64_t tag) {
	unsigned char *bytes = static_cast<unsigned char *>(ptr);
	if (size >= 8) {
		uintptr_t offsets[5];
		const uintptr_t count = sampleOffsets(size, offsets);
		for (uintptr_t i = 0; i < count; i++) {
			const uint64_t word = patternWord(tag, offsets[i]);
			std::memcpy(bytes + offsets[i], &word, sizeof(word));
		}
	} else {
		for (uintptr_t i = 0; i < size; i++) {
			bytes[i] = static_cast<unsigned char>(mix64(tag + i));
		}
	}
}

static inline bool verifyPattern(const void *ptr, uintptr_t size, uint64_t tag) {
	const unsigned char *bytes = static_cast<const unsigned char *>(ptr);
	if (size >= 8) {
		uintptr_t offsets[5];
		const uintptr_t count = sampleOffsets(size, offsets);
		for (uintptr_t i = 0; i < count; i++) {
			uint64_t word = 0;
			std::memcpy(&word, bytes + offsets[i], sizeof(word));
			if (word != patternWord(tag, offsets[i])) {
				return false;
			}
		}
		return true;
	}
	for (uintptr_t i = 0; i < size; i++) {
		if (bytes[i] != static_cast<unsigned char>(mix64(tag + i))) {
			return false;
		}
	}
	return true;
}

struct Slot {
	void *ptr = nullptr;
	uintptr_t size = 0;
	uint64_t tag = 0;
};

struct CrossFreeQueue {
	std::mutex mutex;
	std::vector<Slot> queue;
};

struct ThreadResult {
	uint64_t checksum = 0;
	uint64_t verification_errors = 0;
	uint64_t allocation_failures = 0;
	uint64_t allocations = 0;
	uint64_t frees = 0;
	uint64_t bytes_allocated = 0;
};

static uint64_t uniformSize(Rng &rng, uint64_t lo, uint64_t hi) {
	if (hi <= lo) {
		return lo;
	}
	const uint64_t span = hi - lo + 1;
	// Rejection-free modulo bias is irrelevant for benchmark size draws.
	return lo + rng.below(span);
}

static uint64_t chooseSize(Rng &rng, const Config &cfg) {
	uint64_t size = 0;
	const uint64_t large_limit = static_cast<uint64_t>(MemoryRegionBase::largePageLimit);
	if (cfg.workload == Workload::Buffer) {
		size = uniformSize(rng, cfg.min_size, cfg.max_size);
		// MemoryBuffer serves coarse allocations; make requests at least one page.
		const uint64_t floor = cfg.page_size;
		if (size < floor) {
			size = floor;
		}
	} else if (cfg.workload == Workload::Mixed) {
		// Half small (< largePageLimit), half large (>= largePageLimit).
		const bool want_small = (rng.next() & 1u) != 0;
		const uint64_t small_hi = cfg.max_size < large_limit ? cfg.max_size : large_limit - 1;
		const uint64_t large_lo = cfg.min_size > large_limit ? cfg.min_size : large_limit;
		if (want_small && cfg.min_size <= small_hi) {
			size = uniformSize(rng, cfg.min_size, small_hi);
		} else if (!want_small && large_lo <= cfg.max_size) {
			size = uniformSize(rng, large_lo, cfg.max_size);
		} else {
			size = uniformSize(rng, cfg.min_size, cfg.max_size);
		}
	} else {
		size = uniformSize(rng, cfg.min_size, cfg.max_size);
	}
	if (size == 0) {
		size = 1;
	}
	return size;
}

struct AllocatorView {
	MemoryBuffer *buffer = nullptr;
	MovableMemoryRegion *region = nullptr;
	bool use_region = false;

	inline std::pair<void *, uintptr_t> allocate(uint64_t size) {
		if (use_region) {
			return region->allocateFlexible(static_cast<uintptr_t>(size), static_cast<uintptr_t>(size),
			                                umbra_allocator::MemorySource::DefaultAllocation);
		}
		return buffer->tryAllocate(static_cast<uintptr_t>(size), static_cast<uintptr_t>(size));
	}
	inline void deallocate(void *ptr, uintptr_t size) noexcept {
		if (use_region) {
			region->deallocate(ptr, size);
		} else {
			buffer->deallocate(ptr);
		}
	}
};

static void runThread(uint64_t thread_index, const Config &cfg, AllocatorView alloc, CrossFreeQueue *cross_queue,
                      ThreadResult &result, std::atomic<uint64_t> &ready, std::atomic<bool> &go) {
	Rng rng(mix64(cfg.seed + thread_index * 0x9e3779b97f4a7c15ull));
	const uint64_t live_budget = static_cast<uint64_t>(static_cast<double>(cfg.arena_size) * cfg.live_fraction /
	                                                   static_cast<double>(cfg.threads));
	std::vector<Slot> live;
	live.reserve(1024);
	uint64_t live_bytes = 0;
	uint64_t tag = mix64(cfg.seed ^ (thread_index << 32));

	ready.fetch_add(1, std::memory_order_release);
	while (!go.load(std::memory_order_acquire)) {
		std::this_thread::yield();
	}

	auto freeOne = [&]() {
		if (live.empty()) {
			return;
		}
		const size_t idx = static_cast<size_t>(rng.below(live.size()));
		Slot slot = live[idx];
		live[idx] = live.back();
		live.pop_back();
		live_bytes -= slot.size;

		if (!verifyPattern(slot.ptr, slot.size, slot.tag)) {
			result.verification_errors++;
		}
		result.checksum ^= mix64(slot.tag ^ static_cast<uint64_t>(slot.size));

		if (cfg.cross_free && cross_queue != nullptr) {
			if ((rng.next() & 15u) == 0) {
				// Hand the still-allocated block to another thread to free.
				std::lock_guard<std::mutex> lock(cross_queue->mutex);
				cross_queue->queue.push_back(slot);
				return;
			}
			if ((rng.next() & 7u) == 0) {
				Slot taken;
				bool has = false;
				{
					std::lock_guard<std::mutex> lock(cross_queue->mutex);
					if (!cross_queue->queue.empty()) {
						taken = cross_queue->queue.back();
						cross_queue->queue.pop_back();
						has = true;
					}
				}
				if (has) {
					if (!verifyPattern(taken.ptr, taken.size, taken.tag)) {
						result.verification_errors++;
					}
					result.checksum ^= mix64(taken.tag ^ static_cast<uint64_t>(taken.size));
					alloc.deallocate(taken.ptr, taken.size);
					result.frees++;
				}
			}
		}
		alloc.deallocate(slot.ptr, slot.size);
		result.frees++;
	};

	for (uint64_t op = 0; op < cfg.ops; op++) {
		// One requested allocation per op; frees interleave to bound live memory.
		const uint64_t requested = chooseSize(rng, cfg);
		std::pair<void *, uintptr_t> got = alloc.allocate(requested);
		if (got.first == nullptr || got.second == 0) {
			result.allocation_failures++;
			freeOne();
			continue;
		}
		if (got.second < requested) {
			// Returned size must cover the requested minimum.
			result.verification_errors++;
		}
		tag = mix64(tag + 0x517cc1b727220a95ull);
		Slot slot;
		slot.ptr = got.first;
		slot.size = static_cast<uintptr_t>(got.second);
		slot.tag = tag;
		fillPattern(slot.ptr, slot.size, slot.tag);
		live.push_back(slot);
		live_bytes += slot.size;
		result.allocations++;
		result.bytes_allocated += slot.size;

		// Stay near the per-thread live-byte budget while mixing alloc/free.
		if (live_bytes > live_budget || (rng.next() & 1u) != 0) {
			freeOne();
		}
	}

	// Teardown outside the timed region: verify and free remaining live blocks.
	for (const Slot &slot : live) {
		if (!verifyPattern(slot.ptr, slot.size, slot.tag)) {
			result.verification_errors++;
		}
		result.checksum ^= mix64(slot.tag ^ static_cast<uint64_t>(slot.size));
		alloc.deallocate(slot.ptr, slot.size);
		result.frees++;
	}
}

static void printUsage(const char *argv0) {
	std::printf("Usage: %s [options]\n", argv0);
	std::printf("  --workload buffer|region|mixed   workload (default: mixed)\n");
	std::printf("  --threads N                      worker threads (default: 1)\n");
	std::printf("  --ops N                          allocations per thread (default: 200000)\n");
	std::printf("  --arena-size BYTES               arena size (default: 268435456)\n");
	std::printf("  --page-size BYTES                buffer base page size (default: 65536)\n");
	std::printf("  --min-size BYTES                 minimum request size (default: 16)\n");
	std::printf("  --max-size BYTES                 maximum request size (default: 65536)\n");
	std::printf("  --seed N                         RNG seed (default: 42)\n");
	std::printf("  --live-fraction F                fraction of arena kept live (default: 0.25)\n");
	std::printf("  --cross-free 0|1                 allow cross-thread frees (default: 0)\n");
	std::printf("  --help                           show this help\n");
	std::printf("Sizes accept optional binary suffixes K/KiB/M/MiB/G/GiB.\n");
}

static bool parseSize(const char *text, uint64_t &out) {
	if (text == nullptr || text[0] == '\0') {
		return false;
	}
	errno = 0;
	char *end = nullptr;
	unsigned long long value = std::strtoull(text, &end, 10);
	if (end == text || errno != 0) {
		return false;
	}
	std::string suffix(end);
	for (char &c : suffix) {
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	}
	uint64_t multiplier = 1;
	if (suffix.empty() || suffix == "b") {
		multiplier = 1;
	} else if (suffix == "k" || suffix == "kb" || suffix == "kib") {
		multiplier = 1024ull;
	} else if (suffix == "m" || suffix == "mb" || suffix == "mib") {
		multiplier = 1024ull * 1024ull;
	} else if (suffix == "g" || suffix == "gb" || suffix == "gib") {
		multiplier = 1024ull * 1024ull * 1024ull;
	} else {
		return false;
	}
	if (value > UINT64_MAX / multiplier) {
		return false;
	}
	out = static_cast<uint64_t>(value) * multiplier;
	return true;
}

static bool parseUint(const char *text, uint64_t &out) {
	if (text == nullptr || text[0] == '\0') {
		return false;
	}
	errno = 0;
	char *end = nullptr;
	unsigned long long value = std::strtoull(text, &end, 10);
	if (end == text || errno != 0 || *end != '\0') {
		return false;
	}
	out = static_cast<uint64_t>(value);
	return true;
}

static bool parseBool(const char *text, bool &out) {
	std::string value(text ? text : "");
	for (char &c : value) {
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	}
	if (value == "1" || value == "true" || value == "yes" || value == "on") {
		out = true;
		return true;
	}
	if (value == "0" || value == "false" || value == "no" || value == "off") {
		out = false;
		return true;
	}
	return false;
}

static bool parseDouble(const char *text, double &out) {
	if (text == nullptr || text[0] == '\0') {
		return false;
	}
	errno = 0;
	char *end = nullptr;
	double value = std::strtod(text, &end);
	if (end == text || errno != 0 || *end != '\0') {
		return false;
	}
	out = value;
	return true;
}

static bool parseArgs(int argc, char **argv, Config &cfg, bool &show_help) {
	show_help = false;
	for (int i = 1; i < argc; i++) {
		std::string arg(argv[i]);
		if (arg == "--help" || arg == "-h") {
			show_help = true;
			return true;
		}
		if (arg.size() < 3 || arg.compare(0, 2, "--") != 0) {
			std::fprintf(stderr, "error: unexpected argument '%s'\n", argv[i]);
			return false;
		}
		std::string key;
		std::string value;
		const size_t eq = arg.find('=');
		if (eq != std::string::npos) {
			key = arg.substr(2, eq - 2);
			value = arg.substr(eq + 1);
		} else {
			key = arg.substr(2);
			if (i + 1 >= argc) {
				std::fprintf(stderr, "error: missing value for --%s\n", key.c_str());
				return false;
			}
			value = argv[++i];
		}

		bool ok = true;
		if (key == "workload") {
			if (value == "buffer") {
				cfg.workload = Workload::Buffer;
			} else if (value == "region") {
				cfg.workload = Workload::Region;
			} else if (value == "mixed") {
				cfg.workload = Workload::Mixed;
			} else {
				std::fprintf(stderr, "error: invalid workload '%s'\n", value.c_str());
				return false;
			}
		} else if (key == "threads") {
			ok = parseUint(value.c_str(), cfg.threads) && cfg.threads >= 1;
		} else if (key == "ops") {
			ok = parseUint(value.c_str(), cfg.ops);
		} else if (key == "arena-size") {
			ok = parseSize(value.c_str(), cfg.arena_size) && cfg.arena_size > 0;
		} else if (key == "page-size") {
			ok = parseSize(value.c_str(), cfg.page_size) && cfg.page_size > 0;
		} else if (key == "min-size") {
			ok = parseSize(value.c_str(), cfg.min_size) && cfg.min_size > 0;
		} else if (key == "max-size") {
			ok = parseSize(value.c_str(), cfg.max_size) && cfg.max_size > 0;
		} else if (key == "seed") {
			ok = parseUint(value.c_str(), cfg.seed);
		} else if (key == "live-fraction") {
			ok = parseDouble(value.c_str(), cfg.live_fraction) && cfg.live_fraction > 0.0 && cfg.live_fraction <= 1.0;
		} else if (key == "cross-free") {
			ok = parseBool(value.c_str(), cfg.cross_free);
		} else {
			std::fprintf(stderr, "error: unknown option '--%s'\n", key.c_str());
			return false;
		}
		if (!ok) {
			std::fprintf(stderr, "error: invalid value '%s' for --%s\n", value.c_str(), key.c_str());
			return false;
		}
	}
	if (cfg.max_size < cfg.min_size) {
		std::fprintf(stderr, "error: --max-size must be >= --min-size\n");
		return false;
	}
	return true;
}

static void printBufferStats(const MemoryBufferStats &s) {
	std::printf("buffer.allocation_requests=%llu\n", static_cast<unsigned long long>(s.allocation_requests));
	std::printf("buffer.allocation_failures=%llu\n", static_cast<unsigned long long>(s.allocation_failures));
	std::printf("buffer.requested_bytes=%llu\n", static_cast<unsigned long long>(s.requested_bytes));
	std::printf("buffer.returned_bytes=%llu\n", static_cast<unsigned long long>(s.returned_bytes));
	std::printf("buffer.deallocation_requests=%llu\n", static_cast<unsigned long long>(s.deallocation_requests));
	std::printf("buffer.deallocated_bytes=%llu\n", static_cast<unsigned long long>(s.deallocated_bytes));
	std::printf("buffer.current_allocated_bytes=%llu\n", static_cast<unsigned long long>(s.current_allocated_bytes));
	std::printf("buffer.high_water_bytes=%llu\n", static_cast<unsigned long long>(s.high_water_bytes));
	std::printf("buffer.splits=%llu\n", static_cast<unsigned long long>(s.splits));
	std::printf("buffer.merges=%llu\n", static_cast<unsigned long long>(s.merges));
	std::printf("buffer.lock_contentions=%llu\n", static_cast<unsigned long long>(s.lock_contentions));
}

static void printRegionStats(const MemoryRegionStats &s) {
	std::printf("region.allocation_requests=%llu\n", static_cast<unsigned long long>(s.allocation_requests));
	std::printf("region.allocation_failures=%llu\n", static_cast<unsigned long long>(s.allocation_failures));
	std::printf("region.requested_bytes=%llu\n", static_cast<unsigned long long>(s.requested_bytes));
	std::printf("region.returned_bytes=%llu\n", static_cast<unsigned long long>(s.returned_bytes));
	std::printf("region.deallocation_requests=%llu\n", static_cast<unsigned long long>(s.deallocation_requests));
	std::printf("region.deallocated_bytes=%llu\n", static_cast<unsigned long long>(s.deallocated_bytes));
	std::printf("region.small_allocations=%llu\n", static_cast<unsigned long long>(s.small_allocations));
	std::printf("region.large_allocations=%llu\n", static_cast<unsigned long long>(s.large_allocations));
	std::printf("region.local_free_list_hits=%llu\n", static_cast<unsigned long long>(s.local_free_list_hits));
	std::printf("region.local_range_cache_hits=%llu\n", static_cast<unsigned long long>(s.local_range_cache_hits));
	std::printf("region.slow_path_allocations=%llu\n", static_cast<unsigned long long>(s.slow_path_allocations));
	std::printf("region.slow_path_deallocations=%llu\n", static_cast<unsigned long long>(s.slow_path_deallocations));
	std::printf("region.refills=%llu\n", static_cast<unsigned long long>(s.refills));
	std::printf("region.refill_bytes=%llu\n", static_cast<unsigned long long>(s.refill_bytes));
	std::printf("region.refill_failures=%llu\n", static_cast<unsigned long long>(s.refill_failures));
	std::printf("region.upstream_failures=%llu\n", static_cast<unsigned long long>(s.upstream_failures));
	std::printf("region.chunk_bytes_current=%llu\n", static_cast<unsigned long long>(s.chunk_bytes_current));
	std::printf("region.chunk_bytes_high_water=%llu\n", static_cast<unsigned long long>(s.chunk_bytes_high_water));
}

} // namespace

int main(int argc, char **argv) {
	Config cfg;
	bool show_help = false;
	if (!parseArgs(argc, argv, cfg, show_help)) {
		printUsage(argv[0]);
		return 2;
	}
	if (show_help) {
		printUsage(argv[0]);
		return 0;
	}

	const bool use_region = cfg.workload != Workload::Buffer;
	const char *workload_name = cfg.workload == Workload::Buffer   ? "buffer"
	                            : cfg.workload == Workload::Region ? "region"
	                                                               : "mixed";

	std::unique_ptr<MemoryBuffer> buffer;
	try {
		buffer.reset(new MemoryBuffer(cfg.arena_size, cfg.page_size));
	} catch (const std::exception &ex) {
		std::fprintf(stderr, "error: MemoryBuffer construction failed: %s\n", ex.what());
		return 1;
	}
	if (!buffer->isInitialized()) {
		std::fprintf(stderr, "error: MemoryBuffer initialization failed (arena_size=%llu page_size=%llu)\n",
		             static_cast<unsigned long long>(cfg.arena_size), static_cast<unsigned long long>(cfg.page_size));
		return 1;
	}
	if (cfg.max_size > buffer->getMaximumBlockSize()) {
		std::fprintf(stderr,
		             "warning: --max-size (%llu) exceeds maximum single block (%llu); some allocations will fail\n",
		             static_cast<unsigned long long>(cfg.max_size),
		             static_cast<unsigned long long>(buffer->getMaximumBlockSize()));
	}

	std::unique_ptr<MovableMemoryRegion> region;
	if (use_region) {
		try {
			region.reset(new MovableMemoryRegion(buffer.get()));
		} catch (const std::exception &ex) {
			std::fprintf(stderr, "error: MemoryRegion construction failed: %s\n", ex.what());
			return 1;
		}
	}

	AllocatorView alloc;
	alloc.buffer = buffer.get();
	alloc.region = region.get();
	alloc.use_region = use_region;

	CrossFreeQueue cross_queue;
	CrossFreeQueue *cross_ptr = (cfg.cross_free && cfg.threads > 1) ? &cross_queue : nullptr;

	const uint64_t thread_count = cfg.threads;
	std::vector<ThreadResult> results(static_cast<size_t>(thread_count));
	std::vector<std::thread> threads;
	threads.reserve(static_cast<size_t>(thread_count));
	std::atomic<uint64_t> ready {0};
	std::atomic<bool> go {false};

	for (uint64_t t = 0; t < thread_count; t++) {
		threads.emplace_back(
		    [&, t]() { runThread(t, cfg, alloc, cross_ptr, results[static_cast<size_t>(t)], ready, go); });
	}
	while (ready.load(std::memory_order_acquire) < thread_count) {
		std::this_thread::yield();
	}
	const auto t0 = std::chrono::steady_clock::now();
	go.store(true, std::memory_order_release);
	for (auto &th : threads) {
		th.join();
	}
	const auto t1 = std::chrono::steady_clock::now();

	// Drain any cross-thread freed blocks left in the queue (outside timed region).
	uint64_t queue_errors = 0;
	uint64_t queue_checksum = 0;
	uint64_t queue_frees = 0;
	{
		std::lock_guard<std::mutex> lock(cross_queue.mutex);
		for (const Slot &slot : cross_queue.queue) {
			if (!verifyPattern(slot.ptr, slot.size, slot.tag)) {
				queue_errors++;
			}
			queue_checksum ^= mix64(slot.tag ^ static_cast<uint64_t>(slot.size));
			alloc.deallocate(slot.ptr, slot.size);
			queue_frees++;
		}
		cross_queue.queue.clear();
	}

	uint64_t checksum = queue_checksum;
	uint64_t verification_errors = queue_errors;
	uint64_t allocation_failures = 0;
	uint64_t allocations = 0;
	uint64_t frees = queue_frees;
	uint64_t bytes_allocated = 0;
	for (const ThreadResult &r : results) {
		checksum ^= r.checksum;
		verification_errors += r.verification_errors;
		allocation_failures += r.allocation_failures;
		allocations += r.allocations;
		frees += r.frees;
		bytes_allocated += r.bytes_allocated;
	}

	const double elapsed_ns = std::chrono::duration_cast<std::chrono::duration<double, std::nano>>(t1 - t0).count();
	const double elapsed_ms = elapsed_ns / 1e6;
	const uint64_t total_ops = cfg.ops * thread_count;
	const double ops_per_sec = elapsed_ns > 0.0 ? static_cast<double>(total_ops) / (elapsed_ns / 1e9) : 0.0;
	const double ns_per_op = total_ops > 0 ? elapsed_ns / static_cast<double>(total_ops) : 0.0;

	std::printf("workload=%s\n", workload_name);
	std::printf("threads=%llu\n", static_cast<unsigned long long>(thread_count));
	std::printf("ops=%llu\n", static_cast<unsigned long long>(total_ops));
	std::printf("ops_per_thread=%llu\n", static_cast<unsigned long long>(cfg.ops));
	std::printf("elapsed_ms=%.3f\n", elapsed_ms);
	std::printf("ops_per_sec=%.1f\n", ops_per_sec);
	std::printf("ns_per_op=%.2f\n", ns_per_op);
	std::printf("seed=%llu\n", static_cast<unsigned long long>(cfg.seed));
	std::printf("arena_size=%llu\n", static_cast<unsigned long long>(cfg.arena_size));
	std::printf("page_size=%llu\n", static_cast<unsigned long long>(cfg.page_size));
	std::printf("min_size=%llu\n", static_cast<unsigned long long>(cfg.min_size));
	std::printf("max_size=%llu\n", static_cast<unsigned long long>(cfg.max_size));
	std::printf("live_fraction=%.4f\n", cfg.live_fraction);
	std::printf("cross_free=%d\n", cfg.cross_free ? 1 : 0);
	std::printf("checksum=%llu\n", static_cast<unsigned long long>(checksum));
	std::printf("verification_errors=%llu\n", static_cast<unsigned long long>(verification_errors));
	std::printf("allocation_failures=%llu\n", static_cast<unsigned long long>(allocation_failures));
	std::printf("allocations=%llu\n", static_cast<unsigned long long>(allocations));
	std::printf("deallocations=%llu\n", static_cast<unsigned long long>(frees));
	std::printf("allocated_bytes=%llu\n", static_cast<unsigned long long>(bytes_allocated));

	std::printf("buffer.initialized=%d\n", buffer->isInitialized() ? 1 : 0);
	std::printf("buffer.buffer_size=%llu\n", static_cast<unsigned long long>(buffer->getBufferSize()));
	std::printf("buffer.page_size=%llu\n", static_cast<unsigned long long>(buffer->getPageSize()));
	std::printf("buffer.page_count=%llu\n", static_cast<unsigned long long>(buffer->getPageCount()));
	std::printf("buffer.max_block_size=%llu\n", static_cast<unsigned long long>(buffer->getMaximumBlockSize()));
	printBufferStats(buffer->getStats());
	if (use_region) {
		printRegionStats(region->getStats());
	}

	return verification_errors == 0 ? 0 : 3;
}
