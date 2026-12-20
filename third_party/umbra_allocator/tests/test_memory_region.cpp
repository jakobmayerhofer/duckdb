// Unit tests for the ported Umbra MemoryRegion.
#include "test_support.hpp"

#include "umbra_allocator/memory_buffer.hpp"
#include "umbra_allocator/memory_region.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace umbra_allocator;
using namespace umbra_allocator_test;

namespace {

constexpr uintptr_t largePageLimit = MemoryRegionBase::largePageLimit;

//! Deterministic malloc-backed MemorySource that tracks allocations, supports failure injection and
//! an optional artificial delay. Flexible blocks of the same size are reused (LIFO) so tests that
//! check chunk placement are deterministic.
class TrackingSource : public MemorySource {
public:
	struct LiveInfo {
		uintptr_t size;
		bool pageAligned;
	};

	std::mutex mutex;
	std::unordered_map<void *, LiveInfo> live;
	std::vector<std::pair<void *, uintptr_t>> freeBlocks;
	std::atomic<uint64_t> allocatedBytes {0};
	std::atomic<uint64_t> allocCount {0};
	std::atomic<uint64_t> freeCount {0};
	std::atomic<uint64_t> sizeMismatches {0};
	std::atomic<int> failNextAllocations {0};
	std::atomic<bool> failAllocations {false};
	std::atomic<bool> badSizeNext {false};
	std::atomic<int> delayMicros {0};

	~TrackingSource() override {
		std::lock_guard<std::mutex> lock(mutex);
		for (auto &entry : live) {
			std::free(entry.first);
		}
		for (auto &entry : freeBlocks) {
			std::free(entry.first);
		}
		live.clear();
		freeBlocks.clear();
	}

	bool consumeFail() {
		if (failAllocations.load(std::memory_order_relaxed)) {
			return true;
		}
		int n = failNextAllocations.load(std::memory_order_relaxed);
		while (n > 0) {
			if (failNextAllocations.compare_exchange_weak(n, n - 1, std::memory_order_relaxed)) {
				return true;
			}
		}
		return false;
	}

	void maybeDelay() {
		const int micros = delayMicros.load(std::memory_order_relaxed);
		if (micros > 0) {
			std::this_thread::sleep_for(std::chrono::microseconds(micros));
		}
	}

	std::pair<void *, uintptr_t> allocateFlexible(uintptr_t minSize, uintptr_t desiredSize,
	                                              AllocationFlags /*flags*/) override {
		maybeDelay();
		if (consumeFail()) {
			return {nullptr, 0};
		}
		if (minSize > desiredSize || desiredSize == 0) {
			return {nullptr, 0};
		}
		uintptr_t reportedSize = desiredSize;
		if (badSizeNext.exchange(false, std::memory_order_relaxed)) {
			reportedSize = 8;
		}
		void *ptr = nullptr;
		{
			std::lock_guard<std::mutex> lock(mutex);
			for (auto it = freeBlocks.rbegin(); it != freeBlocks.rend(); ++it) {
				if (it->second == reportedSize) {
					ptr = it->first;
					freeBlocks.erase(std::next(it).base());
					break;
				}
			}
			if (!ptr) {
				ptr = std::malloc(reportedSize ? reportedSize : 1);
			}
			if (!ptr) {
				return {nullptr, 0};
			}
			live[ptr] = LiveInfo {reportedSize, false};
		}
		allocatedBytes.fetch_add(reportedSize, std::memory_order_relaxed);
		allocCount.fetch_add(1, std::memory_order_relaxed);
		return {ptr, reportedSize};
	}

	void deallocateFlexible(void *ptr, uintptr_t size) {
		std::lock_guard<std::mutex> lock(mutex);
		auto it = live.find(ptr);
		if (it != live.end()) {
			if (it->second.size != size || it->second.pageAligned) {
				sizeMismatches.fetch_add(1, std::memory_order_relaxed);
			}
			live.erase(it);
		} else {
			sizeMismatches.fetch_add(1, std::memory_order_relaxed);
		}
		freeBlocks.push_back({ptr, size});
		freeCount.fetch_add(1, std::memory_order_relaxed);
	}

	void deallocate(void *ptr, uintptr_t size) noexcept override {
		if (!ptr) {
			return;
		}
		deallocateFlexible(ptr, size);
	}

	std::pair<void *, uintptr_t> allocatePageAligned(uintptr_t size, AllocationFlags /*flags*/) override {
		maybeDelay();
		if (consumeFail() || size == 0) {
			return {nullptr, 0};
		}
		const uintptr_t alignment = MemorySource::getPhysicalPageSize();
		const uintptr_t rounded = ((size + alignment - 1) / alignment) * alignment;
		void *ptr = nullptr;
		if (posix_memalign(&ptr, alignment, rounded) != 0 || !ptr) {
			return {nullptr, 0};
		}
		{
			std::lock_guard<std::mutex> lock(mutex);
			live[ptr] = LiveInfo {rounded, true};
		}
		allocatedBytes.fetch_add(rounded, std::memory_order_relaxed);
		allocCount.fetch_add(1, std::memory_order_relaxed);
		return {ptr, rounded};
	}

	void deallocatePageAligned(void *ptr, uintptr_t size) noexcept override {
		if (!ptr) {
			return;
		}
		{
			std::lock_guard<std::mutex> lock(mutex);
			auto it = live.find(ptr);
			if (it != live.end()) {
				if (it->second.size != size || !it->second.pageAligned) {
					sizeMismatches.fetch_add(1, std::memory_order_relaxed);
				}
				live.erase(it);
			} else {
				sizeMismatches.fetch_add(1, std::memory_order_relaxed);
			}
		}
		freeCount.fetch_add(1, std::memory_order_relaxed);
		std::free(ptr);
	}

	bool hasLiveAllocations() {
		std::lock_guard<std::mutex> lock(mutex);
		return !live.empty();
	}

	void fillPattern(void *ptr, uintptr_t size, uint8_t pattern) {
		std::memset(ptr, pattern, size);
	}

	bool checkPattern(const void *ptr, uintptr_t size, uint8_t pattern) {
		const auto *bytes = static_cast<const uint8_t *>(ptr);
		for (uintptr_t i = 0; i != size; ++i) {
			if (bytes[i] != pattern) {
				return false;
			}
		}
		return true;
	}
};

class TestMR : public MemoryRegionBase {
public:
	std::byte *beg;
	std::byte *end;
	TestMR(std::byte *b, std::byte *e, MemorySource *source) : MemoryRegionBase(b, e, source), beg(b), end(e) {
	}
};

} // namespace

void run_memory_region_tests() {
	run_case("memory_region/basic_reuse_and_deallocate_all", [] {
		TrackingSource source;
		{
			MovableMemoryRegion mem(&source);
			void *p1 = mem.allocate(5);
			void *p2 = mem.allocate(5);
			REQUIRE(p1 != nullptr);
			REQUIRE(p2 != nullptr);
			REQUIRE(p1 != p2);
			mem.deallocate(p1, 5);
			void *p3 = mem.allocate(5);
			REQUIRE(p3 == p1); // thread-local free list is checked before the free-range cache
			mem.deallocateAll();
			void *p4 = mem.allocate(5);
			REQUIRE(p4 == p1);
			mem.deallocate(p4, 5);
			mem.deallocateAll();
			CHECK(mem.getStats().chunk_bytes_current == 0);
		}
		CHECK(!source.hasLiveAllocations());
		CHECK(source.sizeMismatches.load() == 0);
	});

	run_case("memory_region/move_and_assign", [] {
		TrackingSource source;
		{
			MovableMemoryRegion mem(&source);
			void *p1 = mem.allocate(5);
			void *p2 = mem.allocate(5);
			REQUIRE(p1 != nullptr);
			REQUIRE(p1 != p2);
			mem.deallocate(p1, 5);

			MovableMemoryRegion mem2(std::move(mem));
			REQUIRE(mem.getMemorySource() == nullptr); // moved-from region is empty and safe
			REQUIRE(mem2.getMemorySource() == &source);
			auto movedFromAlloc = mem.allocate(5);
			REQUIRE(movedFromAlloc == nullptr);
			void *p3 = mem2.allocate(5);
			REQUIRE(p3 != nullptr);

			mem = std::move(mem2);
			mem.deallocateAll();
			void *p4 = mem.allocate(5);
			REQUIRE(p4 != nullptr);
			mem.deallocate(p4, 5);
			void *p5 = mem.allocate(5);
			REQUIRE(p4 == p5);
			mem.deallocate(p5, 5);
			mem.deallocateAll();
		}
		CHECK(!source.hasLiveAllocations());
		CHECK(source.sizeMismatches.load() == 0);
	});

	run_case("memory_region/thread_local_cache_ordering", [] {
		TrackingSource source;
		MovableMemoryRegion mem(&source);
		// The first chunk holds largePageLimit usable bytes, so the first allocation moves the rest into
		// the thread-local cache on the second allocation.
		auto *first = static_cast<std::byte *>(mem.allocate(16));
		auto *second = static_cast<std::byte *>(mem.allocate(16));
		REQUIRE(first != nullptr);
		REQUIRE(second == first + 16);

		// Releasing the most recent allocation returns it to the cache
		mem.deallocate(second, 16);
		REQUIRE(mem.allocate(16) == second);

		// Other releases go to the free list, which serves its size class before the cache
		mem.deallocate(first, 16);
		REQUIRE(mem.allocate(16) == first);
		mem.deallocate(first, 16);
		auto *third = static_cast<std::byte *>(mem.allocate(32));
		REQUIRE(third == first + 32);
		REQUIRE(mem.allocate(16) == first);

		// The free list also takes precedence when the cache does not cover the desired size
		auto *fourth = static_cast<std::byte *>(mem.allocate(largePageLimit / 2));
		REQUIRE(fourth == third + 32);
		auto *fifth = static_cast<std::byte *>(mem.allocate(16));
		REQUIRE(fifth == fourth + largePageLimit / 2);
		mem.deallocate(fourth, largePageLimit / 2);
		auto [sixth, sixthSize] = mem.allocateFlexible(16, largePageLimit / 2);
		REQUIRE(sixth == fourth);
		REQUIRE(sixthSize == largePageLimit / 2);

		// Without a free list entry, a request the cache only covers with its minimum size takes the rest
		auto [seventh, seventhSize] = mem.allocateFlexible(16, largePageLimit / 2);
		REQUIRE(seventh == fifth + 16);
		REQUIRE(seventhSize >= 16);
		REQUIRE(seventhSize < largePageLimit / 2);
		mem.deallocateAll();
		CHECK(!source.hasLiveAllocations());
		CHECK(source.sizeMismatches.load() == 0);
	});

	run_case("memory_region/large_path_and_fixed_size_header", [] {
		TrackingSource source;
		{
			MovableMemoryRegion mem(&source);

			// Flexible large allocation: non-Fixed returns the usable size (upstream size minus header).
			const uintptr_t desired = largePageLimit + 4000;
			auto [p1, s1] = mem.allocateFlexible(largePageLimit + 1, desired);
			REQUIRE(p1 != nullptr);
			REQUIRE(s1 >= desired);
			static_cast<uint8_t *>(p1)[0] = 0xAB;
			static_cast<uint8_t *>(p1)[desired - 1] = 0xCD;
			mem.deallocate(p1, s1);

			// FixedSize large allocation: returned size is exactly the original desired size, header at
			// ptr + resultSize; deallocate with the original size must locate the header.
			auto [p2, s2] = mem.allocateFlexible(desired, desired, MemorySource::FixedSize);
			REQUIRE(p2 != nullptr);
			REQUIRE_EQ(s2, desired);
			static_cast<uint8_t *>(p2)[0] = 0x11;
			static_cast<uint8_t *>(p2)[desired - 1] = 0x22;
			REQUIRE(static_cast<uint8_t *>(p2)[desired - 1] == 0x22);
			mem.deallocate(p2, desired);

			// Threshold-crossing request (class rounds up to largePageLimit) with FixedSize.
			const uintptr_t crossing = largePageLimit - 1;
			auto [p3, s3] = mem.allocateFlexible(crossing, crossing, MemorySource::FixedSize);
			REQUIRE(p3 != nullptr);
			REQUIRE_EQ(s3, crossing);
			mem.deallocate(p3, crossing);

			// FixedSize small allocations through the MemorySource::allocate wrapper.
			uintptr_t realSize = 0;
			void *p4 = mem.allocate(5, MemorySource::DefaultAllocation, &realSize);
			REQUIRE(p4 != nullptr);
			REQUIRE_EQ(realSize, 16u);
			mem.deallocate(p4, 5);

			realSize = 0;
			void *p5 = mem.allocate(130, MemorySource::DefaultAllocation, &realSize);
			REQUIRE(p5 != nullptr);
			REQUIRE_EQ(realSize, 256u);
			mem.deallocate(p5, 130);

			// FixedSize large allocation through the wrapper.
			realSize = 0;
			void *p6 = mem.allocate(desired, MemorySource::DefaultAllocation, &realSize);
			REQUIRE(p6 != nullptr);
			REQUIRE_EQ(realSize, desired);
			mem.deallocate(p6, desired);

			const auto stats = mem.getStats();
			CHECK_EQ(stats.small_allocations, 2u);
			CHECK_EQ(stats.large_allocations, 4u);
			CHECK_EQ(stats.allocation_failures, 0u);
			mem.deallocateAll();
		}
		CHECK(!source.hasLiveAllocations());
		CHECK(source.sizeMismatches.load() == 0);
	});

	run_case("memory_region/large_upstream_failure_and_recovery", [] {
		TrackingSource source;
		source.failAllocations.store(true);
		{
			MovableMemoryRegion mem(&source);
			auto [p1, s1] = mem.allocateFlexible(largePageLimit + 100, largePageLimit + 100);
			REQUIRE(p1 == nullptr);
			REQUIRE_EQ(s1, 0u);
			auto stats = mem.getStats();
			CHECK_EQ(stats.allocation_requests, 1u);
			CHECK_EQ(stats.allocation_failures, 1u);
			CHECK_EQ(stats.upstream_failures, 1u);
			CHECK_EQ(stats.refill_failures, 0u);
			CHECK_EQ(stats.requested_bytes, 0u);
			CHECK_EQ(stats.returned_bytes, 0u);

			// FixedSize large failure too
			auto [p2, s2] = mem.allocateFlexible(largePageLimit * 2, largePageLimit * 2, MemorySource::FixedSize);
			REQUIRE(p2 == nullptr);
			REQUIRE_EQ(s2, 0u);
			stats = mem.getStats();
			CHECK_EQ(stats.allocation_failures, 2u);
			CHECK_EQ(stats.upstream_failures, 2u);

			// Upstream recovers: the region remains usable.
			source.failAllocations.store(false);
			auto [p3, s3] = mem.allocateFlexible(largePageLimit * 2, largePageLimit * 2);
			REQUIRE(p3 != nullptr);
			REQUIRE(s3 >= largePageLimit * 2);
			static_cast<uint8_t *>(p3)[0] = 0x5A;
			mem.deallocate(p3, s3);
			stats = mem.getStats();
			CHECK_EQ(stats.large_allocations, 1u);
			CHECK_EQ(stats.requested_bytes, largePageLimit * 2);
			CHECK_EQ(stats.returned_bytes, s3);
			mem.deallocateAll();
		}
		CHECK(!source.hasLiveAllocations());
		CHECK(source.sizeMismatches.load() == 0);
	});

	run_case("memory_region/refill_failure_cleanup_and_recovery", [] {
		TrackingSource source;
		source.failNextAllocations.store(1);
		{
			MovableMemoryRegion mem(&source);
			auto [p1, s1] = mem.allocateFlexible(32, 32);
			REQUIRE(p1 == nullptr);
			REQUIRE_EQ(s1, 0u);
			auto stats = mem.getStats();
			CHECK_EQ(stats.allocation_requests, 1u);
			CHECK_EQ(stats.allocation_failures, 1u);
			CHECK_EQ(stats.refill_failures, 1u);
			CHECK_EQ(stats.upstream_failures, 1u);
			CHECK_EQ(stats.refills, 0u);
			CHECK_EQ(stats.chunk_bytes_current, 0u);
			CHECK_EQ(stats.requested_bytes, 0u);
			CHECK_EQ(stats.returned_bytes, 0u);

			// A later allocation retries and succeeds.
			auto [p2, s2] = mem.allocateFlexible(32, 32);
			REQUIRE(p2 != nullptr);
			REQUIRE(s2 >= 32u);
			std::memset(p2, 0x33, s2);
			mem.deallocate(p2, s2);
			stats = mem.getStats();
			CHECK_EQ(stats.refills, 1u);
			CHECK(stats.refill_bytes > 0);
			CHECK(stats.chunk_bytes_current > 0);
			CHECK(stats.chunk_bytes_high_water >= stats.chunk_bytes_current);

			// Mark the existing free range unusable for a large-ish small request and fail that refill.
			auto [q1, qs1] = mem.allocateFlexible(30000, 30000);
			REQUIRE(q1 != nullptr);
			source.failNextAllocations.store(1);
			auto [q2, qs2] = mem.allocateFlexible(30000, 30000);
			REQUIRE(q2 == nullptr);
			REQUIRE_EQ(qs2, 0u);
			stats = mem.getStats();
			CHECK_EQ(stats.refill_failures, 2u);
			auto [q3, qs3] = mem.allocateFlexible(30000, 30000);
			REQUIRE(q3 != nullptr);
			REQUIRE(qs3 >= 30000u);
			mem.deallocate(q1, qs1);
			mem.deallocate(q3, qs3);
			mem.deallocateAll();
			CHECK_EQ(mem.getStats().chunk_bytes_current, 0u);
		}
		CHECK(!source.hasLiveAllocations());
		CHECK(source.sizeMismatches.load() == 0);
	});

	run_case("memory_region/refill_unusable_size_cleanup", [] {
		TrackingSource source;
		source.badSizeNext.store(true);
		{
			MovableMemoryRegion mem(&source);
			auto [p1, s1] = mem.allocateFlexible(64, 64);
			REQUIRE(p1 == nullptr);
			REQUIRE_EQ(s1, 0u);
			auto stats = mem.getStats();
			CHECK_EQ(stats.refill_failures, 1u);
			CHECK_EQ(stats.upstream_failures, 1u);
			CHECK_EQ(stats.allocation_failures, 1u);
			// The unusable upstream block must have been returned to the source.
			CHECK(!source.hasLiveAllocations());

			auto [p2, s2] = mem.allocateFlexible(64, 64);
			REQUIRE(p2 != nullptr);
			mem.deallocate(p2, s2);
			mem.deallocateAll();
		}
		CHECK(!source.hasLiveAllocations());
		CHECK(source.sizeMismatches.load() == 0);
	});

	run_case("memory_region/concurrent_refill", [] {
		TrackingSource source;
		source.delayMicros.store(1000);
		MovableMemoryRegion mem(&source);
		static constexpr unsigned threadCount = 16;
		static constexpr unsigned allocationCount = 500;
		std::atomic<unsigned> ready {0};
		std::atomic<bool> failed {false};
		std::atomic<uint64_t> requestedBytes {0};
		std::vector<std::vector<std::pair<std::byte *, uintptr_t>>> allocations(threadCount);
		{
			std::vector<std::thread> threads;
			for (unsigned t = 0; t < threadCount; ++t) {
				threads.emplace_back([&, t]() {
					ready.fetch_add(1);
					while (ready.load() < threadCount) {
						std::this_thread::yield();
					}
					uint64_t bytes = 0;
					for (unsigned i = 0; i < allocationCount; ++i) {
						const uintptr_t size = 512 * (1 + (i % 8));
						auto [p, s] = mem.allocateFlexible(size, size);
						if (!p) {
							failed.store(true);
							return;
						}
						auto *bytePtr = static_cast<std::byte *>(p);
						std::memset(bytePtr, static_cast<int>(t + 1), s);
						allocations[t].push_back({bytePtr, s});
						bytes += s;
					}
					requestedBytes.fetch_add(bytes);
				});
			}
			for (auto &thread : threads) {
				thread.join();
			}
		}
		REQUIRE(!failed.load());

		// No memory was handed out twice.
		for (unsigned t = 0; t < threadCount; ++t) {
			for (auto [p, s] : allocations[t]) {
				const auto *bytes = reinterpret_cast<const uint8_t *>(p);
				bool intact = true;
				for (uintptr_t i = 0; i < s; ++i) {
					intact = intact && (bytes[i] == static_cast<uint8_t>(t + 1));
				}
				REQUIRE(intact);
			}
		}

		// Some slack is expected, as each thread keeps a cache and the chunks grow geometrically.
		const uint64_t allocated = source.allocatedBytes.load();
		CHECK(requestedBytes.load() > 0);
		CHECK(allocated >= requestedBytes.load());
		CHECK(allocated < 2 * requestedBytes.load());
		const auto stats = mem.getStats();
		CHECK(stats.refills > 0);
		CHECK_EQ(stats.refill_failures, 0u);
		CHECK_EQ(stats.allocation_failures, 0u);
		CHECK_EQ(stats.small_allocations, uint64_t(threadCount) * allocationCount);
		mem.deallocateAll();
		CHECK(!source.hasLiveAllocations());
	});

	run_case("memory_region/concurrent_refill_failure_does_not_hang", [] {
		TrackingSource source;
		source.delayMicros.store(500);
		source.failNextAllocations.store(1);
		MovableMemoryRegion mem(&source);
		static constexpr unsigned threadCount = 8;
		static constexpr unsigned allocationCount = 100;
		std::atomic<unsigned> ready {0};
		std::atomic<bool> failed {false};
		std::vector<std::vector<std::pair<std::byte *, uintptr_t>>> allocations(threadCount);
		{
			std::vector<std::thread> threads;
			for (unsigned t = 0; t < threadCount; ++t) {
				threads.emplace_back([&, t]() {
					ready.fetch_add(1);
					while (ready.load() < threadCount) {
						std::this_thread::yield();
					}
					for (unsigned i = 0; i < allocationCount; ++i) {
						const uintptr_t size = 1024;
						std::pair<void *, uintptr_t> allocation {nullptr, 0};
						for (unsigned attempt = 0; attempt < 1000 && !allocation.first; ++attempt) {
							allocation = mem.allocateFlexible(size, size);
						}
						if (!allocation.first || allocation.second < size) {
							failed.store(true);
							return;
						}
						auto *bytePtr = static_cast<std::byte *>(allocation.first);
						std::memset(bytePtr, static_cast<int>(t + 1), allocation.second);
						allocations[t].push_back({bytePtr, allocation.second});
					}
				});
			}
			for (auto &thread : threads) {
				thread.join();
			}
		}
		REQUIRE(!failed.load());
		for (unsigned t = 0; t < threadCount; ++t) {
			for (auto [p, s] : allocations[t]) {
				const auto *bytes = reinterpret_cast<const uint8_t *>(p);
				bool intact = true;
				for (uintptr_t i = 0; i < s; ++i) {
					intact = intact && (bytes[i] == static_cast<uint8_t>(t + 1));
				}
				REQUIRE(intact);
			}
		}
		const auto stats = mem.getStats();
		CHECK_EQ(stats.refill_failures, 1u);
		CHECK_EQ(stats.upstream_failures, 1u);
		CHECK(stats.allocation_failures >= 1u);
		mem.deallocateAll();
		CHECK(!source.hasLiveAllocations());
	});

	run_case("memory_region/concurrent_total_failure_does_not_hang", [] {
		TrackingSource source;
		source.failAllocations.store(true);
		MovableMemoryRegion mem(&source);
		static constexpr unsigned threadCount = 8;
		std::atomic<unsigned> ready {0};
		std::atomic<unsigned> failures {0};
		std::vector<std::thread> threads;
		for (unsigned t = 0; t < threadCount; ++t) {
			threads.emplace_back([&]() {
				ready.fetch_add(1);
				while (ready.load() < threadCount) {
					std::this_thread::yield();
				}
				auto [p, s] = mem.allocateFlexible(1024, 1024);
				if (!p && s == 0) {
					failures.fetch_add(1);
				}
			});
		}
		for (auto &thread : threads) {
			thread.join();
		}
		REQUIRE_EQ(failures.load(), threadCount);
		const auto stats = mem.getStats();
		CHECK_EQ(stats.allocation_requests, threadCount);
		CHECK_EQ(stats.allocation_failures, threadCount);
		CHECK(stats.refill_failures >= 1u);
		CHECK_EQ(stats.upstream_failures, stats.refill_failures);
		CHECK_EQ(stats.refills, 0u);
		CHECK_EQ(stats.chunk_bytes_current, 0u);
		// The region can still succeed once upstream recovers.
		source.failAllocations.store(false);
		auto [p, s] = mem.allocateFlexible(1024, 1024);
		REQUIRE(p != nullptr);
		mem.deallocate(p, s);
		mem.deallocateAll();
		CHECK(!source.hasLiveAllocations());
	});

	run_case("memory_region/cross_thread_free", [] {
		TrackingSource source;
		{
			MovableMemoryRegion mem(&source);
			std::vector<std::pair<void *, uintptr_t>> blocks;
			std::atomic<bool> failed {false};
			{
				std::thread producer([&]() {
					for (unsigned i = 0; i < 2000; ++i) {
						const uintptr_t size = 16 * (1 + (i % 16));
						auto [p, s] = mem.allocateFlexible(size, size);
						if (!p) {
							failed.store(true);
							return;
						}
						std::memset(p, static_cast<int>(i & 0xFF), s);
						blocks.push_back({p, s});
					}
				});
				producer.join();
			}
			REQUIRE(!failed.load());
			{
				std::thread consumer([&]() {
					for (auto &block : blocks) {
						const auto *bytes = static_cast<const uint8_t *>(block.first);
						bool uniform = true;
						for (uintptr_t i = 0; i < block.second; ++i) {
							uniform = uniform && (bytes[i] == bytes[0]);
						}
						if (!uniform) {
							failed.store(true);
						}
						mem.deallocate(block.first, block.second);
					}
				});
				consumer.join();
			}
			REQUIRE(!failed.load());
			// Allocate again after cross-thread frees; memory must be reusable without corruption.
			std::vector<std::pair<void *, uintptr_t>> again;
			for (unsigned i = 0; i < 2000; ++i) {
				auto [p, s] = mem.allocateFlexible(64, 64);
				REQUIRE(p != nullptr);
				std::memset(p, 0x77, s);
				again.push_back({p, s});
			}
			for (auto &block : again) {
				REQUIRE(static_cast<uint8_t *>(block.first)[0] == 0x77);
				mem.deallocate(block.first, block.second);
			}
			mem.deallocateAll();
			CHECK(!source.hasLiveAllocations());
			CHECK_EQ(mem.getStats().chunk_bytes_current, 0u);
		}
		CHECK(source.sizeMismatches.load() == 0);
	});

	run_case("memory_region/multiple_regions_and_internal_range", [] {
		TrackingSource source;
		{
			MovableMemoryRegion r1(&source);
			MovableMemoryRegion r2(&source);
			void *a = r1.allocate(64);
			void *b = r2.allocate(64);
			REQUIRE(a != nullptr);
			REQUIRE(b != nullptr);
			REQUIRE(a != b);
			r1.deallocate(a, 64);
			r2.deallocate(b, 64);
			// Destroy r1 before r2 and create another region in the same thread.
			r1.deallocateAll();
			MovableMemoryRegion r3(&source);
			void *c = r3.allocate(64);
			REQUIRE(c != nullptr);
			r3.deallocate(c, 64);
			r2.deallocateAll();
			r3.deallocateAll();
			CHECK(!source.hasLiveAllocations());

			// Internal free range construction: small allocations are served without upstream calls.
			const uint64_t allocationsBefore = source.allocCount.load();
			std::vector<std::byte> internal(largePageLimit);
			TestMR smr(internal.data(), internal.data() + internal.size(), &source);
			void *x = smr.allocate(32);
			void *y = smr.allocate(32);
			REQUIRE(x != nullptr);
			REQUIRE(y != nullptr);
			REQUIRE(x != y);
			CHECK_EQ(source.allocCount.load(), allocationsBefore);
			smr.deallocate(x, 32);
			smr.deallocate(y, 32);
		}
		CHECK(!source.hasLiveAllocations());
		CHECK(source.sizeMismatches.load() == 0);
	});

	run_case("memory_region/init_zero", [] {
		TrackingSource source;
		{
			MovableMemoryRegion mem(&source);
			// Small: dirty memory must be zeroed when InitZero is requested, even when reused from cache/list.
			auto [p1, s1] = mem.allocateFlexible(100, 100);
			REQUIRE(p1 != nullptr);
			REQUIRE(s1 >= 100u);
			std::memset(p1, 0xAA, s1);
			mem.deallocate(p1, s1);
			auto [p2, s2] = mem.allocateFlexible(100, 100, MemorySource::InitZero);
			REQUIRE(p2 != nullptr);
			REQUIRE(s2 >= 100u);
			const auto *bytes2 = static_cast<const uint8_t *>(p2);
			bool allZero2 = true;
			for (uintptr_t i = 0; i < s2; ++i) {
				allZero2 = allZero2 && (bytes2[i] == 0);
			}
			CHECK(allZero2);
			std::memset(p2, 0xBB, s2);
			mem.deallocate(p2, s2);
			// Fresh memory with InitZero (from free-range cache).
			auto [p3, s3] = mem.allocateFlexible(1000, 1000, MemorySource::InitZero);
			REQUIRE(p3 != nullptr);
			const auto *bytes3 = static_cast<const uint8_t *>(p3);
			bool allZero3 = true;
			for (uintptr_t i = 0; i < s3; ++i) {
				allZero3 = allZero3 && (bytes3[i] == 0);
			}
			CHECK(allZero3);
			mem.deallocate(p3, s3);

			// Large: region zeroes the user range even if upstream ignores InitZero.
			const uintptr_t big = largePageLimit * 2 + 123;
			auto [p4, s4] = mem.allocateFlexible(big, big, MemorySource::InitZero);
			REQUIRE(p4 != nullptr);
			REQUIRE(s4 >= big);
			const auto *bytes4 = static_cast<const uint8_t *>(p4);
			bool allZero4 = true;
			for (uintptr_t i = 0; i < big; ++i) {
				allZero4 = allZero4 && (bytes4[i] == 0);
			}
			CHECK(allZero4);
			mem.deallocate(p4, s4);
			mem.deallocateAll();
		}
		CHECK(!source.hasLiveAllocations());
		CHECK(source.sizeMismatches.load() == 0);
	});

	run_case("memory_region/page_aligned", [] {
		TrackingSource source;
		const uintptr_t alignment = MemorySource::getPhysicalPageSize();
		{
			MovableMemoryRegion mem(&source);
			for (uintptr_t size :
			     {uintptr_t(5), uintptr_t(100), largePageLimit / 2, largePageLimit, largePageLimit * 2}) {
				auto [p, s] = mem.allocatePageAligned(size, MemorySource::InitZero);
				REQUIRE(p != nullptr);
				REQUIRE(s >= size);
				REQUIRE((reinterpret_cast<uintptr_t>(p) & (alignment - 1)) == 0);
				const auto *bytes = static_cast<const uint8_t *>(p);
				CHECK(bytes[0] == 0);
				CHECK(bytes[size - 1] == 0);
				std::memset(p, 0x55, size);
				mem.deallocatePageAligned(p, s);
			}
			mem.deallocateAll();
		}
		CHECK(!source.hasLiveAllocations());
		CHECK(source.sizeMismatches.load() == 0);
	});

	run_case("memory_region/stats_sanity", [] {
		TrackingSource source;
		{
			MovableMemoryRegion mem(&source);
			REQUIRE(mem.getMemorySource() == &source);
			auto empty = mem.getStats();
			CHECK_EQ(empty.allocation_requests, 0u);
			CHECK_EQ(empty.chunk_bytes_current, 0u);

			// Zero-sized requests are no-ops and not counted.
			auto [z, zs] = mem.allocateFlexible(0, 0);
			CHECK(z == nullptr);
			CHECK_EQ(zs, 0u);
			CHECK_EQ(mem.getStats().allocation_requests, 0u);

			auto [p1, s1] = mem.allocateFlexible(10, 10);
			REQUIRE(p1 != nullptr);
			auto [p2, s2] = mem.allocateFlexible(20, 20);
			REQUIRE(p2 != nullptr);
			mem.deallocate(p1, s1);
			auto [p3, s3] = mem.allocateFlexible(10, 10);
			REQUIRE(p3 == p1);
			auto [p4, s4] = mem.allocateFlexible(largePageLimit + 1000, largePageLimit + 1000);
			REQUIRE(p4 != nullptr);

			auto stats = mem.getStats();
			CHECK_EQ(stats.allocation_requests, 4u);
			CHECK_EQ(stats.allocation_failures, 0u);
			CHECK_EQ(stats.small_allocations, 3u);
			CHECK_EQ(stats.large_allocations, 1u);
			CHECK_EQ(stats.requested_bytes, 10u + 20u + 10u + (largePageLimit + 1000));
			CHECK_EQ(stats.returned_bytes, s1 + s2 + s3 + s4);
			CHECK(stats.local_free_list_hits + stats.local_range_cache_hits > 0);
			CHECK(stats.slow_path_allocations >= 1u);
			CHECK(stats.refills >= 1u);
			CHECK(stats.refill_bytes > 0u);
			CHECK(stats.chunk_bytes_current > 0u);
			CHECK(stats.chunk_bytes_high_water >= stats.chunk_bytes_current);
			CHECK_EQ(stats.deallocation_requests, 1u);
			CHECK_EQ(stats.deallocated_bytes, s1);

			mem.deallocate(p2, s2);
			mem.deallocate(p3, s3);
			mem.deallocate(p4, s4);
			stats = mem.getStats();
			CHECK_EQ(stats.deallocation_requests, 4u);
			CHECK_EQ(stats.deallocated_bytes, s1 + s2 + s3 + s4);

			mem.deallocateAll();
			stats = mem.getStats();
			CHECK_EQ(stats.chunk_bytes_current, 0u);
		}
		{
			// Failure accounting on a fresh region (no free range available yet).
			MovableMemoryRegion mem(&source);
			source.failNextAllocations.store(1);
			auto [f1, f1s] = mem.allocateFlexible(32, 32);
			CHECK(f1 == nullptr);
			CHECK_EQ(f1s, 0u);
			const auto stats = mem.getStats();
			CHECK_EQ(stats.allocation_requests, 1u);
			CHECK_EQ(stats.allocation_failures, 1u);
			CHECK_EQ(stats.refill_failures, 1u);
			CHECK_EQ(stats.upstream_failures, 1u);
			CHECK_EQ(stats.requested_bytes, 0u);
			CHECK_EQ(stats.returned_bytes, 0u);
			CHECK_EQ(stats.chunk_bytes_current, 0u);
		}
		CHECK(!source.hasLiveAllocations());
		CHECK(source.sizeMismatches.load() == 0);
	});

	run_case("memory_region/real_memory_buffer_integration", [] {
		MemoryBuffer buffer(1u << 20); // 1 MiB arena
		REQUIRE(buffer.isInitialized());
		{
			MovableMemoryRegion mem(&buffer);
			// Small allocations
			std::vector<std::pair<void *, uintptr_t>> small;
			for (unsigned i = 0; i < 100; ++i) {
				auto [p, s] = mem.allocateFlexible(16, 16 * (1 + (i % 8)));
				REQUIRE(p != nullptr);
				REQUIRE(s >= 16 * (1 + (i % 8)));
				std::memset(p, static_cast<int>(i & 0xFF), s);
				small.push_back({p, s});
			}
			for (unsigned i = 0; i < small.size(); ++i) {
				REQUIRE(static_cast<uint8_t *>(small[i].first)[0] == static_cast<uint8_t>(i & 0xFF));
				REQUIRE(static_cast<uint8_t *>(small[i].first)[small[i].second - 1] == static_cast<uint8_t>(i & 0xFF));
				mem.deallocate(small[i].first, small[i].second);
			}
			// Large allocation through the real buffer
			const uintptr_t largeSize = 200000;
			auto [largePtr, largeResult] = mem.allocateFlexible(largeSize, largeSize);
			REQUIRE(largePtr != nullptr);
			REQUIRE(largeResult >= largeSize);
			REQUIRE(buffer.contains(largePtr));
			std::memset(largePtr, 0x42, largeResult);
			mem.deallocate(largePtr, largeResult);
			mem.deallocateAll();
		}
		// All region chunks (small chunks and large allocations) were returned to the buffer.
		CHECK_EQ(buffer.getStats().current_allocated_bytes, 0u);
		CHECK_EQ(buffer.getStats().allocation_failures, 0u);
	});
}
