// Tests for the ported Umbra Fibonacci MemoryBuffer.

#include "test_support.hpp"

#include "umbra_allocator/fibonacci.hpp"
#include "umbra_allocator/memory_buffer.hpp"
#include "umbra_allocator/memory_source.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <thread>
#include <utility>
#include <vector>

using namespace umbra_allocator;
using namespace umbra_allocator_test;

namespace {

uint64_t expectedPageSize(uint64_t requested) {
	const uint64_t osPage = MemorySource::getPhysicalPageSize();
	uint64_t pageSize = requested ? requested : MemoryBuffer::defaultPageSize;
	const uint64_t remainder = pageSize % osPage;
	if (remainder != 0) {
		pageSize += osPage - remainder;
	}
	return pageSize;
}

uint64_t largestFibonacciLE(uint64_t pages) {
	uint64_t result = 0;
	for (uint64_t number : Fibonacci::numbers) {
		if (number <= pages) {
			result = number;
		} else {
			break;
		}
	}
	return result;
}

bool isFibonacciNumber(uint64_t value) {
	return std::binary_search(Fibonacci::numbers.begin(), Fibonacci::numbers.end(), value);
}

void writePattern(void *ptr, uintptr_t size, uint8_t pattern) {
	auto *bytes = static_cast<uint8_t *>(ptr);
	const uintptr_t head = size < 64 ? size : 64;
	for (uintptr_t i = 0; i < head; ++i) {
		bytes[i] = pattern;
	}
	for (uintptr_t i = 0; i < head; ++i) {
		bytes[size - 1 - i] = pattern;
	}
	if (size > 256) {
		const uintptr_t middle = (size / 2) & ~uintptr_t {7};
		for (unsigned i = 0; i < 8; ++i) {
			bytes[middle + i] = pattern;
		}
	}
}

bool checkPattern(const void *ptr, uintptr_t size, uint8_t pattern) {
	const auto *bytes = static_cast<const uint8_t *>(ptr);
	const uintptr_t head = size < 64 ? size : 64;
	for (uintptr_t i = 0; i < head; ++i) {
		if (bytes[i] != pattern) {
			return false;
		}
	}
	for (uintptr_t i = 0; i < head; ++i) {
		if (bytes[size - 1 - i] != pattern) {
			return false;
		}
	}
	if (size > 256) {
		const uintptr_t middle = (size / 2) & ~uintptr_t {7};
		for (unsigned i = 0; i < 8; ++i) {
			if (bytes[middle + i] != pattern) {
				return false;
			}
		}
	}
	return true;
}

bool allBytesEqual(const void *ptr, uintptr_t size, uint8_t value) {
	const auto *bytes = static_cast<const uint8_t *>(ptr);
	for (uintptr_t i = 0; i < size; ++i) {
		if (bytes[i] != value) {
			return false;
		}
	}
	return true;
}

template <class F>
bool throwsBadAlloc(F &&fn) {
	try {
		fn();
	} catch (const std::bad_alloc &) {
		return true;
	} catch (...) {
		return false;
	}
	return false;
}

struct LiveAllocation {
	void *ptr = nullptr;
	uintptr_t size = 0;
	uint8_t pattern = 0;
};

void runRandomStress(uint64_t bufferPages, uint64_t requestedPageSize, unsigned operations, uint32_t seed) {
	MemoryBuffer buffer(bufferPages * requestedPageSize, requestedPageSize);
	REQUIRE(buffer.isInitialized());
	const uint64_t pageSize = buffer.getPageSize();
	const uint64_t bufferSize = buffer.getBufferSize();
	const uintptr_t base = reinterpret_cast<uintptr_t>(buffer.getMemoryRange().first);
	REQUIRE(base != 0);
	REQUIRE_EQ(buffer.getMemoryRange().second, static_cast<uintptr_t>(bufferSize));

	std::mt19937_64 rng(seed);
	std::vector<LiveAllocation> live;
	uint64_t expectedRequests = 0;
	uint64_t expectedFailures = 0;
	uint64_t expectedRequestedBytes = 0;
	uint64_t expectedReturnedBytes = 0;
	uint64_t expectedDeallocatedBytes = 0;
	uint64_t expectedDeallocRequests = 0;
	uint64_t liveBytes = 0;
	uint8_t nextPattern = 1;

	auto checkAllPatterns = [&]() {
		for (const auto &allocation : live) {
			REQUIRE(checkPattern(allocation.ptr, allocation.size, allocation.pattern));
		}
	};

	auto checkStats = [&]() {
		const MemoryBufferStats stats = buffer.getStats();
		REQUIRE_EQ(stats.allocation_requests, expectedRequests);
		REQUIRE_EQ(stats.allocation_failures, expectedFailures);
		REQUIRE_EQ(stats.requested_bytes, expectedRequestedBytes);
		REQUIRE_EQ(stats.returned_bytes, expectedReturnedBytes);
		REQUIRE_EQ(stats.deallocation_requests, expectedDeallocRequests);
		REQUIRE_EQ(stats.deallocated_bytes, expectedDeallocatedBytes);
		REQUIRE_EQ(stats.current_allocated_bytes, liveBytes);
		REQUIRE(stats.high_water_bytes >= stats.current_allocated_bytes);
		REQUIRE(stats.high_water_bytes <= bufferSize);
	};

	for (unsigned op = 0; op < operations; ++op) {
		const bool wantAllocate = live.empty() || ((rng() % 100) < 55);
		if (wantAllocate) {
			const uint64_t desiredPages = 1 + (rng() % 40);
			const uintptr_t desiredSize = static_cast<uintptr_t>(desiredPages * pageSize);
			const uintptr_t minSize = ((rng() % 4) == 0) ? static_cast<uintptr_t>(pageSize) : desiredSize;
			const auto allocation = buffer.tryAllocate(minSize, desiredSize);
			++expectedRequests;
			if (!allocation.first) {
				++expectedFailures;
			} else {
				REQUIRE(buffer.contains(allocation.first));
				REQUIRE(allocation.second >= minSize);
				REQUIRE(allocation.second % pageSize == 0);
				REQUIRE(isFibonacciNumber(allocation.second / pageSize));
				const uintptr_t start = reinterpret_cast<uintptr_t>(allocation.first);
				const uintptr_t end = start + allocation.second;
				REQUIRE_EQ((start - base) % pageSize, uintptr_t {0});
				REQUIRE_EQ(start % MemorySource::getPhysicalPageSize(), uintptr_t {0});
				REQUIRE(start >= base);
				REQUIRE(end <= base + bufferSize);
				for (const auto &other : live) {
					const uintptr_t otherStart = reinterpret_cast<uintptr_t>(other.ptr);
					const uintptr_t otherEnd = otherStart + other.size;
					REQUIRE((end <= otherStart) || (start >= otherEnd));
				}
				const uint8_t pattern = nextPattern++;
				if (nextPattern == 0) {
					nextPattern = 1;
				}
				writePattern(allocation.first, allocation.second, pattern);
				live.push_back({allocation.first, allocation.second, pattern});
				expectedRequestedBytes += static_cast<uint64_t>(minSize);
				expectedReturnedBytes += static_cast<uint64_t>(allocation.second);
				liveBytes += static_cast<uint64_t>(allocation.second);
			}
		} else {
			const std::size_t index = static_cast<std::size_t>(rng() % live.size());
			const LiveAllocation allocation = live[index];
			REQUIRE(checkPattern(allocation.ptr, allocation.size, allocation.pattern));
			buffer.deallocate(allocation.ptr);
			live[index] = live.back();
			live.pop_back();
			++expectedDeallocRequests;
			expectedDeallocatedBytes += static_cast<uint64_t>(allocation.size);
			liveBytes -= static_cast<uint64_t>(allocation.size);
		}

		if ((op % 256) == 255) {
			checkStats();
			checkAllPatterns();
		}
	}

	// Free everything and verify all data and bookkeeping.
	while (!live.empty()) {
		const LiveAllocation allocation = live.back();
		live.pop_back();
		REQUIRE(checkPattern(allocation.ptr, allocation.size, allocation.pattern));
		buffer.deallocate(allocation.ptr);
		++expectedDeallocRequests;
		expectedDeallocatedBytes += static_cast<uint64_t>(allocation.size);
		liveBytes -= static_cast<uint64_t>(allocation.size);
	}
	checkStats();
	CHECK_EQ(liveBytes, uint64_t {0});

	// A fully free buffer must recover the initial forest and serve the largest block again.
	const uint64_t maxBlock = buffer.getMaximumBlockSize();
	REQUIRE(maxBlock > 0);
	const auto big = buffer.tryAllocate(maxBlock, maxBlock);
	REQUIRE(big.first != nullptr);
	CHECK_EQ(static_cast<uint64_t>(big.second), maxBlock);
	buffer.deallocate(big.first);

	const auto bigAgain = buffer.tryAllocate(maxBlock, maxBlock);
	REQUIRE(bigAgain.first != nullptr);
	CHECK_EQ(static_cast<uint64_t>(bigAgain.second), maxBlock);
	buffer.deallocate(bigAgain.first);
}

} // namespace

void run_memory_buffer_tests() {
	run_case("memory_buffer.construction_and_layout", [] {
		const uint64_t pageSize = MemoryBuffer::defaultPageSize;
		MemoryBuffer buffer(16 * pageSize);
		REQUIRE(buffer.isInitialized());
		CHECK_EQ(buffer.getPageSize(), pageSize);
		CHECK_EQ(buffer.getPageCount(), uint64_t {16});
		CHECK_EQ(buffer.getBufferSize(), uint64_t {16 * pageSize});
		CHECK_EQ(buffer.getMaximumBlockSize(), uint64_t {13 * pageSize});

		const auto range = buffer.getMemoryRange();
		REQUIRE(range.first != nullptr);
		CHECK_EQ(range.second, static_cast<uintptr_t>(16 * pageSize));
		CHECK_EQ(reinterpret_cast<uintptr_t>(range.first) % MemorySource::getPhysicalPageSize(), uintptr_t {0});
		CHECK(buffer.contains(range.first));
		CHECK(buffer.contains(range.first + range.second - 1));
		CHECK(!buffer.contains(range.first + range.second));
		CHECK(!buffer.contains(nullptr));
		CHECK(!buffer.contains(&buffer));

		// Buffer sizes round up to a page multiple; zero still gets one page.
		MemoryBuffer rounded(1000, pageSize);
		REQUIRE(rounded.isInitialized());
		CHECK_EQ(rounded.getPageCount(), uint64_t {1});
		CHECK_EQ(rounded.getBufferSize(), pageSize);
		MemoryBuffer zeroSized(0, pageSize);
		REQUIRE(zeroSized.isInitialized());
		CHECK_EQ(zeroSized.getPageCount(), uint64_t {1});
		CHECK_EQ(zeroSized.getBufferSize(), pageSize);
		MemoryBuffer oneMore(64 * 1024 + 1, pageSize);
		REQUIRE(oneMore.isInitialized());
		CHECK_EQ(oneMore.getPageCount(), uint64_t {2});
	});

	run_case("memory_buffer.umbra_allocation_sequence", [] {
		const uint64_t pageSize = MemoryBuffer::defaultPageSize;
		auto bytesForPages = [&](uint64_t pages) {
			return pages * pageSize;
		};
		MemoryBuffer buffer(bytesForPages(16));

		// Huge requests fail (throw via allocate, nullptr via tryAllocate).
		CHECK(throwsBadAlloc([&]() { buffer.allocate(1ull << 48, 1ull << 50); }));
		CHECK(buffer.tryAllocate(1ull << 48, 1ull << 50).first == nullptr);

		auto allocate = [&](uint64_t pages) {
			return buffer.allocate(bytesForPages(pages), bytesForPages(pages)).first;
		};

		void *ptr1 = allocate(4);
		REQUIRE(ptr1 != nullptr);
		void *ptr2 = allocate(1);
		REQUIRE(ptr2 != nullptr);
		CHECK(ptr1 != ptr2);
		CHECK(buffer.contains(ptr1));
		CHECK(buffer.contains(ptr2));

		buffer.deallocate(ptr2);
		void *ptr3 = allocate(1);
		REQUIRE(ptr3 != nullptr);
		CHECK_EQ(ptr3, ptr2);
		void *ptr4 = allocate(1);
		REQUIRE(ptr4 != nullptr);
		buffer.deallocate(ptr3);
		buffer.deallocate(ptr4);
		buffer.deallocate(ptr1);
		void *ptr5 = allocate(4);
		REQUIRE(ptr5 != nullptr);
		CHECK_EQ(ptr5, ptr1);
		buffer.deallocate(ptr5);

		// Stress free space management: allocate all 16 single pages.
		std::vector<void *> ptrs(16);
		for (unsigned index = 0; index < 16; ++index) {
			ptrs[index] = allocate(1);
			REQUIRE(ptrs[index] != nullptr);
		}
		std::sort(ptrs.begin(), ptrs.end());
		for (unsigned index = 1; index < 16; ++index) {
			REQUIRE(ptrs[index - 1] < ptrs[index]);
		}
		for (unsigned index = 0; index < 16; index += 2) {
			buffer.deallocate(ptrs[15 - index]);
		}
		void *p = allocate(1);
		REQUIRE(p != nullptr);
		CHECK_EQ(p, ptrs[15]);
		buffer.deallocate(p);
		for (unsigned index = 0; index < 16; index += 2) {
			buffer.deallocate(ptrs[index]);
		}
		p = allocate(4);
		REQUIRE(p != nullptr);
		CHECK_EQ(p, ptr1);
		buffer.deallocate(p);
		p = allocate(8);
		REQUIRE(p != nullptr);
		CHECK(p < ptr1);
		buffer.deallocate(p);

		// Trigger specific merges (same pattern as the Umbra test).
		for (unsigned index = 0; index < 16; ++index) {
			ptrs[index] = allocate(1);
			REQUIRE(ptrs[index] != nullptr);
		}
		std::sort(ptrs.begin(), ptrs.end());
		buffer.deallocate(ptrs[6]);
		buffer.deallocate(ptrs[3]);
		buffer.deallocate(ptrs[5]);
		for (unsigned index = 0; index < 16; ++index) {
			if ((index != 3) && (index != 5) && (index != 6)) {
				buffer.deallocate(ptrs[index]);
			}
		}
		for (unsigned index = 0; index < 16; ++index) {
			ptrs[index] = allocate(1);
			REQUIRE(ptrs[index] != nullptr);
		}
		std::sort(ptrs.begin(), ptrs.end());
		buffer.deallocate(ptrs[11]);
		buffer.deallocate(ptrs[15]);
		buffer.deallocate(ptrs[13]);
		buffer.deallocate(ptrs[6]);
		buffer.deallocate(ptrs[3]);
		buffer.deallocate(ptrs[5]);
		for (unsigned index = 0; index < 16; ++index) {
			if ((index != 3) && (index != 5) && (index != 6) && (index != 11) && (index != 13) && (index != 15)) {
				buffer.deallocate(ptrs[index]);
			}
		}
		p = allocate(4);
		REQUIRE(p != nullptr);
		CHECK_EQ(p, ptr1);
		buffer.deallocate(p);

		// Test the MemorySource interface.
		auto alloc = buffer.allocateFlexible(bytesForPages(4), bytesForPages(4));
		REQUIRE(alloc.first != nullptr);
		CHECK_EQ(alloc.first, ptr1);
		CHECK(alloc.second >= bytesForPages(4));
		static_cast<char *>(ptr1)[0] = 1;
		buffer.deallocate(alloc.first, alloc.second);
		auto alloc2 = buffer.allocatePageAligned(bytesForPages(4), MemorySource::AllocationFlags::InitZero);
		REQUIRE(alloc2.first != nullptr);
		CHECK(alloc2 == alloc);
		CHECK_EQ(static_cast<char *>(ptr1)[0], char {0});
		buffer.deallocatePageAligned(alloc2.first, alloc2.second);
	});

	run_case("memory_buffer.merge_two_single_pages", [] {
		const uint64_t pageSize = MemoryBuffer::defaultPageSize;
		MemoryBuffer buffer(2 * pageSize);
		auto a = buffer.tryAllocate(pageSize, pageSize);
		REQUIRE(a.first != nullptr);
		auto b = buffer.tryAllocate(pageSize, pageSize);
		REQUIRE(b.first != nullptr);
		CHECK(a.first != b.first);
		buffer.deallocate(a.first);
		buffer.deallocate(b.first);
		// The two buddies merge back into the 2-page root at the lower address.
		auto merged = buffer.tryAllocate(2 * pageSize, 2 * pageSize);
		REQUIRE(merged.first != nullptr);
		CHECK_EQ(merged.second, static_cast<uintptr_t>(2 * pageSize));
		CHECK_EQ(merged.first, std::min(a.first, b.first));
		buffer.deallocate(merged.first);
		const MemoryBufferStats stats = buffer.getStats();
		CHECK(stats.splits >= 1);
		CHECK(stats.merges >= 1);
	});

	run_case("memory_buffer.configurable_page_sizes", [] {
		const uint64_t requestedSizes[] = {4096, 65536, 131072};
		const uint64_t osPage = MemorySource::getPhysicalPageSize();
		for (uint64_t requested : requestedSizes) {
			const uint64_t expected = expectedPageSize(requested);
			MemoryBuffer buffer(32 * requested, requested);
			REQUIRE(buffer.isInitialized());
			REQUIRE_EQ(buffer.getPageSize(), expected);
			REQUIRE_EQ(buffer.getPageSize() % osPage, uint64_t {0});
			const uint64_t expectedPages = (32 * requested + expected - 1) / expected;
			CHECK_EQ(buffer.getPageCount(), expectedPages);
			CHECK_EQ(buffer.getBufferSize(), expectedPages * expected);
			CHECK_EQ(buffer.getMaximumBlockSize(), largestFibonacciLE(expectedPages) * expected);

			const uintptr_t base = reinterpret_cast<uintptr_t>(buffer.getMemoryRange().first);
			auto one = buffer.tryAllocate(expected, expected);
			REQUIRE(one.first != nullptr);
			CHECK_EQ(static_cast<uint64_t>(one.second), expected);
			CHECK_EQ(reinterpret_cast<uintptr_t>(one.first) % osPage, uintptr_t {0});
			CHECK_EQ((reinterpret_cast<uintptr_t>(one.first) - base) % expected, uintptr_t {0});

			// 4 base pages round up to the Fibonacci size class of 5 pages.
			auto four = buffer.tryAllocate(4 * expected, 4 * expected);
			REQUIRE(four.first != nullptr);
			CHECK_EQ(static_cast<uint64_t>(four.second), 5 * expected);
			CHECK_EQ(reinterpret_cast<uintptr_t>(four.first) % osPage, uintptr_t {0});

			buffer.deallocate(one.first);
			buffer.deallocate(four.first);

			const uint64_t maxBlock = buffer.getMaximumBlockSize();
			auto whole = buffer.tryAllocate(maxBlock, maxBlock);
			REQUIRE(whole.first != nullptr);
			CHECK_EQ(static_cast<uint64_t>(whole.second), maxBlock);
			buffer.deallocate(whole.first);
		}

		// A page size smaller than the OS page is rounded up to OS-page alignment.
		const uint64_t effective = expectedPageSize(1000);
		MemoryBuffer tinyPage(8 * 1000, 1000);
		REQUIRE(tinyPage.isInitialized());
		CHECK_EQ(tinyPage.getPageSize(), effective);
		CHECK_EQ(tinyPage.getPageSize() % osPage, uint64_t {0});
	});

	run_case("memory_buffer.exhaustion_and_errors", [] {
		const uint64_t pageSize = MemoryBuffer::defaultPageSize;
		MemoryBuffer buffer(2 * pageSize);
		auto first = buffer.tryAllocate(2 * pageSize, 2 * pageSize);
		REQUIRE(first.first != nullptr);
		CHECK_EQ(first.second, static_cast<uintptr_t>(2 * pageSize));

		const auto failed = buffer.tryAllocate(pageSize, pageSize);
		CHECK(failed.first == nullptr);
		CHECK_EQ(failed.second, uintptr_t {0});
		CHECK(throwsBadAlloc([&]() { buffer.allocate(pageSize, pageSize); }));
		CHECK(buffer.allocateFlexible(pageSize, pageSize).first == nullptr);
		CHECK(buffer.allocatePageAligned(pageSize).first == nullptr);

		// Zero-sized requests return {nullptr, 0} without throwing.
		CHECK(buffer.allocate(0, 0).first == nullptr);
		CHECK(buffer.tryAllocate(0, 0).first == nullptr);
		CHECK(buffer.allocateFlexible(0, 0).first == nullptr);
		CHECK(buffer.tryAllocate(0, 0).second == 0);

		// Huge / overflowing requests fail cleanly.
		CHECK(buffer.tryAllocate(1, std::numeric_limits<uintptr_t>::max()).first == nullptr);
		CHECK(buffer.tryAllocate(std::numeric_limits<uintptr_t>::max(), std::numeric_limits<uintptr_t>::max()).first ==
		      nullptr);
		CHECK(buffer.allocateFlexible(std::numeric_limits<uintptr_t>::max(), std::numeric_limits<uintptr_t>::max())
		          .first == nullptr);
		// minSize > desiredSize is rejected cleanly.
		CHECK(buffer.tryAllocate(2 * pageSize, pageSize).first == nullptr);

		// Null deallocation is a no-op.
		const MemoryBufferStats beforeNull = buffer.getStats();
		buffer.deallocate(nullptr);
		buffer.deallocate(nullptr, 0);
		buffer.deallocatePageAligned(nullptr, 0);
		CHECK_EQ(buffer.getStats().deallocation_requests, beforeNull.deallocation_requests);

		buffer.deallocate(first.first);

		// Constructor failure (overflowing arena size) leaves the buffer uninitialized.
		bool constructed = false;
		try {
			MemoryBuffer uninitialized(std::numeric_limits<uint64_t>::max());
			constructed = true;
			CHECK(!uninitialized.isInitialized());
			CHECK_EQ(uninitialized.getMemoryRange().first, nullptr);
			CHECK_EQ(uninitialized.getMemoryRange().second, uintptr_t {0});
			CHECK_EQ(uninitialized.getPageCount(), uint64_t {0});
			CHECK_EQ(uninitialized.getBufferSize(), uint64_t {0});
			CHECK_EQ(uninitialized.getMaximumBlockSize(), uint64_t {0});
			CHECK(!uninitialized.contains(&uninitialized));
			CHECK(uninitialized.tryAllocate(pageSize, pageSize).first == nullptr);
			CHECK(throwsBadAlloc([&]() { uninitialized.allocate(pageSize, pageSize); }));
			CHECK(uninitialized.allocateFlexible(pageSize, pageSize).first == nullptr);
			CHECK(uninitialized.allocatePageAligned(pageSize).first == nullptr);
			CHECK(uninitialized.allocate(0, 0).first == nullptr);
			uninitialized.deallocate(nullptr);
			const MemoryBufferStats stats = uninitialized.getStats();
			CHECK_EQ(stats.allocation_requests, uint64_t {4});
			CHECK_EQ(stats.allocation_failures, uint64_t {4});
			CHECK_EQ(stats.current_allocated_bytes, uint64_t {0});
		} catch (...) {
			CHECK(false);
		}
		CHECK(constructed);
	});

	run_case("memory_buffer.flexible_flags_and_zeroing", [] {
		const uint64_t pageSize = MemoryBuffer::defaultPageSize;
		MemoryBuffer buffer(16 * pageSize);

		// Slack rule: desired 4 pages -> 5 is more than 1/8 bigger, so 3 pages suffice.
		auto slack = buffer.allocateFlexible(pageSize, 4 * pageSize);
		REQUIRE(slack.first != nullptr);
		CHECK_EQ(static_cast<uint64_t>(slack.second), 3 * pageSize);
		CHECK(slack.second >= pageSize);
		buffer.deallocate(slack.first, slack.second);

		// Exact class request is rounded up to the next Fibonacci multiple.
		auto exact = buffer.allocateFlexible(4 * pageSize, 4 * pageSize);
		REQUIRE(exact.first != nullptr);
		CHECK_EQ(static_cast<uint64_t>(exact.second), 5 * pageSize);
		buffer.deallocate(exact.first, exact.second);

		// InitZero zeroes a dirty block that is reused.
		auto dirty = buffer.allocateFlexible(pageSize, pageSize);
		REQUIRE(dirty.first != nullptr);
		std::memset(dirty.first, 0xAB, dirty.second);
		buffer.deallocate(dirty.first, dirty.second);
		auto zeroed = buffer.allocateFlexible(pageSize, pageSize, MemorySource::AllocationFlags::InitZero);
		REQUIRE(zeroed.first != nullptr);
		CHECK_EQ(zeroed.first, dirty.first);
		CHECK(allBytesEqual(zeroed.first, zeroed.second, 0));
		buffer.deallocate(zeroed.first, zeroed.second);

		// HugePagesZero also zeroes.
		auto zeroedHuge = buffer.allocatePageAligned(pageSize, MemorySource::AllocationFlags::HugePagesZero);
		REQUIRE(zeroedHuge.first != nullptr);
		CHECK(allBytesEqual(zeroedHuge.first, zeroedHuge.second, 0));
		CHECK_EQ(reinterpret_cast<uintptr_t>(zeroedHuge.first) % MemorySource::getPhysicalPageSize(), uintptr_t {0});
		buffer.deallocatePageAligned(zeroedHuge.first, zeroedHuge.second);

		// FixedSize is ignored: the returned size is class-rounded, but deallocate accepts
		// the original requested size because the descriptor is used.
		auto fixed = buffer.allocateFlexible(100, 100, MemorySource::AllocationFlags::FixedSize);
		REQUIRE(fixed.first != nullptr);
		CHECK_EQ(static_cast<uint64_t>(fixed.second), pageSize);
		static_cast<uint8_t *>(fixed.first)[0] = 42;
		buffer.deallocate(fixed.first, 100);
		CHECK_EQ(buffer.getStats().current_allocated_bytes, uint64_t {0});

		// MemorySource::allocate convenience wrapper reports realSize and honours InitZero.
		MemorySource *source = &buffer;
		CHECK(source->getGlobalMemory() == source);
		uintptr_t realSize = 0;
		void *viaBase = source->allocate(2 * pageSize, MemorySource::AllocationFlags::InitZero, &realSize);
		REQUIRE(viaBase != nullptr);
		CHECK_EQ(static_cast<uint64_t>(realSize), 2 * pageSize);
		CHECK(allBytesEqual(viaBase, realSize, 0));
		source->deallocate(viaBase, 2 * pageSize);
	});

	run_case("memory_buffer.statistics", [] {
		const uint64_t pageSize = MemoryBuffer::defaultPageSize;
		MemoryBuffer buffer(16 * pageSize);

		const MemoryBufferStats initial = buffer.getStats();
		CHECK_EQ(initial.allocation_requests, uint64_t {0});
		CHECK_EQ(initial.allocation_failures, uint64_t {0});
		CHECK_EQ(initial.requested_bytes, uint64_t {0});
		CHECK_EQ(initial.returned_bytes, uint64_t {0});
		CHECK_EQ(initial.deallocation_requests, uint64_t {0});
		CHECK_EQ(initial.deallocated_bytes, uint64_t {0});
		CHECK_EQ(initial.current_allocated_bytes, uint64_t {0});
		CHECK_EQ(initial.high_water_bytes, uint64_t {0});
		CHECK_EQ(initial.splits, uint64_t {0});
		CHECK_EQ(initial.merges, uint64_t {0});
		CHECK_EQ(initial.lock_contentions, uint64_t {0});

		// Zero-sized calls are not counted as requests.
		buffer.tryAllocate(0, 0);
		buffer.allocateFlexible(0, 0);
		buffer.allocate(0, 0);
		const MemoryBufferStats afterZero = buffer.getStats();
		CHECK_EQ(afterZero.allocation_requests, uint64_t {0});
		CHECK_EQ(afterZero.allocation_failures, uint64_t {0});

		auto alloc1 = buffer.tryAllocate(4 * pageSize, 4 * pageSize);
		REQUIRE(alloc1.first != nullptr);
		REQUIRE_EQ(static_cast<uint64_t>(alloc1.second), 5 * pageSize);
		{
			const MemoryBufferStats stats = buffer.getStats();
			CHECK_EQ(stats.allocation_requests, uint64_t {1});
			CHECK_EQ(stats.allocation_failures, uint64_t {0});
			CHECK_EQ(stats.requested_bytes, uint64_t {4 * pageSize});
			CHECK_EQ(stats.returned_bytes, uint64_t {5 * pageSize});
			CHECK_EQ(stats.current_allocated_bytes, uint64_t {5 * pageSize});
			CHECK_EQ(stats.high_water_bytes, uint64_t {5 * pageSize});
			CHECK_EQ(stats.deallocation_requests, uint64_t {0});
			CHECK_EQ(stats.deallocated_bytes, uint64_t {0});
			CHECK_EQ(stats.splits, uint64_t {1});
			CHECK_EQ(stats.merges, uint64_t {0});
		}

		buffer.deallocate(alloc1.first);
		{
			const MemoryBufferStats stats = buffer.getStats();
			CHECK_EQ(stats.deallocation_requests, uint64_t {1});
			CHECK_EQ(stats.deallocated_bytes, uint64_t {5 * pageSize});
			CHECK_EQ(stats.current_allocated_bytes, uint64_t {0});
			CHECK_EQ(stats.high_water_bytes, uint64_t {5 * pageSize});
			CHECK_EQ(stats.merges, uint64_t {1});
		}

		auto a1 = buffer.tryAllocate(pageSize, pageSize);
		REQUIRE(a1.first != nullptr);
		CHECK_EQ(buffer.getStats().splits, uint64_t {2});
		auto a2 = buffer.tryAllocate(pageSize, pageSize);
		REQUIRE(a2.first != nullptr);
		CHECK_EQ(buffer.getStats().splits, uint64_t {3});
		auto a3 = buffer.tryAllocate(pageSize, pageSize);
		REQUIRE(a3.first != nullptr);
		CHECK_EQ(buffer.getStats().splits, uint64_t {3}); // served directly from the free list
		CHECK_EQ(buffer.getStats().current_allocated_bytes, uint64_t {3 * pageSize});
		CHECK_EQ(buffer.getStats().high_water_bytes, uint64_t {5 * pageSize});
		buffer.deallocate(a1.first);
		buffer.deallocate(a2.first);
		buffer.deallocate(a3.first);
		{
			const MemoryBufferStats stats = buffer.getStats();
			CHECK_EQ(stats.allocation_requests, uint64_t {4});
			CHECK_EQ(stats.allocation_failures, uint64_t {0});
			CHECK_EQ(stats.requested_bytes, uint64_t {7 * pageSize});
			CHECK_EQ(stats.returned_bytes, uint64_t {8 * pageSize});
			CHECK_EQ(stats.deallocation_requests, uint64_t {4});
			CHECK_EQ(stats.deallocated_bytes, uint64_t {8 * pageSize});
			CHECK_EQ(stats.current_allocated_bytes, uint64_t {0});
			CHECK_EQ(stats.high_water_bytes, uint64_t {5 * pageSize});
			CHECK(stats.merges >= 2);
		}

		// Failure counters on a fully exhausted buffer.
		MemoryBuffer tiny(2 * pageSize);
		auto whole = tiny.tryAllocate(2 * pageSize, 2 * pageSize);
		REQUIRE(whole.first != nullptr);
		CHECK(tiny.tryAllocate(pageSize, pageSize).first == nullptr);
		CHECK(throwsBadAlloc([&]() { tiny.allocate(pageSize, pageSize); }));
		CHECK(tiny.tryAllocate(1, std::numeric_limits<uintptr_t>::max()).first == nullptr);
		CHECK(
		    tiny.allocateFlexible(std::numeric_limits<uintptr_t>::max(), std::numeric_limits<uintptr_t>::max()).first ==
		    nullptr);
		{
			const MemoryBufferStats stats = tiny.getStats();
			CHECK_EQ(stats.allocation_requests, uint64_t {5});
			CHECK_EQ(stats.allocation_failures, uint64_t {4});
			CHECK_EQ(stats.requested_bytes, uint64_t {2 * pageSize});
			CHECK_EQ(stats.returned_bytes, uint64_t {2 * pageSize});
			CHECK_EQ(stats.current_allocated_bytes, uint64_t {2 * pageSize});
			CHECK_EQ(stats.high_water_bytes, uint64_t {2 * pageSize});
			CHECK_EQ(stats.splits, uint64_t {0});
		}
		tiny.deallocate(whole.first);
		const MemoryBufferStats freed = tiny.getStats();
		CHECK_EQ(freed.current_allocated_bytes, uint64_t {0});
		CHECK_EQ(freed.deallocated_bytes, uint64_t {2 * pageSize});
		CHECK_EQ(freed.merges, uint64_t {0});
	});

	run_case("memory_buffer.random_stress_64k",
	         [] { runRandomStress(256, MemoryBuffer::defaultPageSize, 4000, 0xC0FFEEu); });

	run_case("memory_buffer.random_stress_small_pages", [] { runRandomStress(64, 4096, 1500, 0xBADF00Du); });

	run_case("memory_buffer.multithreaded_allocate_free", [] {
		const uint64_t pageSize = MemoryBuffer::defaultPageSize;
		MemoryBuffer buffer(256 * pageSize);
		const uint64_t actualPageSize = buffer.getPageSize();
		const uint64_t bufferSize = buffer.getBufferSize();
		const uintptr_t base = reinterpret_cast<uintptr_t>(buffer.getMemoryRange().first);
		const unsigned threadCount = 4;
		const unsigned iterations = 2500;

		std::atomic<uint64_t> successes {0};
		std::atomic<uint64_t> failures {0};
		std::atomic<uint64_t> frees {0};
		std::atomic<bool> allOk {true};
		std::vector<std::thread> threads;
		for (unsigned threadIndex = 0; threadIndex < threadCount; ++threadIndex) {
			threads.emplace_back([&, threadIndex]() {
				std::mt19937_64 rng(static_cast<uint64_t>(threadIndex + 1) * 0x9E3779B97F4A7C15ull);
				std::vector<LiveAllocation> live;
				uint8_t nextPattern = static_cast<uint8_t>(threadIndex * 17 + 1);
				bool ok = true;
				auto markFailure = [&]() {
					ok = false;
					allOk.store(false, std::memory_order_relaxed);
				};

				for (unsigned iteration = 0; iteration < iterations; ++iteration) {
					const bool wantAllocate = live.empty() || ((rng() % 100) < 50);
					if (wantAllocate) {
						const uint64_t pages = 1 + (rng() % 8);
						const uintptr_t size = static_cast<uintptr_t>(pages * actualPageSize);
						const auto allocation = buffer.tryAllocate(size, size);
						if (!allocation.first) {
							failures.fetch_add(1, std::memory_order_relaxed);
							continue;
						}
						if (!buffer.contains(allocation.first) || allocation.second < size ||
						    allocation.second % actualPageSize != 0) {
							markFailure();
						}
						const uintptr_t start = reinterpret_cast<uintptr_t>(allocation.first);
						if (start < base || start + allocation.second > base + bufferSize ||
						    (start - base) % actualPageSize != 0 || start % MemorySource::getPhysicalPageSize() != 0) {
							markFailure();
						}
						uint8_t pattern = nextPattern++;
						if (nextPattern == 0) {
							nextPattern = 1;
						}
						writePattern(allocation.first, allocation.second, pattern);
						live.push_back({allocation.first, allocation.second, pattern});
						successes.fetch_add(1, std::memory_order_relaxed);
					} else {
						const std::size_t index = static_cast<std::size_t>(rng() % live.size());
						const LiveAllocation allocation = live[index];
						if (!checkPattern(allocation.ptr, allocation.size, allocation.pattern)) {
							markFailure();
						}
						buffer.deallocate(allocation.ptr);
						live[index] = live.back();
						live.pop_back();
						frees.fetch_add(1, std::memory_order_relaxed);
					}
				}

				while (!live.empty()) {
					const LiveAllocation allocation = live.back();
					live.pop_back();
					if (!checkPattern(allocation.ptr, allocation.size, allocation.pattern)) {
						markFailure();
					}
					buffer.deallocate(allocation.ptr);
					frees.fetch_add(1, std::memory_order_relaxed);
				}
			});
		}
		for (auto &thread : threads) {
			thread.join();
		}
		REQUIRE(allOk.load());

		const MemoryBufferStats stats = buffer.getStats();
		CHECK_EQ(stats.allocation_requests, successes.load() + failures.load());
		CHECK_EQ(stats.allocation_failures, failures.load());
		CHECK_EQ(stats.deallocation_requests, successes.load());
		CHECK_EQ(stats.deallocation_requests, frees.load());
		CHECK_EQ(stats.returned_bytes, stats.deallocated_bytes);
		CHECK_EQ(stats.current_allocated_bytes, uint64_t {0});
		CHECK(stats.requested_bytes <= stats.returned_bytes);
		CHECK(stats.high_water_bytes <= bufferSize);
		CHECK(stats.high_water_bytes <= stats.returned_bytes);
		(void)stats.lock_contentions;
	});

	run_case("memory_buffer.cross_thread_free", [] {
		const uint64_t pageSize = MemoryBuffer::defaultPageSize;
		MemoryBuffer buffer(64 * pageSize);
		uint64_t expectedBytes = 0;
		std::vector<void *> pointers;
		for (unsigned index = 0; index < 16; ++index) {
			const uint64_t pages = 1 + (index % 5);
			const auto allocation = buffer.tryAllocate(pages * pageSize, pages * pageSize);
			REQUIRE(allocation.first != nullptr);
			writePattern(allocation.first, allocation.second, static_cast<uint8_t>(index + 1));
			pointers.push_back(allocation.first);
			expectedBytes += allocation.second;
		}
		std::thread freeEven([&]() {
			for (std::size_t index = 0; index < pointers.size(); index += 2) {
				buffer.deallocate(pointers[index]);
			}
		});
		for (std::size_t index = 1; index < pointers.size(); index += 2) {
			buffer.deallocate(pointers[index]);
		}
		freeEven.join();

		const MemoryBufferStats stats = buffer.getStats();
		CHECK_EQ(stats.returned_bytes, expectedBytes);
		CHECK_EQ(stats.deallocated_bytes, expectedBytes);
		CHECK_EQ(stats.current_allocated_bytes, uint64_t {0});
		CHECK_EQ(stats.deallocation_requests, uint64_t {16});
		const auto all = buffer.tryAllocate(buffer.getMaximumBlockSize(), buffer.getMaximumBlockSize());
		REQUIRE(all.first != nullptr);
		buffer.deallocate(all.first);
	});
}
