//===----------------------------------------------------------------------===//
//                         Umbra MemoryRegion (ported, MVP subset)
//
// Ported from umbra-students/infra/util/MemoryRegion.cpp for the Scope 1 MVP.
// Keep this library free of DuckDB dependencies.
//===----------------------------------------------------------------------===//

#include "umbra_allocator/memory_region.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace umbra_allocator {

namespace {

//===----------------------------------------------------------------------===//
// Size classes
//===----------------------------------------------------------------------===//

constexpr uintptr_t smallAllocationSize = MemoryRegionBase::smallAllocationSize;
constexpr uintptr_t smallAllocationSizeClass = MemoryRegionBase::smallAllocationSizeClass;
constexpr uintptr_t smallAllocationClassSize = MemoryRegionBase::smallAllocationClassSize;
constexpr uintptr_t largePageLimit = MemoryRegionBase::largePageLimit;

constexpr uintptr_t divCeil(uintptr_t a, uintptr_t b) noexcept {
	return (a + b - 1) / b;
}

//! The size class for a given size.
constexpr uintptr_t sizeClass(uintptr_t size) noexcept {
	return (size < smallAllocationSize) ? divCeil(size, smallAllocationClassSize)
	                                    : (divCeil(size, smallAllocationSize) + smallAllocationSizeClass - 1);
}

//! The maximum size for a given class.
constexpr uintptr_t classSize(uintptr_t sc) noexcept {
	return (sc <= smallAllocationSizeClass) ? (sc * smallAllocationClassSize)
	                                        : ((sc - smallAllocationSizeClass + 1) * smallAllocationSize);
}

//! The number of classes.
constexpr std::size_t classCount =
    static_cast<std::size_t>(divCeil(largePageLimit, smallAllocationSize) + smallAllocationSizeClass);

//===----------------------------------------------------------------------===//
// Internal data structures
//===----------------------------------------------------------------------===//

struct Entry {
	Entry *next;
	Entry *nextGroup;
};

struct MemoryChunk {
	MemoryChunk *next;
	uint64_t size;
};

//! A spare free range, stored at the begin of the range.
struct SpareRange {
	SpareRange *next;
	std::byte *end;
};

//! Packed header stored at the end of a large allocation (at ptr + resultSize).
#if defined(_MSC_VER)
#pragma pack(push, 1)
#endif
struct
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((packed))
#endif
    LargeMemoryChunk {
	LargeMemoryChunk *previous, *next;
	uint64_t allocationSizeAndFlags;
	uint64_t usableSize;

	static constexpr uint64_t allocationSizeMask = (uint64_t {1} << 63) - 1;

	void setSize(uintptr_t allocationSize, uint64_t usable, bool isPageAligned) noexcept {
		assert(usable <= allocationSize - sizeof(LargeMemoryChunk));
		assert((static_cast<uint64_t>(allocationSize) & ~allocationSizeMask) == 0);
		allocationSizeAndFlags = static_cast<uint64_t>(allocationSize) |
		                         (static_cast<uint64_t>(isPageAligned) << 63);
		this->usableSize = usable;
	}
	uint64_t getAllocationSize() const noexcept {
		return allocationSizeAndFlags & allocationSizeMask;
	}
	bool isPageAligned() const noexcept {
		return (allocationSizeAndFlags & (uint64_t {1} << 63)) != 0;
	}
	uint64_t getUsableSize() const noexcept {
		return usableSize;
	}
	void *getData() noexcept {
		return reinterpret_cast<std::byte *>(this) - usableSize;
	}
};
#if defined(_MSC_VER)
#pragma pack(pop)
#endif

//! Number of cache-line padded stat shards.
constexpr std::size_t statShardCount = 64;

std::atomic<uint32_t> nextThreadShard {0};

inline uint32_t getThreadShard() noexcept {
	static thread_local uint32_t shard =
	    nextThreadShard.fetch_add(1, std::memory_order_relaxed) % statShardCount;
	return shard;
}

//! Per-thread cache-line-padded counters for the hot allocation/deallocation paths.
struct StatShard {
	alignas(64) std::atomic<uint64_t> allocationRequests {0};
	std::atomic<uint64_t> allocationFailures {0};
	std::atomic<uint64_t> requestedBytes {0};
	std::atomic<uint64_t> returnedBytes {0};
	std::atomic<uint64_t> deallocationRequests {0};
	std::atomic<uint64_t> deallocatedBytes {0};
	std::atomic<uint64_t> smallAllocations {0};
	std::atomic<uint64_t> largeAllocations {0};
	std::atomic<uint64_t> localFreeListHits {0};
	std::atomic<uint64_t> localRangeCacheHits {0};
	std::atomic<uint64_t> slowPathAllocations {0};
	std::atomic<uint64_t> slowPathDeallocations {0};
	std::atomic<uint64_t> refills {0};
	std::atomic<uint64_t> refillBytes {0};
	std::atomic<uint64_t> refillFailures {0};
	std::atomic<uint64_t> upstreamFailures {0};
};

//! A thread-local free-range cache.
struct FreeRangeCache {
	//! The generation (used to detect deallocateAll)
	uint64_t generation = 0;
	//! The free range
	std::byte *begin = nullptr, *end = nullptr;
};

//! A thread-local free list.
struct FreeList {
	//! A list of free entries
	struct ListEntry {
		//! The capacity, set once by the free list
		uint64_t capacity = 0;
		//! The number of entries
		uint64_t count = 0;
		//! The first group
		Entry *group1 = nullptr;
		//! The second group
		Entry *group2 = nullptr;

		bool empty() const noexcept {
			return count == 0;
		}
		bool full() const noexcept {
			return count == capacity;
		}
		bool useGroup2() const noexcept {
			return count >= capacity / 2;
		}
		//! Push an entry, the list must not be full
		void push(Entry *entry) noexcept {
			assert(!full());
			auto &group = useGroup2() ? group2 : group1;
			entry->next = group;
			entry->nextGroup = nullptr;
			group = entry;
			++count;
		}
		//! Pop an entry, the list must not be empty
		Entry *pop() noexcept {
			assert(!empty());
			--count;
			auto &group = useGroup2() ? group2 : group1;
			auto *result = group;
			group = result->next;
			return result;
		}
		void reset() noexcept {
			count = 0;
			group1 = group2 = nullptr;
		}
	};

	//! The generation (used to detect deallocateAll)
	uint64_t generation = static_cast<uint64_t>(-1);
	//! The free entries
	std::array<ListEntry, classCount> freeEntries {};

	FreeList() {
		for (std::size_t sc = 0; sc != classCount; ++sc) {
			freeEntries[sc].capacity =
			    std::max<uint64_t>(4, largePageLimit / std::max<uintptr_t>(smallAllocationClassSize, classSize(sc))) *
			    2;
		}
	}

	//! Get the list of a size class. The lists drop the entries of an older generation.
	ListEntry &get(uintptr_t sc, uint64_t currentGeneration) noexcept {
		if (generation != currentGeneration) {
			for (auto &list : freeEntries) {
				list.reset();
			}
			generation = currentGeneration;
		}
		return freeEntries[sc];
	}
};

struct ThreadState {
	FreeRangeCache freeRangeCache {};
	FreeList freeList {};
};

//! Per-thread registry of thread-local states, indexed by a recyclable region slot id.
//! Slots are versioned: when a region dies its slot is returned and reused with a new version,
//! so a thread discards stale entries instead of retaining one state per historical region.
struct ThreadRegistry {
	struct Entry {
		uint64_t version = 0;
		std::unique_ptr<ThreadState> state;
	};
	std::vector<Entry> slots;
};

ThreadRegistry &threadRegistry() {
	thread_local ThreadRegistry registry;
	return registry;
}

struct SlotAllocator {
	std::mutex mutex;
	struct FreeSlot {
		uint64_t slot;
		uint64_t version;
	};
	std::vector<FreeSlot> freeSlots;
	uint64_t nextSlot = 0;
};

SlotAllocator &slotAllocator() {
	static SlotAllocator allocator;
	return allocator;
}

inline uintptr_t rangeSize(const std::byte *begin, const std::byte *end) noexcept {
	if (!begin || !end || end <= begin) {
		return 0;
	}
	return static_cast<uintptr_t>(end - begin);
}

inline bool hasFlag(MemorySource::AllocationFlags flags, MemorySource::AllocationFlags flag) noexcept {
	return (static_cast<unsigned>(flags) & static_cast<unsigned>(flag)) != 0;
}

inline MemorySource::AllocationFlags clearFixed(MemorySource::AllocationFlags flags) noexcept {
	return static_cast<MemorySource::AllocationFlags>(static_cast<unsigned>(flags) &
	                                                  ~static_cast<unsigned>(MemorySource::AllocationFlags::FixedSize));
}

} // namespace

//===----------------------------------------------------------------------===//
// Impl
//===----------------------------------------------------------------------===//

struct MemoryRegionBase::Impl {
	//! Recyclable thread-local registry slot and its version
	uint64_t slot;
	uint64_t slotVersion;
	//! A generation counter to invalidate caches
	uint64_t generation;

	//! The free range in the current chunk (if any)
	alignas(64) std::atomic<std::byte *> freeRangeBegin;
	//! The end of the free range
	std::atomic<std::byte *> freeRangeEnd;

	//! Synchronization for chunk lists, spare ranges and refill installation
	alignas(64) std::mutex mutex;
	//! All memory chunks for small blocks
	MemoryChunk *memoryChunks;
	//! Live large blocks, in the same mutex-protected list as Umbra
	LargeMemoryChunk *largeMemoryChunksBegin = nullptr;
	LargeMemoryChunk *largeMemoryChunksEnd = nullptr;
	//! The total size of small blocks (bytes of usable chunk memory)
	std::atomic<uintptr_t> memoryChunksSize;
	//! Free ranges that lost against a larger free range when refills raced
	SpareRange *spareRanges;
	//! The upstream source
	MemorySource *memSource;

	//! The bytes that refills in flight will add to the free range, minus the claims of waiting threads
	alignas(64) std::atomic<int64_t> incomingBytes;
	//! Incremented whenever a refill finishes, threads waiting for a refill park on it
	std::atomic<uint64_t> refillEpoch;

	//! Waiters block on refillEpoch using this mutex/condition variable
	alignas(64) std::mutex waiterMutex;
	std::condition_variable waiterCv;

	//! The global free list
	alignas(64) std::atomic<Entry *> globalFreeList[classCount];

	//! Whether hot-path statistics are enabled
	bool trackStats;
	//! Sharded hot-path statistics (relaxed atomics; normally one writer per shard)
	std::array<StatShard, statShardCount> statShards {};
	//! Global chunk accounting (updated on refills / resets)
	std::atomic<uint64_t> chunkBytesCurrent {0};
	std::atomic<uint64_t> chunkBytesHighWater {0};

	StatShard &stats() noexcept {
		return statShards[getThreadShard()];
	}

	void addStat(std::atomic<uint64_t> StatShard::*counter, uint64_t value = 1) noexcept {
		if (trackStats) {
			(stats().*counter).fetch_add(value, std::memory_order_relaxed);
		}
	}

	Impl(MemorySource *source, std::byte *internalBegin, std::byte *internalEnd, bool trackStats_p)
	    : slot(0), slotVersion(0), generation(0), freeRangeBegin(internalBegin),
	      freeRangeEnd(internalEnd), memoryChunks(nullptr),
	      memoryChunksSize(rangeSize(internalBegin, internalEnd)), spareRanges(nullptr),
	      memSource(source), incomingBytes(0), refillEpoch(0), trackStats(trackStats_p) {
		auto &allocator = slotAllocator();
		{
			std::lock_guard<std::mutex> lock(allocator.mutex);
			if (!allocator.freeSlots.empty()) {
				auto freeSlot = allocator.freeSlots.back();
				allocator.freeSlots.pop_back();
				slot = freeSlot.slot;
				slotVersion = freeSlot.version + 1;
			} else {
				slot = allocator.nextSlot++;
				slotVersion = 1;
			}
		}
		for (auto &list : globalFreeList) {
			list.store(nullptr, std::memory_order_relaxed);
		}
		const uint64_t initialBytes = static_cast<uint64_t>(rangeSize(internalBegin, internalEnd));
		chunkBytesCurrent.store(initialBytes, std::memory_order_relaxed);
		chunkBytesHighWater.store(initialBytes, std::memory_order_relaxed);
	}

	~Impl() {
		auto &allocator = slotAllocator();
		std::lock_guard<std::mutex> lock(allocator.mutex);
		allocator.freeSlots.push_back({slot, slotVersion});
	}

	//===------------------------------------------------------------------===//
	// Thread-local registry access
	//===------------------------------------------------------------------===//

	ThreadState &threadState() {
		auto &registry = threadRegistry();
		if (slot >= registry.slots.size()) {
			registry.slots.resize(static_cast<std::size_t>(slot) + 1);
		}
		auto &entry = registry.slots[static_cast<std::size_t>(slot)];
		if (!entry.state || entry.version != slotVersion) {
			entry.state = std::make_unique<ThreadState>();
			entry.version = slotVersion;
		}
		return *entry.state;
	}

	ThreadState *tryThreadState() noexcept {
		auto &registry = threadRegistry();
		if (slot >= registry.slots.size()) {
			return nullptr;
		}
		auto &entry = registry.slots[static_cast<std::size_t>(slot)];
		if (!entry.state || entry.version != slotVersion) {
			return nullptr;
		}
		return entry.state.get();
	}

	//===------------------------------------------------------------------===//
	// Stats helpers
	//===------------------------------------------------------------------===//

	void addChunkBytes(uint64_t bytes) noexcept {
		if (!trackStats) {
			return;
		}
		const uint64_t current = chunkBytesCurrent.fetch_add(bytes, std::memory_order_relaxed) + bytes;
		uint64_t previous = chunkBytesHighWater.load(std::memory_order_relaxed);
		while (current > previous &&
		       !chunkBytesHighWater.compare_exchange_weak(previous, current, std::memory_order_relaxed)) {
		}
	}

	//===------------------------------------------------------------------===//
	// Free lists
	//===------------------------------------------------------------------===//

	void enqueueFreeList(uintptr_t sc, Entry *entry) {
		auto &localList = threadState().freeList.get(sc, generation);
		if (localList.full()) {
			assert(localList.count % 2 == 0);
			// Add the first group to the global free list
			Entry *group = localList.group1;
			auto &globalList = globalFreeList[sc];
			Entry *expected = globalList.load(std::memory_order_relaxed);
			do {
				group->nextGroup = expected;
			} while (!globalList.compare_exchange_weak(expected, group, std::memory_order_release,
			                                           std::memory_order_relaxed));
			localList.group1 = localList.group2;
			localList.group2 = nullptr;
			localList.count /= 2;
		}
		localList.push(entry);
	}

	Entry *dequeueFreeList(uintptr_t sc) {
		auto &localList = threadState().freeList.get(sc, generation);
		if (localList.empty()) {
			assert(localList.group1 == nullptr && localList.group2 == nullptr);
			auto &globalList = globalFreeList[sc];
			Entry *group = globalList.load(std::memory_order_acquire);
			while (group && !globalList.compare_exchange_weak(group, group->nextGroup, std::memory_order_acq_rel,
			                                                  std::memory_order_acquire)) {
			}
			if (!group) {
				return nullptr;
			}
			localList.count = localList.capacity / 2;
			localList.group1 = group;
		}
		return localList.pop();
	}

	//===------------------------------------------------------------------===//
	// Refill waiter
	//===------------------------------------------------------------------===//

	void waitForEpoch(uint64_t expectedEpoch) {
		std::unique_lock<std::mutex> lock(waiterMutex);
		waiterCv.wait(lock,
		              [this, expectedEpoch] { return refillEpoch.load(std::memory_order_acquire) != expectedEpoch; });
	}

	//! Complete a refill (successfully or not): restore the promise and wake all waiters.
	void finishRefill(int64_t promise) noexcept {
		incomingBytes.fetch_sub(promise);
		{
			std::lock_guard<std::mutex> lock(waiterMutex);
			refillEpoch.fetch_add(1, std::memory_order_release);
			waiterCv.notify_all();
		}
	}

	//! RAII guard ensuring a refill finishes (including on exceptions).
	struct RefillCompletion {
		Impl *impl;
		int64_t promise;
		bool active = true;

		RefillCompletion(Impl *impl, int64_t promise) noexcept : impl(impl), promise(promise) {
		}
		void finish() noexcept {
			if (active) {
				active = false;
				impl->finishRefill(promise);
			}
		}
		~RefillCompletion() noexcept {
			if (active) {
				impl->finishRefill(promise);
			}
		}
	};

	//===------------------------------------------------------------------===//
	// Large allocations
	//===------------------------------------------------------------------===//

	void registerLargeChunk(LargeMemoryChunk *chunk) {
		std::lock_guard<std::mutex> lock(mutex);
		if (largeMemoryChunksEnd) {
			largeMemoryChunksEnd->next = chunk;
		} else {
			largeMemoryChunksBegin = chunk;
		}
		chunk->previous = largeMemoryChunksEnd;
		chunk->next = nullptr;
		largeMemoryChunksEnd = chunk;
	}

	std::pair<void *, uintptr_t> allocateLarge(uintptr_t desiredClassSize, uintptr_t desiredSize,
	                                           MemorySource::AllocationFlags flags) {
		if (!memSource) {
			return {nullptr, 0};
		}
		auto *global = memSource->getGlobalMemory();
		if (!global) {
			return {nullptr, 0};
		}
		if (desiredClassSize > std::numeric_limits<uintptr_t>::max() - sizeof(LargeMemoryChunk)) {
			addStat(&StatShard::upstreamFailures, 1);
			return {nullptr, 0};
		}
		const uintptr_t requestSize = desiredClassSize + sizeof(LargeMemoryChunk);
		auto [mem, allocatedSize] = global->allocateFlexible(requestSize, requestSize, clearFixed(flags));
		if (!mem || allocatedSize < sizeof(LargeMemoryChunk) || allocatedSize < requestSize) {
			if (mem && allocatedSize > 0) {
				global->deallocate(mem, allocatedSize);
			}
			addStat(&StatShard::upstreamFailures, 1);
			return {nullptr, 0};
		}
		const uintptr_t resultSize = hasFlag(flags, MemorySource::AllocationFlags::FixedSize)
		                                 ? desiredSize
		                                 : (allocatedSize - sizeof(LargeMemoryChunk));
		if (resultSize < desiredSize || resultSize > allocatedSize - sizeof(LargeMemoryChunk)) {
			global->deallocate(mem, allocatedSize);
			addStat(&StatShard::upstreamFailures, 1);
			return {nullptr, 0};
		}
		auto *chunk = reinterpret_cast<LargeMemoryChunk *>(static_cast<std::byte *>(mem) + resultSize);
		chunk->setSize(allocatedSize, resultSize, false);
		if (hasFlag(flags, MemorySource::AllocationFlags::InitZero)) {
			std::memset(mem, 0, resultSize);
		}
		registerLargeChunk(chunk);
		return {mem, resultSize};
	}

	std::pair<void *, uintptr_t> allocateLargePageAligned(uintptr_t desiredClassSize, uintptr_t size,
	                                                      MemorySource::AllocationFlags flags) {
		if (!memSource) {
			return {nullptr, 0};
		}
		auto *global = memSource->getGlobalMemory();
		if (!global) {
			return {nullptr, 0};
		}
		if (desiredClassSize > std::numeric_limits<uintptr_t>::max() - sizeof(LargeMemoryChunk)) {
			addStat(&StatShard::upstreamFailures, 1);
			return {nullptr, 0};
		}
		const uintptr_t requestSize = desiredClassSize + sizeof(LargeMemoryChunk);
		auto [mem, memSize] = global->allocatePageAligned(requestSize, clearFixed(flags));
		if (!mem || memSize < sizeof(LargeMemoryChunk) || memSize < requestSize) {
			if (mem && memSize > 0) {
				global->deallocatePageAligned(mem, memSize);
			}
			addStat(&StatShard::upstreamFailures, 1);
			return {nullptr, 0};
		}
		const uintptr_t resultSize =
		    hasFlag(flags, MemorySource::AllocationFlags::FixedSize) ? size : (memSize - sizeof(LargeMemoryChunk));
		if (resultSize < size || resultSize > memSize - sizeof(LargeMemoryChunk)) {
			global->deallocatePageAligned(mem, memSize);
			addStat(&StatShard::upstreamFailures, 1);
			return {nullptr, 0};
		}
		auto *chunk = reinterpret_cast<LargeMemoryChunk *>(static_cast<std::byte *>(mem) + resultSize);
		chunk->setSize(memSize, resultSize, true);
		if (hasFlag(flags, MemorySource::AllocationFlags::InitZero)) {
			std::memset(mem, 0, resultSize);
		}
		registerLargeChunk(chunk);
		return {mem, resultSize};
	}

	void deallocateLarge(void *ptr, uintptr_t size) noexcept {
		auto *chunk = reinterpret_cast<LargeMemoryChunk *>(static_cast<std::byte *>(ptr) + size);
		uint64_t allocationSize;
		bool pageAligned;
		{
			assert(chunk->getData() == ptr);
			assert(chunk->getUsableSize() == size);
			std::lock_guard<std::mutex> lock(mutex);
			allocationSize = chunk->getAllocationSize();
			pageAligned = chunk->isPageAligned();
			if (chunk->previous) {
				chunk->previous->next = chunk->next;
			} else {
				largeMemoryChunksBegin = chunk->next;
			}
			if (chunk->next) {
				chunk->next->previous = chunk->previous;
			} else {
				largeMemoryChunksEnd = chunk->previous;
			}
		}
		if (!memSource) {
			return;
		}
		auto *global = memSource->getGlobalMemory();
		if (!global) {
			return;
		}
		if (pageAligned) {
			global->deallocatePageAligned(ptr, allocationSize);
		} else {
			global->deallocate(ptr, allocationSize);
		}
	}

	//===------------------------------------------------------------------===//
	// Allocation
	//===------------------------------------------------------------------===//

	std::pair<void *, uintptr_t> allocateFlexible(uintptr_t minSize, uintptr_t desiredSize,
	                                              MemorySource::AllocationFlags flags) {
		if (!minSize || !desiredSize) {
			return {nullptr, 0};
		}
		if (trackStats) {
			auto &s = stats();
			s.allocationRequests.fetch_add(1, std::memory_order_relaxed);
		}
		if (minSize > desiredSize) {
			addStat(&StatShard::allocationFailures);
			return {nullptr, 0};
		}
		auto result = allocateFlexibleCore(minSize, desiredSize, flags);
		if (trackStats) {
			auto &s = stats();
			if (result.first) {
				s.requestedBytes.fetch_add(minSize, std::memory_order_relaxed);
				s.returnedBytes.fetch_add(result.second, std::memory_order_relaxed);
				if (classSize(sizeClass(desiredSize)) < largePageLimit) {
					s.smallAllocations.fetch_add(1, std::memory_order_relaxed);
				} else {
					s.largeAllocations.fetch_add(1, std::memory_order_relaxed);
				}
			} else {
				s.allocationFailures.fetch_add(1, std::memory_order_relaxed);
			}
		}
		return result;
	}

	std::pair<void *, uintptr_t> allocateFlexibleCore(uintptr_t minSize, uintptr_t desiredSize,
	                                                  MemorySource::AllocationFlags flags) {
		const uintptr_t desiredSizeClass = sizeClass(desiredSize);
		const uintptr_t desiredClassSize = classSize(desiredSizeClass);
		if (desiredClassSize < largePageLimit && !hasFlag(flags, MemorySource::AllocationFlags::InitZero)) {
			if (auto *state = tryThreadState()) {
				if (state->freeList.generation == generation) {
					auto &localList = state->freeList.freeEntries[desiredSizeClass];
					if (!localList.empty()) {
						addStat(&StatShard::localFreeListHits, 1);
						return {localList.pop(), desiredClassSize};
					}
				}
				auto &cache = state->freeRangeCache;
				if (cache.generation == generation && rangeSize(cache.begin, cache.end) >= desiredClassSize) {
					addStat(&StatShard::localRangeCacheHits, 1);
					void *result = cache.begin;
					cache.begin += desiredClassSize;
					return {result, desiredClassSize};
				}
			}
		}
		return allocateFlexibleSlow(minSize, desiredSize, flags);
	}

	std::pair<void *, uintptr_t> allocateFlexibleSlow(uintptr_t minSize, uintptr_t desiredSize,
	                                                  MemorySource::AllocationFlags flags) {
		addStat(&StatShard::slowPathAllocations, 1);
		const uintptr_t desiredSizeClass = sizeClass(desiredSize);
		const uintptr_t desiredClassSize = classSize(desiredSizeClass);

		// Large allocation?
		if (desiredClassSize >= largePageLimit) {
			return allocateLarge(desiredClassSize, desiredSize, flags);
		}

		// Check the thread-local cache
		auto &state = threadState();
		auto &localFreeRangeCache = state.freeRangeCache;
		if (localFreeRangeCache.generation != generation) {
			localFreeRangeCache.begin = localFreeRangeCache.end = nullptr;
			localFreeRangeCache.generation = generation;
		}

		// Reuse an entry that this thread freed
		if (!state.freeList.get(desiredSizeClass, generation).empty()) {
			auto *result = dequeueFreeList(desiredSizeClass);
			addStat(&StatShard::localFreeListHits, 1);
			if (hasFlag(flags, MemorySource::AllocationFlags::InitZero)) {
				std::memset(result, 0, desiredClassSize);
			}
			return {result, desiredClassSize};
		}

		// Do we have space in our local cache?
		const uintptr_t effectiveMinSize = classSize(sizeClass(minSize));
		if (rangeSize(localFreeRangeCache.begin, localFreeRangeCache.end) >= effectiveMinSize) {
			void *result = localFreeRangeCache.begin;
			const uintptr_t availableSize = rangeSize(localFreeRangeCache.begin, localFreeRangeCache.end);
			auto sc = sizeClass(availableSize);
			uintptr_t size = classSize(sc);
			if (size > availableSize) {
				--sc;
				size = classSize(sc);
			}
			if (size > desiredClassSize) {
				size = desiredClassSize;
			}
			assert(size >= sizeof(void *));
			localFreeRangeCache.begin += size;
			if (hasFlag(flags, MemorySource::AllocationFlags::InitZero)) {
				std::memset(result, 0, size);
			}
			addStat(&StatShard::localRangeCacheHits, 1);
			assert(size >= minSize);
			return {result, size};
		}

		const uintptr_t resultSize = desiredClassSize;
		// Check free list first
		if (auto *result = dequeueFreeList(desiredSizeClass)) {
			addStat(&StatShard::localFreeListHits, 1);
			if (hasFlag(flags, MemorySource::AllocationFlags::InitZero)) {
				std::memset(result, 0, resultSize);
			}
			assert(resultSize >= minSize);
			return {result, resultSize};
		}

		// Logic to release a range of bytes from the free range
		auto releaseFreeRange = [this](std::byte *begin, std::byte *end) {
			if (begin != end) {
				const uintptr_t size = rangeSize(begin, end);
				if (size < smallAllocationClassSize) {
					return;
				}
				assert(begin + smallAllocationClassSize <= end);
				// We might have to pick the next lower class
				uint64_t c = sizeClass(size);
				if (classSize(c) > size) {
					if (c == 0) {
						return;
					}
					--c;
				}
				// Add to free list
				if (c < classCount) {
					enqueueFreeList(c, reinterpret_cast<Entry *>(begin));
				}
			}
		};

		// No entry in free list, but perhaps we still have space in free range
		if (memoryChunksSize.load(std::memory_order_relaxed) >= largePageLimit) {
			// When allocating a lot of memory we start filling thread-local caches, too
			while (true) {
				auto begin = freeRangeBegin.load();
				auto end = freeRangeEnd.load();
				const uintptr_t available = rangeSize(begin, end);
				if (available >= resultSize) {
					auto result = begin;
					const uintptr_t take =
					    std::max<uintptr_t>(resultSize, std::min<uintptr_t>(available, largePageLimit));
					auto desiredBegin = begin + take;
					if (!freeRangeBegin.compare_exchange_weak(begin, desiredBegin)) {
						continue;
					}
					if (static_cast<uintptr_t>(desiredBegin - result) > resultSize) {
						if (localFreeRangeCache.begin != localFreeRangeCache.end) {
							releaseFreeRange(localFreeRangeCache.begin, localFreeRangeCache.end);
						}
						localFreeRangeCache.begin = result + resultSize;
						localFreeRangeCache.end = desiredBegin;
					}
					if (hasFlag(flags, MemorySource::AllocationFlags::InitZero)) {
						std::memset(result, 0, resultSize);
					}
					assert(resultSize >= minSize);
					return {result, resultSize};
				}
				break;
			}
		} else {
			while (true) {
				auto begin = freeRangeBegin.load();
				auto end = freeRangeEnd.load();
				if (rangeSize(begin, end) >= resultSize) {
					auto result = begin;
					if (!freeRangeBegin.compare_exchange_weak(begin, begin + resultSize)) {
						continue;
					}
					if (hasFlag(flags, MemorySource::AllocationFlags::InitZero)) {
						std::memset(result, 0, resultSize);
					}
					assert(resultSize >= minSize);
					return {result, resultSize};
				}
				break;
			}
		}

		// Replace the free range, must hold the mutex. Note that the free range is read without mutex, too,
		// therefore store order matters.
		auto exchangeFreeRange = [this](std::byte *newBegin, std::byte *newEnd) -> std::pair<std::byte *, std::byte *> {
			auto begin = freeRangeBegin.load();
			auto end = freeRangeEnd.load();
			while (!freeRangeBegin.compare_exchange_weak(begin, end)) {
			}
			freeRangeEnd.store(nullptr);
			freeRangeBegin.store(newBegin);
			freeRangeEnd.store(newEnd);
			return {begin, end};
		};

		// Lock-free operations failed. Refill the free range, unless the refills in flight cover our request.
		std::byte *result = nullptr;
		while (true) {
			uintptr_t chunksSize;
			// The old free range, released after unlocking as it touches its memory
			std::byte *releaseBegin = nullptr, *releaseEnd = nullptr;
			{
				std::lock_guard<std::mutex> lock(mutex);

				// Check free range again
				while (true) {
					auto begin = freeRangeBegin.load();
					auto end = freeRangeEnd.load();
					if (rangeSize(begin, end) >= resultSize &&
					    freeRangeBegin.compare_exchange_weak(begin, begin + resultSize)) {
						result = begin;
						break;
					}
					if (rangeSize(begin, end) < resultSize) {
						break;
					}
				}

				// Use a spare range from an earlier race, it is larger than any small allocation
				if (!result && spareRanges) {
					auto *spare = spareRanges;
					spareRanges = spare->next;
					std::byte *spareBegin = reinterpret_cast<std::byte *>(spare);
					std::byte *spareEnd = spare->end;
					result = spareBegin;
					auto exchanged = exchangeFreeRange(spareBegin + resultSize, spareEnd);
					releaseBegin = exchanged.first;
					releaseEnd = exchanged.second;
				}
				chunksSize = memoryChunksSize.load(std::memory_order_relaxed);
			}
			releaseFreeRange(releaseBegin, releaseEnd);
			if (result) {
				break;
			}

			if (!memSource) {
				return {nullptr, 0};
			}

			// Wait for the refills in flight if they bring enough memory for us. In the large mode the lock-free
			// path takes up to largePageLimit bytes for the thread-local cache. The epoch is read before claiming,
			// so that a refill finishing in between does not leave us waiting.
			const int64_t claim = static_cast<int64_t>(
			    (chunksSize >= largePageLimit) ? std::max<uintptr_t>(resultSize, largePageLimit) : resultSize);
			const auto epoch = refillEpoch.load();
			auto incoming = incomingBytes.load();
			bool claimed = false;
			while ((incoming >= claim) &&
			       !(claimed = incomingBytes.compare_exchange_weak(incoming, incoming - claim))) {
			}
			if (claimed) {
				waitForEpoch(epoch);
				incomingBytes.fetch_add(claim);

				// All waiters wake at once, try the new free range once without the mutex
				auto begin = freeRangeBegin.load();
				auto end = freeRangeEnd.load();
				if (rangeSize(begin, end) >= resultSize &&
				    freeRangeBegin.compare_exchange_strong(begin, begin + resultSize)) {
					result = begin;
					break;
				}
				continue;
			}

			// Allocate a new chunk. The upstream allocation runs without the mutex, it can be slow.
			const uintptr_t minChunkSize =
			    std::max<uintptr_t>((chunksSize / 8) + (2 * desiredSize), uintptr_t {1} << 15);
			const uintptr_t newSize = classSize(sizeClass(minChunkSize));
			const int64_t promise = static_cast<int64_t>(newSize - resultSize);
			incomingBytes.fetch_add(promise);
			RefillCompletion completion {this, promise};

			auto [ptr, s] = memSource->allocateFlexible(sizeof(MemoryChunk) + newSize, sizeof(MemoryChunk) + newSize);
			// Upstream failure or unusable size: restore the promise, wake waiters, report failure.
			const bool usable =
			    ptr != nullptr && s >= sizeof(MemoryChunk) && (s - sizeof(MemoryChunk)) >= resultSize &&
			    ((s - sizeof(MemoryChunk)) & ~(static_cast<uintptr_t>(smallAllocationClassSize) - 1)) >= resultSize;
			if (!usable) {
				if (ptr && s > 0) {
					memSource->deallocate(ptr, s);
				}
				addStat(&StatShard::refillFailures, 1);
				addStat(&StatShard::upstreamFailures, 1);
				completion.finish();
				return {nullptr, 0};
			}
			auto *newChunk = static_cast<MemoryChunk *>(ptr);
			// Preserve original size for deallocation
			newChunk->size = s;
			const uintptr_t usableSize =
			    (s - sizeof(MemoryChunk)) & ~(static_cast<uintptr_t>(smallAllocationClassSize) - 1);
			result = reinterpret_cast<std::byte *>(newChunk + 1);
			assert((usableSize - resultSize) % smallAllocationClassSize == 0);

			addStat(&StatShard::refills, 1);
			addStat(&StatShard::refillBytes, s);

			// The smaller of the free range and the rest of the new chunk is not needed now
			std::byte *spareBegin = result + resultSize;
			std::byte *spareEnd = result + usableSize;
			{
				std::lock_guard<std::mutex> lock(mutex);
				newChunk->next = memoryChunks;
				memoryChunks = newChunk;
				memoryChunksSize.fetch_add(usableSize, std::memory_order_relaxed);
				addChunkBytes(usableSize);

				// Another refill can have installed a larger free range in the meantime
				auto begin = freeRangeBegin.load();
				auto end = freeRangeEnd.load();
				if (rangeSize(begin, end) < rangeSize(spareBegin, spareEnd)) {
					auto exchanged = exchangeFreeRange(spareBegin, spareEnd);
					spareBegin = exchanged.first;
					spareEnd = exchanged.second;
				}

				// The free lists only hold up to largePageLimit bytes, keep larger ranges for the next refill
				if (rangeSize(spareBegin, spareEnd) > largePageLimit) {
					auto *spare = reinterpret_cast<SpareRange *>(spareBegin);
					spare->next = spareRanges;
					spare->end = spareEnd;
					spareRanges = spare;
					spareBegin = spareEnd;
				}
			}
			completion.finish();
			releaseFreeRange(spareBegin, spareEnd);
			break;
		}

		// Initialize memory if needed
		if (hasFlag(flags, MemorySource::AllocationFlags::InitZero)) {
			std::memset(result, 0, resultSize);
		}

		assert(resultSize >= minSize);
		return {result, resultSize};
	}

	std::pair<void *, uintptr_t> allocatePageAligned(uintptr_t size, MemorySource::AllocationFlags flags) {
		if (!size) {
			return {nullptr, 0};
		}
		if (trackStats) {
			auto &s = stats();
			s.allocationRequests.fetch_add(1, std::memory_order_relaxed);
		}
		auto result = allocatePageAlignedCore(size, flags);
		if (trackStats) {
			auto &s = stats();
			if (result.first) {
				s.requestedBytes.fetch_add(size, std::memory_order_relaxed);
				s.returnedBytes.fetch_add(result.second, std::memory_order_relaxed);
				if (result.second >= largePageLimit) {
					s.largeAllocations.fetch_add(1, std::memory_order_relaxed);
				} else {
					s.smallAllocations.fetch_add(1, std::memory_order_relaxed);
				}
			} else {
				s.allocationFailures.fetch_add(1, std::memory_order_relaxed);
			}
		}
		return result;
	}

	std::pair<void *, uintptr_t> allocatePageAlignedCore(uintptr_t size, MemorySource::AllocationFlags flags) {
		const uintptr_t alignment = MemorySource::getPhysicalPageSize();
		if (size > std::numeric_limits<uintptr_t>::max() - alignment) {
			return {nullptr, 0};
		}
		uintptr_t desiredClassSize = classSize(sizeClass(size));
		uintptr_t availableSize = classSize(std::max<uintptr_t>(sizeClass(size) + 1, sizeClass(size + alignment)));

		// Avoid crossing the large pageLimit further down
		if ((availableSize >= largePageLimit) && (desiredClassSize < largePageLimit)) {
			size = desiredClassSize = availableSize; // We round up here to cross the threshold
		}

		// For large allocations we request aligned memory from upstream
		if (desiredClassSize >= largePageLimit) {
			return allocateLargePageAligned(desiredClassSize, size, flags);
		}

		// We could potentially choose to only allocate (alignment - 8) extra bytes, however, it does make sense
		// to keep the memory aligned.
		auto allocation = allocateFlexibleCore(
		    availableSize, availableSize,
		    static_cast<MemorySource::AllocationFlags>(flags | MemorySource::AllocationFlags::FixedSize));
		auto *ptr = static_cast<std::byte *>(allocation.first);
		if (!ptr) {
			return {nullptr, 0};
		}
		availableSize = allocation.second;
		const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
		assert(!(address & (smallAllocationClassSize - 1)));
		const uintptr_t alignedAddress = (address + alignment - 1) & ~(alignment - 1);
		auto *alignedPtr = reinterpret_cast<std::byte *>(alignedAddress);
		assert(!(alignedAddress & (alignment - 1)));
		const uintptr_t alignSize = alignedAddress - address;
		assert(alignSize < alignment);
		assert(!(alignSize & (smallAllocationClassSize - 1)));

		// We return the range that we have used for alignment (before the actual region)
		for (uintptr_t remaining = alignSize; remaining > 0;) {
			auto sc = sizeClass(remaining);
			if (remaining != classSize(sc)) {
				--sc;
			}
			deallocateCore(ptr + (alignSize - remaining), classSize(sc));
			remaining -= classSize(sc);
		}

		availableSize -= alignSize;
		if (availableSize == classSize(sizeClass(availableSize))) {
			return {alignedPtr, availableSize};
		}

		// We also have to return the space after the region
		const uintptr_t usableSize = classSize(sizeClass(availableSize) - 1);
		for (uintptr_t remaining = availableSize - usableSize; remaining > 0;) {
			auto sc = sizeClass(remaining);
			if (remaining != classSize(sc)) {
				--sc;
			}
			deallocateCore(alignedPtr + usableSize + remaining - classSize(sc), classSize(sc));
			remaining -= classSize(sc);
		}
		assert(usableSize >= size);
		return {alignedPtr, usableSize};
	}

	//===------------------------------------------------------------------===//
	// Deallocation
	//===------------------------------------------------------------------===//

	void deallocate(void *ptr, uintptr_t size) noexcept {
		if (!ptr || !size) {
			return;
		}
		if (trackStats) {
			auto &s = stats();
			s.deallocationRequests.fetch_add(1, std::memory_order_relaxed);
			s.deallocatedBytes.fetch_add(size, std::memory_order_relaxed);
		}
		deallocateCore(ptr, size);
	}

	void deallocateCore(void *ptr, uintptr_t size) noexcept {
		const uint64_t c = sizeClass(size);
		const uint64_t totalSize = classSize(c);
		if (totalSize < largePageLimit) {
			if (auto *state = tryThreadState()) {
				// Detect releases from the local cache
				auto &cache = state->freeRangeCache;
				if (cache.generation == generation && cache.begin == static_cast<std::byte *>(ptr) + totalSize) {
					cache.begin = static_cast<std::byte *>(ptr);
					return;
				}
				// Place the entry in the local free list, the slow path handles a full list
				if (state->freeList.generation == generation) {
					auto &localList = state->freeList.freeEntries[c];
					if (!localList.full()) {
						localList.push(static_cast<Entry *>(ptr));
						return;
					}
				}
			}
		}
		deallocateSlow(ptr, size);
	}

	void deallocateSlow(void *ptr, uintptr_t size) noexcept {
		addStat(&StatShard::slowPathDeallocations, 1);
		const uint64_t c = sizeClass(size);
		const uint64_t totalSize = classSize(c);

		// Large allocation?
		if (totalSize >= largePageLimit) {
			deallocateLarge(ptr, size);
			return;
		}

		// Place entry in the free list; the fast path has already checked for releases from the local cache
		enqueueFreeList(c, static_cast<Entry *>(ptr));
	}

	//===------------------------------------------------------------------===//
	// Reset and stats
	//===------------------------------------------------------------------===//

	void deallocateAll(std::byte *internalBegin, std::byte *internalEnd) {
		// Release all small chunks
		while (memoryChunks) {
			auto *next = memoryChunks->next;
			const uint64_t chunkSize = memoryChunks->size;
			if (memSource) {
				memSource->deallocate(memoryChunks, chunkSize);
			}
			memoryChunks = next;
		}

		// Release all large chunks
		auto *global = memSource ? memSource->getGlobalMemory() : nullptr;
		LargeMemoryChunk *chunk = nullptr;
		{
			std::lock_guard<std::mutex> lock(mutex);
			chunk = largeMemoryChunksBegin;
			largeMemoryChunksBegin = nullptr;
			largeMemoryChunksEnd = nullptr;
		}
		while (chunk) {
			auto *next = chunk->next;
			const uint64_t allocationSize = chunk->getAllocationSize();
			const bool pageAligned = chunk->isPageAligned();
			void *data = chunk->getData();
			if (global) {
				if (pageAligned) {
					global->deallocatePageAligned(data, allocationSize);
				} else {
					global->deallocate(data, allocationSize);
				}
			}
			chunk = next;
		}

		// Reset free lists
		const uintptr_t internalSize = rangeSize(internalBegin, internalEnd);
		freeRangeBegin.store(internalBegin);
		freeRangeEnd.store(internalEnd);
		memoryChunksSize.store(internalSize, std::memory_order_relaxed);
		spareRanges = nullptr;
		for (auto &list : globalFreeList) {
			list.store(nullptr, std::memory_order_relaxed);
		}
		incomingBytes.store(0, std::memory_order_relaxed);
		++generation;
		if (trackStats) {
			chunkBytesCurrent.store(internalSize, std::memory_order_relaxed);
			chunkBytesHighWater.store(internalSize, std::memory_order_relaxed);
		}
	}

	MemoryRegionStats getStats() const {
		MemoryRegionStats s;
		if (!trackStats) {
			return s;
		}
		for (const auto &shard : statShards) {
			s.allocation_requests += shard.allocationRequests.load(std::memory_order_relaxed);
			s.allocation_failures += shard.allocationFailures.load(std::memory_order_relaxed);
			s.requested_bytes += shard.requestedBytes.load(std::memory_order_relaxed);
			s.returned_bytes += shard.returnedBytes.load(std::memory_order_relaxed);
			s.deallocation_requests += shard.deallocationRequests.load(std::memory_order_relaxed);
			s.deallocated_bytes += shard.deallocatedBytes.load(std::memory_order_relaxed);
			s.small_allocations += shard.smallAllocations.load(std::memory_order_relaxed);
			s.large_allocations += shard.largeAllocations.load(std::memory_order_relaxed);
			s.local_free_list_hits += shard.localFreeListHits.load(std::memory_order_relaxed);
			s.local_range_cache_hits += shard.localRangeCacheHits.load(std::memory_order_relaxed);
			s.slow_path_allocations += shard.slowPathAllocations.load(std::memory_order_relaxed);
			s.slow_path_deallocations += shard.slowPathDeallocations.load(std::memory_order_relaxed);
			s.refills += shard.refills.load(std::memory_order_relaxed);
			s.refill_bytes += shard.refillBytes.load(std::memory_order_relaxed);
			s.refill_failures += shard.refillFailures.load(std::memory_order_relaxed);
			s.upstream_failures += shard.upstreamFailures.load(std::memory_order_relaxed);
		}
		s.chunk_bytes_current = chunkBytesCurrent.load(std::memory_order_relaxed);
		s.chunk_bytes_high_water = chunkBytesHighWater.load(std::memory_order_relaxed);
		return s;
	}
};

//===----------------------------------------------------------------------===//
// MemoryRegionBase
//===----------------------------------------------------------------------===//

MemoryRegion::~MemoryRegion() {
	MemoryRegionBase::deallocateAll(embedded, embedded + sizeof(embedded));
}

MemoryRegionBase::~MemoryRegionBase() {
	if (impl_) {
		impl_->deallocateAll(nullptr, nullptr);
	}
}

MemoryRegionBase::MemoryRegionBase() noexcept = default;

MemoryRegionBase::MemoryRegionBase(MemorySource *memorySource, bool trackStats)
    : impl_(new Impl(memorySource, nullptr, nullptr, trackStats)) {
}

MemoryRegionBase::MemoryRegionBase(std::byte *internalBegin, std::byte *internalEnd, MemorySource *memorySource,
                                   bool trackStats)
    : impl_(new Impl(memorySource, internalBegin, internalEnd, trackStats)) {
}

void MemoryRegionBase::deallocateAll(std::byte *internalBegin, std::byte *internalEnd) {
	if (impl_) {
		impl_->deallocateAll(internalBegin, internalEnd);
	}
}

void MemoryRegionBase::swapBase(MemoryRegionBase &other) noexcept {
	impl_.swap(other.impl_);
}

std::pair<void *, uintptr_t> MemoryRegionBase::allocateFlexible(uintptr_t minSize, uintptr_t desiredSize,
                                                                AllocationFlags flags) {
	if (!impl_) {
		return {nullptr, 0};
	}
	return impl_->allocateFlexible(minSize, desiredSize, flags);
}

void MemoryRegionBase::deallocate(void *ptr, uintptr_t size) noexcept {
	if (!impl_) {
		return;
	}
	impl_->deallocate(ptr, size);
}

std::pair<void *, uintptr_t> MemoryRegionBase::allocatePageAligned(uintptr_t size, AllocationFlags flags) {
	if (!impl_) {
		return {nullptr, 0};
	}
	return impl_->allocatePageAligned(size, flags);
}

void MemoryRegionBase::deallocatePageAligned(void *ptr, uintptr_t size) noexcept {
	deallocate(ptr, size);
}

MemorySource *MemoryRegionBase::getMemorySource() const {
	return impl_ ? impl_->memSource : nullptr;
}

MemoryRegionStats MemoryRegionBase::getStats() const {
	if (!impl_) {
		return MemoryRegionStats {};
	}
	return impl_->getStats();
}

} // namespace umbra_allocator
