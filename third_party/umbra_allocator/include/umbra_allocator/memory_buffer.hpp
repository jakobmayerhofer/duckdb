//===----------------------------------------------------------------------===//
//                         Umbra MemoryBuffer (Fibonacci allocator, ported)
//===----------------------------------------------------------------------===//

#pragma once

#include "umbra_allocator/fibonacci.hpp"
#include "umbra_allocator/memory_source.hpp"
#include "umbra_allocator/stats.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <utility>

namespace umbra_allocator {

//! Large in-memory Fibonacci buddy allocator.
//! Base page size defaults to 64 KiB. Serves coarse allocations only; small requests should
//! go through MemoryRegion. Allocation is lock-protected by a single mutex.
class MemoryBuffer final : public MemorySource {
public:
	static constexpr unsigned sizeClassCount = static_cast<unsigned>(Fibonacci::numberCount);
	static constexpr uint64_t defaultPageSize = 64ull * 1024ull;

	//! bufferSize is rounded up to a multiple of pageSize. If the arena memory cannot be
	//! obtained the buffer stays uninitialized and all allocations fail cleanly.
	//! trackStats controls whether hot-path statistics are recorded.
	explicit MemoryBuffer(uint64_t bufferSize, uint64_t pageSize = defaultPageSize, bool trackStats = true);
	~MemoryBuffer() override;

	MemoryBuffer(const MemoryBuffer &) = delete;
	MemoryBuffer &operator=(const MemoryBuffer &) = delete;

	//! Non-throwing allocation, {nullptr, 0} when the buffer cannot satisfy the request.
	std::pair<void *, uintptr_t> tryAllocate(uintptr_t minSize, uintptr_t desiredSize) noexcept;
	//! Allocation; throws std::bad_alloc when it cannot satisfy a non-zero request.
	std::pair<void *, uintptr_t> allocate(uintptr_t minSize, uintptr_t desiredSize);

	//! Memory range of the buffer ({nullptr, 0} if initialization failed).
	std::pair<std::byte *, uintptr_t> getMemoryRange() const noexcept;
	//! Is ptr inside the arena range?
	bool contains(const void *ptr) const noexcept;
	//! Whether the arena memory was allocated successfully.
	bool isInitialized() const noexcept {
		return memory_ != nullptr;
	}
	uint64_t getPageSize() const noexcept {
		return page_size_;
	}
	uint64_t getPageCount() const noexcept {
		return page_count_;
	}
	uint64_t getBufferSize() const noexcept {
		return page_count_ * page_size_;
	}
	//! Largest block that can exist in the initial forest (upper bound on any single allocation).
	uint64_t getMaximumBlockSize() const noexcept {
		return max_block_size_;
	}

	//! Deallocate a pointer from this buffer.
	void deallocate(void *ptr) noexcept;

	//! Statistics snapshot.
	MemoryBufferStats getStats() const;

	// MemorySource interface
	std::pair<void *, uintptr_t> allocateFlexible(uintptr_t minSize, uintptr_t desiredSize,
	                                              AllocationFlags flags = DefaultAllocation) override;
	void deallocate(void *ptr, uintptr_t size) noexcept override;
	std::pair<void *, uintptr_t> allocatePageAligned(uintptr_t size,
	                                                 AllocationFlags flags = DefaultAllocation) override;
	void deallocatePageAligned(void *ptr, uintptr_t size) noexcept override;

private:
	//! Bit-set summary of non-empty free lists.
	struct FreeListSummary {
		static constexpr unsigned notFound = ~0u;

		uint64_t words[2] = {0, 0};

		void markEmpty(unsigned list) noexcept {
			unsigned slot = list / 64;
			unsigned bit = list % 64;
			words[slot] &= ~(1ull << bit);
		}
		void markNonEmpty(unsigned list) noexcept {
			unsigned slot = list / 64;
			unsigned bit = list % 64;
			words[slot] |= 1ull << bit;
		}
		unsigned findNextNonEmpty(unsigned min) const noexcept;
		unsigned findNonEmptyInRange(unsigned min, unsigned max) const noexcept;
	};

	//! Per-page-span block descriptor (stored only at block starts; zero-initialized elsewhere).
	struct Description {
		uint8_t sizeClass = 0;
		uint8_t depth = 0;
		uint8_t leftSizeClass = 0;
		uint8_t state = 0;

		bool isFree() const noexcept {
			return (state & 1) != 0;
		}
		bool isLeft() const noexcept {
			return (state & 2) != 0;
		}
		bool getParentBit() const noexcept {
			return (state & 4) != 0;
		}
		bool isEmpty() const noexcept {
			return sizeClass == 0 && depth == 0 && leftSizeClass == 0 && state == 0;
		}
		static constexpr uint8_t buildStateOccupied(bool left, bool parentBit) noexcept {
			return static_cast<uint8_t>(0u | (static_cast<unsigned>(left) << 1) |
			                            (static_cast<unsigned>(parentBit) << 2));
		}
		static constexpr uint8_t buildStateFree(bool left, bool parentBit) noexcept {
			return static_cast<uint8_t>(1u | (static_cast<unsigned>(left) << 1) |
			                            (static_cast<unsigned>(parentBit) << 2));
		}
	};

	//! Splay tree node stored inside free block memory.
	struct FreeTreeNode {
		uint64_t parent = 0;
		uint64_t left = 0;
		uint64_t right = 0;
	};

	//! Arena memory (mmap/VirtualAlloc; OS-page aligned).
	std::byte *memory_ = nullptr;
	//! Descriptor array, one per base page, zero-initialized.
	Description *descriptions_ = nullptr;
	//! Free tree roots per size class.
	std::array<uint64_t, sizeClassCount> free_lists_ {};
	//! Summary bits for free lists.
	FreeListSummary free_list_summary_ {};
	//! Number of base pages.
	uint64_t page_count_ = 0;
	//! Base page size in bytes.
	uint64_t page_size_ = defaultPageSize;
	//! Maximum initial root block size in bytes.
	uint64_t max_block_size_ = 0;
	//! Single lock protecting allocation state.
	mutable std::mutex mutex_;
	//! Whether hot-path statistics are enabled.
	bool track_stats_ = true;
	//! Counters protected by mutex_.
	MemoryBufferStats stats_ {};
	//! Contention counter updated before acquiring the lock.
	std::atomic<uint64_t> lock_contentions_ {0};

	//! Free tree manipulation.
	FreeTreeNode *accessFreeTreeNode(uint64_t id) noexcept;
	void rotateFreeTreeNode(uint64_t id) noexcept;
	void splayFreeTreeNode(uint64_t id) noexcept;
	void addToFreeList(unsigned sizeClass, Description *descriptor) noexcept;
	Description *pickFromFreeList(unsigned sizeClass) noexcept;
	void removeFromFreeList(unsigned sizeClass, Description *descriptor) noexcept;
	std::byte *getMemory(Description *descriptor) noexcept;

	//! Size-class helpers (use page_size_).
	unsigned getSizeClassForSizeRoundingUp(uintptr_t size) const noexcept;
	unsigned getSizeClassForSizeRoundingDown(uintptr_t size) const noexcept;
	//! Map a pointer inside the arena to its page index.
	uint64_t getPageIndex(const void *ptr) const noexcept;

	//! Shared non-throwing allocation entry point (tryAllocate / allocateFlexible).
	std::pair<void *, uintptr_t> tryAllocateImpl(uintptr_t minSize, uintptr_t desiredSize) noexcept;

	//! Single-threaded logic (called with mutex held).
	std::pair<void *, uintptr_t> allocateImpl(unsigned minClass, unsigned maxClass) noexcept;
	void deallocateImpl(void *ptr) noexcept;
};

} // namespace umbra_allocator
