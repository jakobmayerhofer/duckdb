//===----------------------------------------------------------------------===//
//                         Umbra MemoryRegion (ported, MVP subset)
//===----------------------------------------------------------------------===//

#pragma once

#include "umbra_allocator/memory_source.hpp"
#include "umbra_allocator/stats.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

//! Compile-time threshold separating small region classes from upstream large allocations.
//! Defaults to 32 KiB as in Umbra. Override for experiments by defining this macro before
//! including the header (or via compiler flags).
#ifndef UMBRA_ALLOCATOR_LARGE_PAGE_LIMIT
#define UMBRA_ALLOCATOR_LARGE_PAGE_LIMIT (32u * 1024u)
#endif

namespace umbra_allocator {

//! Memory region for small allocations with linear size classes and thread-local caches.
//! Requests whose class size is below largePageLimit use the region's small path; larger
//! requests are delegated upstream to the MemorySource (MemoryBuffer). The class implements
//! the FixedSize contract for the MemorySource::allocate wrapper: callers may deallocate
//! with the original requested size.
class MemoryRegionBase : public MemorySource {
public:
	static constexpr uintptr_t smallAllocationSize = 8 * 2 * sizeof(void *);
	static constexpr uintptr_t smallAllocationSizeClass = 8;
	static constexpr uintptr_t smallAllocationClassSize = smallAllocationSize / smallAllocationSizeClass;
	static constexpr uintptr_t largePageLimit = UMBRA_ALLOCATOR_LARGE_PAGE_LIMIT;

	~MemoryRegionBase() override;

	MemoryRegionBase(const MemoryRegionBase &) = delete;
	MemoryRegionBase &operator=(const MemoryRegionBase &) = delete;

	std::pair<void *, uintptr_t> allocateFlexible(uintptr_t minSize, uintptr_t desiredSize,
	                                              AllocationFlags flags = DefaultAllocation) override;
	void deallocate(void *ptr, uintptr_t size) noexcept override;
	std::pair<void *, uintptr_t> allocatePageAligned(uintptr_t size,
	                                                 AllocationFlags flags = DefaultAllocation) override;
	void deallocatePageAligned(void *ptr, uintptr_t size) noexcept override;

	//! MemorySource whose chunks are requested from this region (the upstream source).
	MemorySource *getMemorySource() const;

	//! Statistics snapshot.
	MemoryRegionStats getStats() const;

protected:
	//! Construct a region with no embedded memory (MovableMemoryRegion).
	explicit MemoryRegionBase(MemorySource *memorySource, bool trackStats = true);
	//! Construct a region with an internal free range [internalBegin, internalEnd).
	MemoryRegionBase(std::byte *internalBegin, std::byte *internalEnd, MemorySource *memorySource,
	                 bool trackStats = true);
	//! Empty region used as the moved-from source of a move construction.
	MemoryRegionBase() noexcept;

	//! Release all chunks and reset regions. Must not run concurrently with other operations.
	void deallocateAll(std::byte *internalBegin, std::byte *internalEnd);
	//! Swap the internal state with another region.
	void swapBase(MemoryRegionBase &other) noexcept;

private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
};

//! A memory region with a small embedded buffer (32 KiB) served before asking the source.
class MemoryRegion : public MemoryRegionBase {
public:
	explicit MemoryRegion(MemorySource *memorySource, bool trackStats = true)
	    : MemoryRegionBase(embedded, embedded + sizeof(embedded), memorySource, trackStats) {
	}
	~MemoryRegion() override;
	MemoryRegion(const MemoryRegion &) = delete;
	MemoryRegion &operator=(const MemoryRegion &) = delete;
	//! Release all memory back to the memory source and reset the embedded buffer.
	void deallocateAll() {
		MemoryRegionBase::deallocateAll(embedded, embedded + sizeof(embedded));
	}
	//! The address range of the embedded buffer.
	std::pair<const std::byte *, uintptr_t> getEmbeddedRange() const noexcept {
		return {embedded, sizeof(embedded)};
	}

private:
	alignas(16) std::byte embedded[1 << 15];
};

//! A memory region that can be moved (no inline embedded buffer; all memory comes from source).
class MovableMemoryRegion final : public MemoryRegionBase {
public:
	explicit MovableMemoryRegion(MemorySource *memorySource, bool trackStats = true)
	    : MemoryRegionBase(memorySource, trackStats) {
	}
	MovableMemoryRegion(MovableMemoryRegion &&other) noexcept : MemoryRegionBase() {
		swapBase(other);
	}
	MovableMemoryRegion &operator=(MovableMemoryRegion &&other) noexcept {
		if (this != &other) {
			swapBase(other);
		}
		return *this;
	}
	void swap(MovableMemoryRegion &other) noexcept {
		swapBase(other);
	}
	//! Release all memory back to the memory source.
	void deallocateAll() {
		MemoryRegionBase::deallocateAll(nullptr, nullptr);
	}
};

} // namespace umbra_allocator
