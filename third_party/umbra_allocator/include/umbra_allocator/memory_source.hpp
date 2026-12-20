//===----------------------------------------------------------------------===//
//                         Minimal MemorySource interface (ported)
//===----------------------------------------------------------------------===//

#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

namespace umbra_allocator {

//! Abstract memory source.
//! allocateFlexible returns [ptr, size] with size >= minSize; it tries to return desiredSize
//! but may return more or less due to implementation details (never less than minSize).
//! Returns {nullptr, 0} when it cannot satisfy the request. deallocate must be called with
//! the returned size for flexible allocations; FixedSize allocations may be deallocated with
//! the original requested size.
class MemorySource {
public:
	enum AllocationFlags : unsigned {
		DefaultAllocation = 0,
		//! Zero the allocated memory
		InitZero = 1,
		//! Suggest huge pages
		HugePages = 2,
		//! Huge pages + zero
		HugePagesZero = 3,
		//! Pre-populate memory
		Populate = 4,
		//! Disable flexible allocations: safe to deallocate with the original requested size
		FixedSize = 8
	};

	MemorySource() = default;
	virtual ~MemorySource() = default;

	//! Flexible allocation; returns {nullptr, 0} on failure.
	virtual std::pair<void *, uintptr_t> allocateFlexible(uintptr_t minSize, uintptr_t desiredSize,
	                                                      AllocationFlags flags = DefaultAllocation) = 0;
	//! Convenience wrapper around allocateFlexible(size, size, flags | FixedSize).
	//! Returns nullptr on failure, and reports the returned size when realSize != nullptr.
	void *allocate(uintptr_t size, AllocationFlags flags = DefaultAllocation, uintptr_t *realSize = nullptr);

	virtual void deallocate(void *ptr, uintptr_t size) noexcept = 0;

	//! Physical page aligned allocation; returns {nullptr, 0} on failure.
	virtual std::pair<void *, uintptr_t> allocatePageAligned(uintptr_t size,
	                                                         AllocationFlags flags = DefaultAllocation) = 0;
	virtual void deallocatePageAligned(void *ptr, uintptr_t size) noexcept = 0;

	//! Global source: for hierarchical sources this bypasses intermediate layers. Default is this.
	virtual MemorySource *getGlobalMemory();

	//! System physical page size in bytes.
	static uintptr_t getPhysicalPageSize() noexcept;
};

inline MemorySource::AllocationFlags operator|(MemorySource::AllocationFlags a, MemorySource::AllocationFlags b) {
	return static_cast<MemorySource::AllocationFlags>(static_cast<unsigned>(a) | static_cast<unsigned>(b));
}

} // namespace umbra_allocator
