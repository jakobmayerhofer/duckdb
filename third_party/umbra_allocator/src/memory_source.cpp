//===----------------------------------------------------------------------===//
//                         Minimal MemorySource interface (ported)
//
// Ported from umbra-students/infra/util/Memory.cpp for the Scope 1 MVP.
// Keep this library free of DuckDB dependencies.
//===----------------------------------------------------------------------===//

#include "umbra_allocator/memory_source.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace umbra_allocator {

MemorySource *MemorySource::getGlobalMemory() {
	return this;
}

void *MemorySource::allocate(uintptr_t size, AllocationFlags flags, uintptr_t *realSize) {
	auto result = allocateFlexible(size, size, flags | AllocationFlags::FixedSize);
	if (realSize) {
		*realSize = result.second;
	}
	return result.first;
}

uintptr_t MemorySource::getPhysicalPageSize() noexcept {
#if defined(_WIN32)
	SYSTEM_INFO info;
	GetSystemInfo(&info);
	return info.dwPageSize ? static_cast<uintptr_t>(info.dwPageSize) : uintptr_t {4096};
#elif defined(_SC_PAGESIZE) || defined(_SC_PAGE_SIZE)
#if defined(_SC_PAGESIZE)
	const long pageSize = sysconf(_SC_PAGESIZE);
#else
	const long pageSize = sysconf(_SC_PAGE_SIZE);
#endif
	if (pageSize > 0) {
		return static_cast<uintptr_t>(pageSize);
	}
	return uintptr_t {4096};
#else
	return uintptr_t {4096};
#endif
}

} // namespace umbra_allocator
