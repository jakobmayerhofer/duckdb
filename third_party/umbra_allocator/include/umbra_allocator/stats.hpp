//===----------------------------------------------------------------------===//
//                         Umbra allocator statistics (Scope 1 MVP)
//===----------------------------------------------------------------------===//

#pragma once

#include <cstdint>

namespace umbra_allocator {

//! Snapshot of MemoryBuffer counters.
//! Requests count every tryAllocate/allocateFlexible call with a non-zero requested size.
//! requested_bytes / returned_bytes count successful allocations: requested_bytes is the
//! caller's minSize and returned_bytes is the actual block size returned.
struct MemoryBufferStats {
	uint64_t allocation_requests = 0;
	uint64_t allocation_failures = 0;
	uint64_t requested_bytes = 0;
	uint64_t returned_bytes = 0;
	uint64_t deallocation_requests = 0;
	uint64_t deallocated_bytes = 0;
	uint64_t current_allocated_bytes = 0;
	uint64_t high_water_bytes = 0;
	uint64_t splits = 0;
	uint64_t merges = 0;
	uint64_t lock_contentions = 0;
};

//! Snapshot of MemoryRegion counters.
//! Requests count every non-zero allocateFlexible call; requested_bytes/returned_bytes sum
//! successful allocations (minSize and returned size respectively). Small allocations are
//! served by the region's classes, large ones are delegated upstream to the MemorySource.
struct MemoryRegionStats {
	uint64_t allocation_requests = 0;
	uint64_t allocation_failures = 0;
	uint64_t requested_bytes = 0;
	uint64_t returned_bytes = 0;
	uint64_t deallocation_requests = 0;
	uint64_t deallocated_bytes = 0;
	uint64_t small_allocations = 0;
	uint64_t large_allocations = 0;
	uint64_t local_free_list_hits = 0;
	uint64_t local_range_cache_hits = 0;
	uint64_t slow_path_allocations = 0;
	uint64_t slow_path_deallocations = 0;
	uint64_t refills = 0;
	uint64_t refill_bytes = 0;
	uint64_t refill_failures = 0;
	uint64_t upstream_failures = 0;
	uint64_t chunk_bytes_current = 0;
	uint64_t chunk_bytes_high_water = 0;
};

} // namespace umbra_allocator
