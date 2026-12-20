//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/storage/umbra_buffer_allocator.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/typedefs.hpp"
#include "duckdb/common/unique_ptr.hpp"

#include <cstdint>

namespace duckdb {

//! Why an allocation could not be served by the Umbra arena and required fallback.
enum class UmbraFallbackReason : uint8_t {
	NONE = 0,
	//! The request is larger than any block the arena can ever provide
	REQUEST_TOO_LARGE = 1,
	//! The arena has no suitably sized free block
	ARENA_EXHAUSTED = 2,
	//! The arena could not be initialized
	ARENA_UNAVAILABLE = 3
};

//! Snapshot of the Umbra buffer allocator state and counters.
//! request_histogram is indexed by bit width (1..64), so bucket b counts requests in
//! [2^(b-1), 2^b - 1].
struct UmbraBufferAllocatorStats {
	bool enabled = false;
	bool fallback_enabled = false;
	bool arena_initialized = false;
	idx_t configured_arena_memory = 0;
	idx_t page_size = 0;
	uint64_t arena_size = 0;
	uint64_t arena_used_bytes = 0;
	uint64_t arena_high_water_bytes = 0;
	uint64_t arena_requests = 0;
	uint64_t arena_requested_bytes = 0;
	uint64_t arena_allocated_bytes = 0;
	uint64_t arena_failures = 0;
	uint64_t fallback_requests = 0;
	uint64_t fallback_bytes = 0;
	uint64_t fallback_disabled_failures = 0;
	uint64_t fallback_reason_too_large = 0;
	uint64_t fallback_reason_exhausted = 0;
	uint64_t fallback_reason_unavailable = 0;
	uint64_t reallocations = 0;
	uint64_t reallocation_bytes_copied = 0;
	uint64_t fallback_reallocations = 0;
	uint64_t request_histogram[65] = {};

	// Flattened MemoryBuffer statistics.
	uint64_t buffer_allocation_requests = 0;
	uint64_t buffer_allocation_failures = 0;
	uint64_t buffer_requested_bytes = 0;
	uint64_t buffer_returned_bytes = 0;
	uint64_t buffer_deallocation_requests = 0;
	uint64_t buffer_deallocated_bytes = 0;
	uint64_t buffer_current_allocated_bytes = 0;
	uint64_t buffer_high_water_bytes = 0;
	uint64_t buffer_splits = 0;
	uint64_t buffer_merges = 0;
	uint64_t buffer_lock_contentions = 0;

	// Flattened MemoryRegion statistics.
	uint64_t region_allocation_requests = 0;
	uint64_t region_allocation_failures = 0;
	uint64_t region_requested_bytes = 0;
	uint64_t region_returned_bytes = 0;
	uint64_t region_deallocation_requests = 0;
	uint64_t region_deallocated_bytes = 0;
	uint64_t region_small_allocations = 0;
	uint64_t region_large_allocations = 0;
	uint64_t region_local_free_list_hits = 0;
	uint64_t region_local_range_cache_hits = 0;
	uint64_t region_slow_path_allocations = 0;
	uint64_t region_slow_path_deallocations = 0;
	uint64_t region_refills = 0;
	uint64_t region_refill_bytes = 0;
	uint64_t region_refill_failures = 0;
	uint64_t region_upstream_failures = 0;
	uint64_t region_chunk_bytes_current = 0;
	uint64_t region_chunk_bytes_high_water = 0;
};

//! Owns the lazily initialized MemoryBuffer (Fibonacci allocator) + MemoryRegion backing of a
//! BufferAllocator and all integration counters. One instance per BufferAllocatorData.
class UmbraBufferAllocatorBacking {
public:
	UmbraBufferAllocatorBacking(idx_t configured_arena_memory, bool fallback_enabled, idx_t page_size);
	~UmbraBufferAllocatorBacking();

	UmbraBufferAllocatorBacking(const UmbraBufferAllocatorBacking &) = delete;
	UmbraBufferAllocatorBacking &operator=(const UmbraBufferAllocatorBacking &) = delete;

	bool IsFallbackEnabled() const noexcept {
		return fallback_enabled;
	}

	//! Tries to serve a request from the arena, lazily initializing it. Returns nullptr on failure
	//! and sets reason to indicate why fallback (or failure) is needed.
	void *TryAllocateArena(idx_t size, UmbraFallbackReason &reason);
	//! Frees an allocation that lies inside the arena.
	void FreeArena(void *pointer, idx_t size) noexcept;
	//! Whether pointer lies inside the arena address range.
	bool IsInArena(const void *pointer) const noexcept;

	//! Records a successful fallback allocation to BlockAllocator.
	void RecordFallback(idx_t size, UmbraFallbackReason reason) noexcept;
	//! Records a failed request because fallback is disabled.
	void RecordFallbackDisabledFailure() noexcept;
	//! Records a reallocation of an arena pointer (alloc-copy-free).
	void RecordReallocation(idx_t copied_bytes) noexcept;
	//! Records a reallocation delegated to BlockAllocator::ReallocateData.
	void RecordFallbackReallocation() noexcept;

	//! Snapshot of all statistics.
	UmbraBufferAllocatorStats GetStats() const;

private:
	struct Impl;
	unique_ptr<Impl> impl_;

	idx_t configured_arena_memory;
	bool fallback_enabled;
	idx_t configured_page_size;
};

} // namespace duckdb
