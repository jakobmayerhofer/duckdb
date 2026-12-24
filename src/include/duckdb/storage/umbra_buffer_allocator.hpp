//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/storage/umbra_buffer_allocator.hpp
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/typedefs.hpp"
#include "duckdb/common/unique_ptr.hpp"

#include <cstdint>
#include <functional>

namespace umbra_allocator {
class MemorySource;
struct MemoryRegionStats;
}

namespace duckdb {

class Allocator;
class BufferAllocator;
class Context;
class StandardBufferManager;

//! Snapshot of the Umbra query memory state and counters.
struct UmbraBufferAllocatorStats {
	bool enabled = false;
	bool arena_initialized = false;
	idx_t configured_arena_memory = 0;
	idx_t page_size = 0;
	uint64_t arena_size = 0;
	uint64_t arena_used_bytes = 0;
	uint64_t arena_high_water_bytes = 0;
	uint64_t budget_charged_bytes = 0;
	uint64_t budget_failures = 0;
	uint64_t arena_requests = 0;
	uint64_t arena_requested_bytes = 0;
	uint64_t arena_failures = 0;
	uint64_t reallocations = 0;
	uint64_t reallocation_bytes_copied = 0;
	uint64_t query_regions_created = 0;
	uint64_t query_regions_retired = 0;
	uint64_t query_regions_deferred = 0;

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

	// Aggregated MemoryRegion statistics (summed when query regions are destroyed).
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
	uint64_t region_chunk_bytes_high_water = 0;
};

//! Process-wide benchmark override for the Umbra MemoryBuffer base page size (0 = default 64 KiB).
void SetUmbraBufferAllocatorPageSize(idx_t page_size);
idx_t GetUmbraBufferAllocatorPageSize();

//! Owns the single database-wide Umbra MemoryBuffer and its lazy page budget accounting.
class UmbraBufferAllocatorBacking {
public:
	using ReserveBudgetFunction = std::function<bool(idx_t)>;

	UmbraBufferAllocatorBacking(idx_t configured_arena_memory, ReserveBudgetFunction reserve_budget,
	                            bool track_stats = true, idx_t page_size = 0);
	~UmbraBufferAllocatorBacking();

	UmbraBufferAllocatorBacking(const UmbraBufferAllocatorBacking &) = delete;
	UmbraBufferAllocatorBacking &operator=(const UmbraBufferAllocatorBacking &) = delete;

	//! Lazily creates the MemoryBuffer and budgeted source. Returns false if initialization fails.
	bool EnsureInitialized() const;
	//! Returns the shared upstream source (nullptr if initialization failed).
	umbra_allocator::MemorySource *GetSource();
	//! Whether the pointer lies in the arena mapping.
	bool IsInArena(const void *ptr) const noexcept;
	//! Whether hot-path statistics recording is enabled.
	bool IsTrackingEnabled() const noexcept;

	void RecordRequest(idx_t size, bool success) noexcept;
	void RecordReallocation(idx_t copied_bytes) noexcept;
	void RecordRegionCreated() noexcept;
	void RecordRegionRetired(bool deferred) noexcept;
	void RecordRegionStats(const umbra_allocator::MemoryRegionStats &stats) noexcept;

	UmbraBufferAllocatorStats GetStats() const;

private:
	struct Impl;
	unique_ptr<Impl> impl_;
};

//! Connection-lifetime Umbra memory handle. Owns one MemoryRegion and the handle-bound allocator
//! views used by queries on the connection. Allocations are freed directly through this handle;
//! no ownership lookup is needed. The region stays warm across queries until the connection closes.
class UmbraQueryMemoryHandle {
public:
	UmbraQueryMemoryHandle(StandardBufferManager &manager, UmbraBufferAllocatorBacking &backing, Allocator &fallback);
	~UmbraQueryMemoryHandle();

	UmbraQueryMemoryHandle(const UmbraQueryMemoryHandle &) = delete;
	UmbraQueryMemoryHandle &operator=(const UmbraQueryMemoryHandle &) = delete;

	//! Allocate from this query's MemoryRegion; throws on exhaustion.
	void *Allocate(idx_t size);
	//! Free directly from this query's MemoryRegion.
	void Free(void *ptr, idx_t size) noexcept;
	//! Allocate-copy-free through this query's MemoryRegion.
	void *Reallocate(void *ptr, idx_t old_size, idx_t new_size);
	//! Fast check whether a pointer belongs to this handle's region or the database arena.
	bool Owns(const void *ptr) const noexcept;

	Allocator &GetAllocator();
	BufferAllocator &GetBufferAllocator();
	//! Flush accumulated MemoryRegion diagnostics into the database counters (tracking only).
	void FlushStats() noexcept;
	UmbraBufferAllocatorStats GetStats() const;

private:
	struct Impl;
	unique_ptr<Impl> impl_;
};

} // namespace duckdb
