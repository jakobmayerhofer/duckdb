#include "duckdb/storage/umbra_buffer_allocator.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/main/context.hpp"
#include "duckdb/storage/standard_buffer_manager.hpp"
#include "umbra_allocator/memory_buffer.hpp"
#include "umbra_allocator/memory_region.hpp"
#include "umbra_allocator/memory_source.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <utility>
#include <vector>

namespace duckdb {

namespace {

std::atomic<idx_t> g_umbra_buffer_allocator_page_size {0};

}

void SetUmbraBufferAllocatorPageSize(idx_t page_size) {
	g_umbra_buffer_allocator_page_size.store(page_size, std::memory_order_relaxed);
}

idx_t GetUmbraBufferAllocatorPageSize() {
	return g_umbra_buffer_allocator_page_size.load(std::memory_order_relaxed);
}

namespace {

//! Lazy page budget wrapper over the single database MemoryBuffer. Each base page is charged
//! against DuckDB's total budget the first time it is handed out and remains charged until the
//! arena is destroyed (MemoryBuffer never returns pages to the OS).
class BudgetedMemorySource final : public umbra_allocator::MemorySource {
public:
	using ReserveBudgetFunction = UmbraBufferAllocatorBacking::ReserveBudgetFunction;

	BudgetedMemorySource(umbra_allocator::MemoryBuffer &arena_p, ReserveBudgetFunction reserve_p,
	                     std::atomic<uint64_t> &failures_p, std::atomic<uint64_t> &charged_p)
	    : arena(arena_p), reserve(std::move(reserve_p)), failures(failures_p), charged(charged_p) {
		const auto range = arena.getMemoryRange();
		base = reinterpret_cast<uintptr_t>(range.first);
		page_size = arena.getPageSize();
		total_pages = arena.getPageCount();
		charged_bits.assign((total_pages + 63) / 64, 0);
	}

	std::pair<void *, uintptr_t> allocateFlexible(uintptr_t minSize, uintptr_t desiredSize,
	                                              AllocationFlags flags = DefaultAllocation) override {
		auto result = arena.allocateFlexible(minSize, desiredSize, flags);
		if (!result.first) {
			return result;
		}
		try {
			if (!Charge(result.first, result.second)) {
				arena.deallocate(result.first, result.second);
				return {nullptr, 0};
			}
		} catch (...) {
			arena.deallocate(result.first, result.second);
			throw;
		}
		return result;
	}

	void deallocate(void *ptr, uintptr_t size) noexcept override {
		arena.deallocate(ptr, size);
	}

	std::pair<void *, uintptr_t> allocatePageAligned(uintptr_t size,
	                                                 AllocationFlags flags = DefaultAllocation) override {
		auto result = arena.allocatePageAligned(size, flags);
		if (!result.first) {
			return result;
		}
		try {
			if (!Charge(result.first, result.second)) {
				arena.deallocatePageAligned(result.first, result.second);
				return {nullptr, 0};
			}
		} catch (...) {
			arena.deallocatePageAligned(result.first, result.second);
			throw;
		}
		return result;
	}

	void deallocatePageAligned(void *ptr, uintptr_t size) noexcept override {
		arena.deallocatePageAligned(ptr, size);
	}

private:
	bool Charge(void *ptr, uintptr_t size) {
		if (!ptr || !size || page_size == 0 || total_pages == 0) {
			return true;
		}
		const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
		if (address < base) {
			return true;
		}
		const uint64_t first_page = (address - base) / page_size;
		if (first_page >= total_pages) {
			return true;
		}
		uint64_t pages = (static_cast<uint64_t>(size) + page_size - 1) / page_size;
		if (pages > total_pages - first_page) {
			pages = total_pages - first_page;
		}
		uint64_t new_pages = 0;
		{
			std::lock_guard<std::mutex> lock(bits_mutex);
			for (uint64_t page = first_page; page < first_page + pages; page++) {
				if ((charged_bits[page >> 6] & (uint64_t {1} << (page & 63))) == 0) {
					new_pages++;
				}
			}
		}
		if (new_pages == 0) {
			return true;
		}
		const idx_t bytes = static_cast<idx_t>(new_pages * page_size);
		if (reserve && !reserve(bytes)) {
			failures.fetch_add(1, std::memory_order_relaxed);
			return false;
		}
		{
			std::lock_guard<std::mutex> lock(bits_mutex);
			for (uint64_t page = first_page; page < first_page + pages; page++) {
				charged_bits[page >> 6] |= uint64_t {1} << (page & 63);
			}
		}
		charged.fetch_add(static_cast<uint64_t>(bytes), std::memory_order_relaxed);
		return true;
	}

	umbra_allocator::MemoryBuffer &arena;
	ReserveBudgetFunction reserve;
	std::atomic<uint64_t> &failures;
	std::atomic<uint64_t> &charged;
	uintptr_t base = 0;
	uint64_t page_size = 0;
	uint64_t total_pages = 0;
	std::mutex bits_mutex;
	std::vector<uint64_t> charged_bits;
};

} // namespace

//===--------------------------------------------------------------------===//
// UmbraBufferAllocatorBacking
//===--------------------------------------------------------------------===//

struct UmbraBufferAllocatorBacking::Impl {
	mutable std::mutex init_mutex;
	//! 0 = uninitialized, 1 = ready, 2 = initialization failed
	mutable std::atomic<int> state {0};
	//! Declaration order matters: budget_source is destroyed before buffer.
	std::unique_ptr<umbra_allocator::MemoryBuffer> buffer;
	std::unique_ptr<BudgetedMemorySource> budget_source;
	idx_t configured_arena_memory = 0;
	idx_t configured_page_size = 0;
	ReserveBudgetFunction reserve_budget;
	bool track_stats = true;

	std::atomic<uint64_t> budget_charged_bytes {0};
	std::atomic<uint64_t> budget_failures {0};
	std::atomic<uint64_t> arena_requests {0};
	std::atomic<uint64_t> arena_requested_bytes {0};
	std::atomic<uint64_t> arena_failures {0};
	std::atomic<uint64_t> reallocations {0};
	std::atomic<uint64_t> reallocation_bytes_copied {0};
	std::atomic<uint64_t> query_regions_created {0};
	std::atomic<uint64_t> query_regions_retired {0};
	std::atomic<uint64_t> query_regions_deferred {0};

	std::atomic<uint64_t> region_allocation_requests {0};
	std::atomic<uint64_t> region_allocation_failures {0};
	std::atomic<uint64_t> region_requested_bytes {0};
	std::atomic<uint64_t> region_returned_bytes {0};
	std::atomic<uint64_t> region_deallocation_requests {0};
	std::atomic<uint64_t> region_deallocated_bytes {0};
	std::atomic<uint64_t> region_small_allocations {0};
	std::atomic<uint64_t> region_large_allocations {0};
	std::atomic<uint64_t> region_local_free_list_hits {0};
	std::atomic<uint64_t> region_local_range_cache_hits {0};
	std::atomic<uint64_t> region_slow_path_allocations {0};
	std::atomic<uint64_t> region_slow_path_deallocations {0};
	std::atomic<uint64_t> region_refills {0};
	std::atomic<uint64_t> region_refill_bytes {0};
	std::atomic<uint64_t> region_refill_failures {0};
	std::atomic<uint64_t> region_upstream_failures {0};
	std::atomic<uint64_t> region_chunk_bytes_high_water {0};

	explicit Impl(idx_t arena_memory_p, ReserveBudgetFunction reserve_p, bool track_stats_p, idx_t page_size_p)
	    : configured_arena_memory(arena_memory_p), configured_page_size(page_size_p),
	      reserve_budget(std::move(reserve_p)), track_stats(track_stats_p) {
	}

	bool EnsureInitialized() {
		int current = state.load(std::memory_order_acquire);
		if (current == 1) {
			return true;
		}
		if (current == 2) {
			return false;
		}
		std::lock_guard<std::mutex> guard(init_mutex);
		current = state.load(std::memory_order_relaxed);
		if (current == 1) {
			return true;
		}
		if (current == 2) {
			return false;
		}
		if (configured_arena_memory == 0 ||
		    configured_arena_memory > static_cast<idx_t>(std::numeric_limits<uint64_t>::max())) {
			state.store(2, std::memory_order_release);
			return false;
		}
		const uint64_t page_size =
		    configured_page_size ? static_cast<uint64_t>(configured_page_size)
		                         : umbra_allocator::MemoryBuffer::defaultPageSize;
		auto new_buffer = std::make_unique<umbra_allocator::MemoryBuffer>(
		    static_cast<uint64_t>(configured_arena_memory), page_size, track_stats);
		if (!new_buffer->isInitialized()) {
			state.store(2, std::memory_order_release);
			return false;
		}
		buffer = std::move(new_buffer);
		budget_source = std::make_unique<BudgetedMemorySource>(*buffer, reserve_budget, budget_failures,
		                                                       budget_charged_bytes);
		state.store(1, std::memory_order_release);
		return true;
	}
};

UmbraBufferAllocatorBacking::UmbraBufferAllocatorBacking(idx_t configured_arena_memory,
                                                         ReserveBudgetFunction reserve_budget,
                                                         bool track_stats, idx_t page_size)
    : impl_(new Impl(configured_arena_memory, std::move(reserve_budget), track_stats,
	                 page_size ? page_size : GetUmbraBufferAllocatorPageSize())) {
}

UmbraBufferAllocatorBacking::~UmbraBufferAllocatorBacking() = default;

bool UmbraBufferAllocatorBacking::EnsureInitialized() const {
	return impl_ && impl_->EnsureInitialized();
}

umbra_allocator::MemorySource *UmbraBufferAllocatorBacking::GetSource() {
	if (!impl_ || !impl_->EnsureInitialized()) {
		return nullptr;
	}
	return impl_->budget_source.get();
}

bool UmbraBufferAllocatorBacking::IsInArena(const void *ptr) const noexcept {
	if (!impl_ || !ptr) {
		return false;
	}
	return impl_->buffer && impl_->buffer->contains(ptr);
}

bool UmbraBufferAllocatorBacking::IsTrackingEnabled() const noexcept {
	return impl_ && impl_->track_stats;
}

void UmbraBufferAllocatorBacking::RecordRequest(idx_t size, bool success) noexcept {
	if (!impl_ || !impl_->track_stats) {
		return;
	}
	impl_->arena_requests.fetch_add(1, std::memory_order_relaxed);
	impl_->arena_requested_bytes.fetch_add(static_cast<uint64_t>(size), std::memory_order_relaxed);
	if (!success) {
		impl_->arena_failures.fetch_add(1, std::memory_order_relaxed);
	}
}

void UmbraBufferAllocatorBacking::RecordReallocation(idx_t copied_bytes) noexcept {
	if (!impl_ || !impl_->track_stats) {
		return;
	}
	impl_->reallocations.fetch_add(1, std::memory_order_relaxed);
	impl_->reallocation_bytes_copied.fetch_add(static_cast<uint64_t>(copied_bytes), std::memory_order_relaxed);
}

void UmbraBufferAllocatorBacking::RecordRegionCreated() noexcept {
	if (impl_ && impl_->track_stats) {
		impl_->query_regions_created.fetch_add(1, std::memory_order_relaxed);
	}
}

void UmbraBufferAllocatorBacking::RecordRegionRetired(bool deferred) noexcept {
	if (!impl_ || !impl_->track_stats) {
		return;
	}
	impl_->query_regions_retired.fetch_add(1, std::memory_order_relaxed);
	if (deferred) {
		impl_->query_regions_deferred.fetch_add(1, std::memory_order_relaxed);
	}
}

void UmbraBufferAllocatorBacking::RecordRegionStats(const umbra_allocator::MemoryRegionStats &s) noexcept {
	if (!impl_ || !impl_->track_stats) {
		return;
	}
	auto add = [&](std::atomic<uint64_t> &target, uint64_t value) {
		target.fetch_add(value, std::memory_order_relaxed);
	};
	add(impl_->region_allocation_requests, s.allocation_requests);
	add(impl_->region_allocation_failures, s.allocation_failures);
	add(impl_->region_requested_bytes, s.requested_bytes);
	add(impl_->region_returned_bytes, s.returned_bytes);
	add(impl_->region_deallocation_requests, s.deallocation_requests);
	add(impl_->region_deallocated_bytes, s.deallocated_bytes);
	add(impl_->region_small_allocations, s.small_allocations);
	add(impl_->region_large_allocations, s.large_allocations);
	add(impl_->region_local_free_list_hits, s.local_free_list_hits);
	add(impl_->region_local_range_cache_hits, s.local_range_cache_hits);
	add(impl_->region_slow_path_allocations, s.slow_path_allocations);
	add(impl_->region_slow_path_deallocations, s.slow_path_deallocations);
	add(impl_->region_refills, s.refills);
	add(impl_->region_refill_bytes, s.refill_bytes);
	add(impl_->region_refill_failures, s.refill_failures);
	add(impl_->region_upstream_failures, s.upstream_failures);
	auto &high_water = impl_->region_chunk_bytes_high_water;
	uint64_t current = high_water.load(std::memory_order_relaxed);
	while (current < s.chunk_bytes_high_water &&
	       !high_water.compare_exchange_weak(current, s.chunk_bytes_high_water, std::memory_order_relaxed)) {
	}
}

UmbraBufferAllocatorStats UmbraBufferAllocatorBacking::GetStats() const {
	UmbraBufferAllocatorStats stats;
	stats.enabled = true;
	if (!impl_) {
		return stats;
	}
	stats.configured_arena_memory = impl_->configured_arena_memory;
	stats.page_size = impl_->configured_page_size ? impl_->configured_page_size
	                                            : static_cast<idx_t>(umbra_allocator::MemoryBuffer::defaultPageSize);
	const int current_state = impl_->state.load(std::memory_order_acquire);
	stats.arena_initialized = current_state == 1;
	if (impl_->buffer) {
		const auto buffer_stats = impl_->buffer->getStats();
		stats.arena_size = impl_->buffer->getBufferSize();
		stats.arena_used_bytes = buffer_stats.current_allocated_bytes;
		stats.arena_high_water_bytes = buffer_stats.high_water_bytes;
		stats.buffer_allocation_requests = buffer_stats.allocation_requests;
		stats.buffer_allocation_failures = buffer_stats.allocation_failures;
		stats.buffer_requested_bytes = buffer_stats.requested_bytes;
		stats.buffer_returned_bytes = buffer_stats.returned_bytes;
		stats.buffer_deallocation_requests = buffer_stats.deallocation_requests;
		stats.buffer_deallocated_bytes = buffer_stats.deallocated_bytes;
		stats.buffer_current_allocated_bytes = buffer_stats.current_allocated_bytes;
		stats.buffer_high_water_bytes = buffer_stats.high_water_bytes;
		stats.buffer_splits = buffer_stats.splits;
		stats.buffer_merges = buffer_stats.merges;
		stats.buffer_lock_contentions = buffer_stats.lock_contentions;
		stats.page_size = static_cast<idx_t>(impl_->buffer->getPageSize());
	}
	stats.budget_charged_bytes = impl_->budget_charged_bytes.load(std::memory_order_relaxed);
	stats.budget_failures = impl_->budget_failures.load(std::memory_order_relaxed);
	stats.arena_requests = impl_->arena_requests.load(std::memory_order_relaxed);
	stats.arena_requested_bytes = impl_->arena_requested_bytes.load(std::memory_order_relaxed);
	stats.arena_failures = impl_->arena_failures.load(std::memory_order_relaxed);
	stats.reallocations = impl_->reallocations.load(std::memory_order_relaxed);
	stats.reallocation_bytes_copied = impl_->reallocation_bytes_copied.load(std::memory_order_relaxed);
	stats.query_regions_created = impl_->query_regions_created.load(std::memory_order_relaxed);
	stats.query_regions_retired = impl_->query_regions_retired.load(std::memory_order_relaxed);
	stats.query_regions_deferred = impl_->query_regions_deferred.load(std::memory_order_relaxed);
	stats.region_allocation_requests = impl_->region_allocation_requests.load(std::memory_order_relaxed);
	stats.region_allocation_failures = impl_->region_allocation_failures.load(std::memory_order_relaxed);
	stats.region_requested_bytes = impl_->region_requested_bytes.load(std::memory_order_relaxed);
	stats.region_returned_bytes = impl_->region_returned_bytes.load(std::memory_order_relaxed);
	stats.region_deallocation_requests = impl_->region_deallocation_requests.load(std::memory_order_relaxed);
	stats.region_deallocated_bytes = impl_->region_deallocated_bytes.load(std::memory_order_relaxed);
	stats.region_small_allocations = impl_->region_small_allocations.load(std::memory_order_relaxed);
	stats.region_large_allocations = impl_->region_large_allocations.load(std::memory_order_relaxed);
	stats.region_local_free_list_hits = impl_->region_local_free_list_hits.load(std::memory_order_relaxed);
	stats.region_local_range_cache_hits = impl_->region_local_range_cache_hits.load(std::memory_order_relaxed);
	stats.region_slow_path_allocations = impl_->region_slow_path_allocations.load(std::memory_order_relaxed);
	stats.region_slow_path_deallocations = impl_->region_slow_path_deallocations.load(std::memory_order_relaxed);
	stats.region_refills = impl_->region_refills.load(std::memory_order_relaxed);
	stats.region_refill_bytes = impl_->region_refill_bytes.load(std::memory_order_relaxed);
	stats.region_refill_failures = impl_->region_refill_failures.load(std::memory_order_relaxed);
	stats.region_upstream_failures = impl_->region_upstream_failures.load(std::memory_order_relaxed);
	stats.region_chunk_bytes_high_water = impl_->region_chunk_bytes_high_water.load(std::memory_order_relaxed);
	return stats;
}


//===--------------------------------------------------------------------===//
// UmbraQueryMemoryHandle
//===--------------------------------------------------------------------===//

namespace {

struct QueryAllocatorData final : PrivateAllocatorData {
	QueryAllocatorData(UmbraQueryMemoryHandle &memory_p, Allocator &fallback_p)
	    : memory(memory_p), fallback(fallback_p) {
	}
	UmbraQueryMemoryHandle &memory;
	Allocator &fallback;
};

data_ptr_t QueryAllocate(PrivateAllocatorData *private_data, idx_t size) {
	auto &data = private_data->Cast<QueryAllocatorData>();
	return static_cast<data_ptr_t>(data.memory.Allocate(size));
}

void QueryFree(PrivateAllocatorData *private_data, data_ptr_t pointer, idx_t size) {
	auto &data = private_data->Cast<QueryAllocatorData>();
	if (data.memory.Owns(pointer)) {
		data.memory.Free(pointer, size);
		return;
	}
	data.fallback.FreeData(pointer, size);
}

data_ptr_t QueryReallocate(PrivateAllocatorData *private_data, data_ptr_t pointer, idx_t old_size, idx_t new_size) {
	auto &data = private_data->Cast<QueryAllocatorData>();
	if (data.memory.Owns(pointer)) {
		return static_cast<data_ptr_t>(data.memory.Reallocate(pointer, old_size, new_size));
	}
	return data.fallback.ReallocateData(pointer, old_size, new_size);
}

} // namespace

struct UmbraQueryMemoryHandle::Impl {
	StandardBufferManager &manager;
	UmbraBufferAllocatorBacking *backing;
	Allocator &fallback;
	//! Query region backed directly by the database MemoryBuffer source.
	unique_ptr<umbra_allocator::MemoryRegion> region;
	uintptr_t embedded_begin = 0;
	uintptr_t embedded_end = 0;
	//! Handle-bound allocator views threaded through query execution.
	unique_ptr<Allocator> query_allocator;
	unique_ptr<BufferAllocator> query_buffer_allocator;
	//! Last region diagnostics flushed to the backing (tracking mode only).
	umbra_allocator::MemoryRegionStats recorded_region_stats {};

	Impl(StandardBufferManager &manager_p, UmbraBufferAllocatorBacking &backing_p, Allocator &fallback_p,
	     UmbraQueryMemoryHandle &owner)
	    : manager(manager_p), backing(&backing_p), fallback(fallback_p) {
		auto *source = backing->GetSource();
		if (!source) {
			throw OutOfMemoryException("Failed to initialize Umbra query memory arena");
		}
		region = make_uniq<umbra_allocator::MemoryRegion>(source, backing->IsTrackingEnabled());
		const auto range = region->getEmbeddedRange();
		embedded_begin = reinterpret_cast<uintptr_t>(range.first);
		embedded_end = embedded_begin + range.second;
		auto data = make_uniq<QueryAllocatorData>(owner, fallback);
		query_allocator = make_uniq<Allocator>(QueryAllocate, QueryFree, QueryReallocate, std::move(data));
		query_allocator->SetUmbraQueryAllocator(true);
		query_buffer_allocator = make_uniq<BufferAllocator>(manager, owner);
		backing->RecordRegionCreated();
	}

	void FlushRegionStats() noexcept {
		if (!region || !backing || !backing->IsTrackingEnabled()) {
			return;
		}
		const auto current = region->getStats();
		auto delta = current;
		delta.allocation_requests -= recorded_region_stats.allocation_requests;
		delta.allocation_failures -= recorded_region_stats.allocation_failures;
		delta.requested_bytes -= recorded_region_stats.requested_bytes;
		delta.returned_bytes -= recorded_region_stats.returned_bytes;
		delta.deallocation_requests -= recorded_region_stats.deallocation_requests;
		delta.deallocated_bytes -= recorded_region_stats.deallocated_bytes;
		delta.small_allocations -= recorded_region_stats.small_allocations;
		delta.large_allocations -= recorded_region_stats.large_allocations;
		delta.local_free_list_hits -= recorded_region_stats.local_free_list_hits;
		delta.local_range_cache_hits -= recorded_region_stats.local_range_cache_hits;
		delta.slow_path_allocations -= recorded_region_stats.slow_path_allocations;
		delta.slow_path_deallocations -= recorded_region_stats.slow_path_deallocations;
		delta.refills -= recorded_region_stats.refills;
		delta.refill_bytes -= recorded_region_stats.refill_bytes;
		delta.refill_failures -= recorded_region_stats.refill_failures;
		delta.upstream_failures -= recorded_region_stats.upstream_failures;
		delta.chunk_bytes_high_water = current.chunk_bytes_high_water;
		backing->RecordRegionStats(delta);
		recorded_region_stats = current;
	}

	~Impl() {
		if (backing) {
			FlushRegionStats();
			backing->RecordRegionRetired(false);
		}
	}
};

UmbraQueryMemoryHandle::UmbraQueryMemoryHandle(StandardBufferManager &manager,
                                               UmbraBufferAllocatorBacking &backing, Allocator &fallback)
    : impl_(new Impl(manager, backing, fallback, *this)) {
}

UmbraQueryMemoryHandle::~UmbraQueryMemoryHandle() = default;

void *UmbraQueryMemoryHandle::Allocate(idx_t size) {
	if (!impl_ || !impl_->region) {
		throw OutOfMemoryException("Failed to allocate %llu bytes in Umbra query memory",
		                           static_cast<unsigned long long>(size));
	}
	void *pointer = impl_->region->allocate(static_cast<uintptr_t>(size));
	if (!pointer) {
		if (impl_->backing) {
			impl_->backing->RecordRequest(size, false);
		}
		throw OutOfMemoryException("Failed to allocate %llu bytes in Umbra query memory",
		                           static_cast<unsigned long long>(size));
	}
	if (impl_->backing) {
		impl_->backing->RecordRequest(size, true);
	}
	return pointer;
}

void UmbraQueryMemoryHandle::Free(void *ptr, idx_t size) noexcept {
	if (!impl_ || !impl_->region || !ptr) {
		return;
	}
	impl_->region->deallocate(ptr, static_cast<uintptr_t>(size));
}

void *UmbraQueryMemoryHandle::Reallocate(void *ptr, idx_t old_size, idx_t new_size) {
	if (old_size == new_size) {
		return ptr;
	}
	void *result = Allocate(new_size);
	const idx_t copied = MinValue(old_size, new_size);
	memcpy(result, ptr, copied);
	Free(ptr, old_size);
	if (impl_ && impl_->backing) {
		impl_->backing->RecordReallocation(copied);
	}
	return result;
}

bool UmbraQueryMemoryHandle::Owns(const void *ptr) const noexcept {
	if (!impl_ || !ptr) {
		return false;
	}
	const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
	if (address >= impl_->embedded_begin && address < impl_->embedded_end) {
		return true;
	}
	return impl_->backing && impl_->backing->IsInArena(ptr);
}

Allocator &UmbraQueryMemoryHandle::GetAllocator() {
	return *impl_->query_allocator;
}

BufferAllocator &UmbraQueryMemoryHandle::GetBufferAllocator() {
	return *impl_->query_buffer_allocator;
}

void UmbraQueryMemoryHandle::FlushStats() noexcept {
	if (impl_) {
		impl_->FlushRegionStats();
	}
}

UmbraBufferAllocatorStats UmbraQueryMemoryHandle::GetStats() const {
	if (!impl_ || !impl_->backing) {
		return UmbraBufferAllocatorStats {};
	}
	return impl_->backing->GetStats();
}

} // namespace duckdb
