#include "duckdb/storage/umbra_buffer_allocator.hpp"

#include "umbra_allocator/memory_region.hpp"
#include "umbra_allocator/sharded_memory_buffer.hpp"

#include <array>
#include <cstddef>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>

namespace duckdb {

namespace {

constexpr std::size_t backingStatShardCount = 64;
std::atomic<uint32_t> nextBackingStatShard {0};

inline uint32_t GetBackingStatShard() noexcept {
	static thread_local uint32_t shard =
	    nextBackingStatShard.fetch_add(1, std::memory_order_relaxed) % backingStatShardCount;
	return shard;
}

unsigned BitWidth(uint64_t value) {
	unsigned width = 0;
	while (value) {
		++width;
		value >>= 1;
	}
	return width;
}

} // namespace

struct UmbraBufferAllocatorBacking::Impl {
	std::mutex init_mutex;
	//! 0 = uninitialized, 1 = ready, 2 = initialization failed
	std::atomic<int> state {0};
	//! Declaration order matters: region is destroyed before buffer.
	std::unique_ptr<umbra_allocator::ShardedMemoryBuffer> buffer;
	std::unique_ptr<umbra_allocator::MovableMemoryRegion> region;
	uint64_t arena_size = 0;

	struct StatShard {
		alignas(64) std::atomic<uint64_t> arena_requests {0};
		std::atomic<uint64_t> arena_requested_bytes {0};
		std::atomic<uint64_t> arena_allocated_bytes {0};
		std::atomic<uint64_t> arena_failures {0};
		std::atomic<uint64_t> fallback_requests {0};
		std::atomic<uint64_t> fallback_bytes {0};
		std::atomic<uint64_t> fallback_disabled_failures {0};
		std::atomic<uint64_t> fallback_reason_too_large {0};
		std::atomic<uint64_t> fallback_reason_exhausted {0};
		std::atomic<uint64_t> fallback_reason_unavailable {0};
		std::atomic<uint64_t> reallocations {0};
		std::atomic<uint64_t> reallocation_bytes_copied {0};
		std::atomic<uint64_t> fallback_reallocations {0};
		std::array<std::atomic<uint64_t>, 65> request_histogram {};

		StatShard() {
			for (auto &bucket : request_histogram) {
				bucket.store(0, std::memory_order_relaxed);
			}
		}
	};
	std::array<StatShard, backingStatShardCount> stat_shards {};

	StatShard &Stats() noexcept {
		return stat_shards[GetBackingStatShard()];
	}

	bool EnsureInitialized(idx_t arena_memory, idx_t page_size) {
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
		auto new_buffer = std::make_unique<umbra_allocator::ShardedMemoryBuffer>(static_cast<uint64_t>(arena_memory),
		                                                                         static_cast<uint64_t>(page_size));
		if (!new_buffer->isInitialized()) {
			state.store(2, std::memory_order_release);
			return false;
		}
		auto new_region = std::make_unique<umbra_allocator::MovableMemoryRegion>(new_buffer.get());
		arena_size = new_buffer->getBufferSize();
		region = std::move(new_region);
		buffer = std::move(new_buffer);
		state.store(1, std::memory_order_release);
		return true;
	}
};

UmbraBufferAllocatorBacking::UmbraBufferAllocatorBacking(idx_t configured_arena_memory_p, bool fallback_enabled_p,
                                                         idx_t page_size_p)
    : impl_(new Impl()), configured_arena_memory(configured_arena_memory_p), fallback_enabled(fallback_enabled_p),
      configured_page_size(page_size_p) {
}

UmbraBufferAllocatorBacking::~UmbraBufferAllocatorBacking() = default;

void *UmbraBufferAllocatorBacking::TryAllocateArena(idx_t size, UmbraFallbackReason &reason) {
	reason = UmbraFallbackReason::NONE;
	if (!impl_) {
		reason = UmbraFallbackReason::ARENA_UNAVAILABLE;
		return nullptr;
	}
	auto &stats = impl_->Stats();
	const unsigned bucket = BitWidth(static_cast<uint64_t>(size));
	if (bucket < stats.request_histogram.size()) {
		stats.request_histogram[bucket].fetch_add(1, std::memory_order_relaxed);
	}
	stats.arena_requests.fetch_add(1, std::memory_order_relaxed);
	stats.arena_requested_bytes.fetch_add(static_cast<uint64_t>(size), std::memory_order_relaxed);

	if (size == 0 || !impl_->EnsureInitialized(configured_arena_memory, configured_page_size)) {
		stats.arena_failures.fetch_add(1, std::memory_order_relaxed);
		reason = UmbraFallbackReason::ARENA_UNAVAILABLE;
		return nullptr;
	}

	void *pointer = impl_->region->allocate(static_cast<uintptr_t>(size));
	if (pointer) {
		stats.arena_allocated_bytes.fetch_add(static_cast<uint64_t>(size), std::memory_order_relaxed);
		return pointer;
	}

	stats.arena_failures.fetch_add(1, std::memory_order_relaxed);
	if (static_cast<uint64_t>(size) > impl_->buffer->getMaximumBlockSize()) {
		reason = UmbraFallbackReason::REQUEST_TOO_LARGE;
	} else {
		reason = UmbraFallbackReason::ARENA_EXHAUSTED;
	}
	return nullptr;
}

void UmbraBufferAllocatorBacking::FreeArena(void *pointer, idx_t size) noexcept {
	if (!impl_ || !pointer || !impl_->region) {
		return;
	}
	impl_->region->deallocate(pointer, static_cast<uintptr_t>(size));
}

bool UmbraBufferAllocatorBacking::IsInArena(const void *pointer) const noexcept {
	if (!impl_ || !pointer) {
		return false;
	}
	if (impl_->state.load(std::memory_order_acquire) != 1) {
		return false;
	}
	return impl_->buffer && impl_->buffer->contains(pointer);
}

void UmbraBufferAllocatorBacking::RecordFallback(idx_t size, UmbraFallbackReason reason) noexcept {
	if (!impl_) {
		return;
	}
	auto &stats = impl_->Stats();
	stats.fallback_requests.fetch_add(1, std::memory_order_relaxed);
	stats.fallback_bytes.fetch_add(static_cast<uint64_t>(size), std::memory_order_relaxed);
	switch (reason) {
	case UmbraFallbackReason::REQUEST_TOO_LARGE:
		stats.fallback_reason_too_large.fetch_add(1, std::memory_order_relaxed);
		break;
	case UmbraFallbackReason::ARENA_EXHAUSTED:
		stats.fallback_reason_exhausted.fetch_add(1, std::memory_order_relaxed);
		break;
	case UmbraFallbackReason::ARENA_UNAVAILABLE:
		stats.fallback_reason_unavailable.fetch_add(1, std::memory_order_relaxed);
		break;
	default:
		break;
	}
}

void UmbraBufferAllocatorBacking::RecordFallbackDisabledFailure() noexcept {
	if (!impl_) {
		return;
	}
	impl_->Stats().fallback_disabled_failures.fetch_add(1, std::memory_order_relaxed);
}

void UmbraBufferAllocatorBacking::RecordReallocation(idx_t copied_bytes) noexcept {
	if (!impl_) {
		return;
	}
	auto &stats = impl_->Stats();
	stats.reallocations.fetch_add(1, std::memory_order_relaxed);
	stats.reallocation_bytes_copied.fetch_add(static_cast<uint64_t>(copied_bytes), std::memory_order_relaxed);
}

void UmbraBufferAllocatorBacking::RecordFallbackReallocation() noexcept {
	if (!impl_) {
		return;
	}
	impl_->Stats().fallback_reallocations.fetch_add(1, std::memory_order_relaxed);
}

UmbraBufferAllocatorStats UmbraBufferAllocatorBacking::GetStats() const {
	UmbraBufferAllocatorStats stats;
	stats.enabled = true;
	stats.fallback_enabled = fallback_enabled;
	stats.configured_arena_memory = configured_arena_memory;
	stats.page_size = configured_page_size;
	if (!impl_) {
		return stats;
	}
	for (const auto &shard : impl_->stat_shards) {
		stats.arena_requests += shard.arena_requests.load(std::memory_order_relaxed);
		stats.arena_requested_bytes += shard.arena_requested_bytes.load(std::memory_order_relaxed);
		stats.arena_allocated_bytes += shard.arena_allocated_bytes.load(std::memory_order_relaxed);
		stats.arena_failures += shard.arena_failures.load(std::memory_order_relaxed);
		stats.fallback_requests += shard.fallback_requests.load(std::memory_order_relaxed);
		stats.fallback_bytes += shard.fallback_bytes.load(std::memory_order_relaxed);
		stats.fallback_disabled_failures += shard.fallback_disabled_failures.load(std::memory_order_relaxed);
		stats.fallback_reason_too_large += shard.fallback_reason_too_large.load(std::memory_order_relaxed);
		stats.fallback_reason_exhausted += shard.fallback_reason_exhausted.load(std::memory_order_relaxed);
		stats.fallback_reason_unavailable += shard.fallback_reason_unavailable.load(std::memory_order_relaxed);
		stats.reallocations += shard.reallocations.load(std::memory_order_relaxed);
		stats.reallocation_bytes_copied += shard.reallocation_bytes_copied.load(std::memory_order_relaxed);
		stats.fallback_reallocations += shard.fallback_reallocations.load(std::memory_order_relaxed);
		for (size_t i = 0; i < shard.request_histogram.size(); i++) {
			stats.request_histogram[i] += shard.request_histogram[i].load(std::memory_order_relaxed);
		}
	}

	const int state = impl_->state.load(std::memory_order_acquire);
	stats.arena_initialized = state == 1;
	if (state == 1 && impl_->buffer && impl_->region) {
		stats.page_size = static_cast<idx_t>(impl_->buffer->getPageSize());
		stats.arena_size = impl_->arena_size;
		const auto buffer_stats = impl_->buffer->getStats();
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
		stats.arena_used_bytes = buffer_stats.current_allocated_bytes;
		stats.arena_high_water_bytes = buffer_stats.high_water_bytes;

		const auto region_stats = impl_->region->getStats();
		stats.region_allocation_requests = region_stats.allocation_requests;
		stats.region_allocation_failures = region_stats.allocation_failures;
		stats.region_requested_bytes = region_stats.requested_bytes;
		stats.region_returned_bytes = region_stats.returned_bytes;
		stats.region_deallocation_requests = region_stats.deallocation_requests;
		stats.region_deallocated_bytes = region_stats.deallocated_bytes;
		stats.region_small_allocations = region_stats.small_allocations;
		stats.region_large_allocations = region_stats.large_allocations;
		stats.region_local_free_list_hits = region_stats.local_free_list_hits;
		stats.region_local_range_cache_hits = region_stats.local_range_cache_hits;
		stats.region_slow_path_allocations = region_stats.slow_path_allocations;
		stats.region_slow_path_deallocations = region_stats.slow_path_deallocations;
		stats.region_refills = region_stats.refills;
		stats.region_refill_bytes = region_stats.refill_bytes;
		stats.region_refill_failures = region_stats.refill_failures;
		stats.region_upstream_failures = region_stats.upstream_failures;
		stats.region_chunk_bytes_current = region_stats.chunk_bytes_current;
		stats.region_chunk_bytes_high_water = region_stats.chunk_bytes_high_water;
	}
	return stats;
}

} // namespace duckdb
