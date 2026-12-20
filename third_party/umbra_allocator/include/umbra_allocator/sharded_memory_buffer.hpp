//===----------------------------------------------------------------------===//
//                         Umbra Sharded MemoryBuffer
//===----------------------------------------------------------------------===//

#pragma once

#include "umbra_allocator/memory_buffer.hpp"
#include "umbra_allocator/memory_source.hpp"
#include "umbra_allocator/stats.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace umbra_allocator {

//! A MemorySource that spreads requests over several independent MemoryBuffer arenas,
//! each with its own Fibonacci forest and mutex, to reduce lock contention on
//! multi-threaded workloads. Allocations prefer the calling thread's shard and try the
//! other shards before failing. Total configured buffer size is distributed over the
//! shards; small buffers remain single-shard so their maximum block size is unchanged.
class ShardedMemoryBuffer final : public MemorySource {
public:
	static constexpr unsigned defaultShardCount = 4;

	explicit ShardedMemoryBuffer(uint64_t bufferSize, uint64_t pageSize = MemoryBuffer::defaultPageSize,
	                             unsigned shardCount = defaultShardCount);
	~ShardedMemoryBuffer() override;

	ShardedMemoryBuffer(const ShardedMemoryBuffer &) = delete;
	ShardedMemoryBuffer &operator=(const ShardedMemoryBuffer &) = delete;

	// MemorySource interface
	std::pair<void *, uintptr_t> allocateFlexible(uintptr_t minSize, uintptr_t desiredSize,
	                                              AllocationFlags flags = DefaultAllocation) override;
	void deallocate(void *ptr, uintptr_t size) noexcept override;
	std::pair<void *, uintptr_t> allocatePageAligned(uintptr_t size,
	                                                 AllocationFlags flags = DefaultAllocation) override;
	void deallocatePageAligned(void *ptr, uintptr_t size) noexcept override;

	//! Whether all shard arenas were allocated successfully.
	bool isInitialized() const noexcept;
	//! Effective base page size (rounded up to the OS page size).
	uint64_t getPageSize() const noexcept;
	//! Total arena size across shards.
	uint64_t getBufferSize() const noexcept;
	//! Largest block any single shard can allocate.
	uint64_t getMaximumBlockSize() const noexcept;
	//! Is ptr inside any shard arena range?
	bool contains(const void *ptr) const noexcept;
	//! Number of active shards (1 for small buffers).
	unsigned getShardCount() const noexcept;

	//! Aggregated statistics over all shards. high_water_bytes is the sum of the
	//! per-shard high-water marks (an upper bound on the global peak).
	MemoryBufferStats getStats() const;

private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
};

} // namespace umbra_allocator
