//===----------------------------------------------------------------------===//
//                         Umbra Sharded MemoryBuffer (ported MVP extension)
//===----------------------------------------------------------------------===//

#include "umbra_allocator/sharded_memory_buffer.hpp"

#include <atomic>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace umbra_allocator {

namespace {

constexpr std::size_t shardSlotCount = 64;
std::atomic<uint32_t> nextShardSlot {0};

inline unsigned getShardSlot() noexcept {
	static thread_local unsigned slot =
	    nextShardSlot.fetch_add(1, std::memory_order_relaxed) % shardSlotCount;
	return slot;
}

unsigned SelectShardCount(uint64_t totalPages, unsigned requested) noexcept {
	if (requested <= 1) {
		return 1;
	}
	// Keep small arenas single-shard so their largest-block behavior does not change.
	if (totalPages < 4096) {
		return 1;
	}
	if (totalPages < 8192) {
		return requested < 2 ? requested : 2;
	}
	return requested < 8 ? requested : 8;
}

} // namespace

struct ShardedMemoryBuffer::Impl {
	std::vector<std::unique_ptr<MemoryBuffer>> buffers;
	std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
	uint64_t page_size = 0;
	uint64_t total_size = 0;
	uint64_t max_block_size = 0;
	bool initialized = false;

	Impl(uint64_t bufferSize, uint64_t pageSize, unsigned shardCount) {
		const uint64_t osPageSize = static_cast<uint64_t>(MemorySource::getPhysicalPageSize());
		const uint64_t osPage = osPageSize ? osPageSize : uint64_t {4096};
		uint64_t requestedPageSize = pageSize ? pageSize : MemoryBuffer::defaultPageSize;
		const uint64_t remainder = requestedPageSize % osPage;
		if (remainder != 0) {
			const uint64_t padding = osPage - remainder;
			if (requestedPageSize > std::numeric_limits<uint64_t>::max() - padding) {
				return;
			}
			requestedPageSize += padding;
		}
		if (requestedPageSize == 0) {
			return;
		}
		uint64_t totalPages =
		    bufferSize ? (bufferSize / requestedPageSize + (bufferSize % requestedPageSize != 0 ? 1 : 0)) : 1;
		if (totalPages == 0 || totalPages > std::numeric_limits<uint64_t>::max() / requestedPageSize) {
			return;
		}
		const uint64_t allocationSize = totalPages * requestedPageSize;
		if (allocationSize > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
			return;
		}
		const unsigned shardCountActual = SelectShardCount(totalPages, shardCount ? shardCount : 1);
		const uint64_t basePages = totalPages / shardCountActual;
		const uint64_t extraPages = totalPages % shardCountActual;
		buffers.reserve(shardCountActual);
		ranges.reserve(shardCountActual);
		for (unsigned shard = 0; shard < shardCountActual; shard++) {
			const uint64_t pages = basePages + (static_cast<uint64_t>(shard) < extraPages ? 1 : 0);
			if (pages == 0) {
				continue;
			}
			auto buffer = std::make_unique<MemoryBuffer>(pages * requestedPageSize, requestedPageSize);
			if (!buffer->isInitialized()) {
				buffers.clear();
				ranges.clear();
				return;
			}
			const auto range = buffer->getMemoryRange();
			const uintptr_t base = reinterpret_cast<uintptr_t>(range.first);
			ranges.emplace_back(base, base + static_cast<uintptr_t>(range.second));
			total_size += buffer->getBufferSize();
			if (buffer->getMaximumBlockSize() > max_block_size) {
				max_block_size = buffer->getMaximumBlockSize();
			}
			buffers.push_back(std::move(buffer));
		}
		if (buffers.empty()) {
			return;
		}
		page_size = requestedPageSize;
		initialized = true;
	}

	template <class Function>
	auto Route(Function &&function) -> decltype(function(std::declval<MemoryBuffer &>())) {
		if (!initialized || buffers.empty()) {
			return {nullptr, 0};
		}
		const std::size_t count = buffers.size();
		const std::size_t start = static_cast<std::size_t>(getShardSlot() % count);
		for (std::size_t offset = 0; offset < count; offset++) {
			auto result = function(*buffers[(start + offset) % count]);
			if (result.first) {
				return result;
			}
		}
		return {nullptr, 0};
	}

	MemoryBuffer *FindShard(const void *ptr) const noexcept {
		if (!initialized || !ptr) {
			return nullptr;
		}
		const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
		for (std::size_t i = 0; i < ranges.size(); i++) {
			if (address >= ranges[i].first && address < ranges[i].second) {
				return buffers[i].get();
			}
		}
		return nullptr;
	}
};

ShardedMemoryBuffer::ShardedMemoryBuffer(uint64_t bufferSize, uint64_t pageSize, unsigned shardCount)
    : impl_(new Impl(bufferSize, pageSize, shardCount)) {
}

ShardedMemoryBuffer::~ShardedMemoryBuffer() = default;

std::pair<void *, uintptr_t> ShardedMemoryBuffer::allocateFlexible(uintptr_t minSize, uintptr_t desiredSize,
                                                                    AllocationFlags flags) {
	return impl_->Route([&](MemoryBuffer &buffer) { return buffer.allocateFlexible(minSize, desiredSize, flags); });
}

void ShardedMemoryBuffer::deallocate(void *ptr, uintptr_t size) noexcept {
	if (auto *buffer = impl_->FindShard(ptr)) {
		buffer->deallocate(ptr, size);
	}
}

std::pair<void *, uintptr_t> ShardedMemoryBuffer::allocatePageAligned(uintptr_t size, AllocationFlags flags) {
	return impl_->Route([&](MemoryBuffer &buffer) { return buffer.allocatePageAligned(size, flags); });
}

void ShardedMemoryBuffer::deallocatePageAligned(void *ptr, uintptr_t size) noexcept {
	if (auto *buffer = impl_->FindShard(ptr)) {
		buffer->deallocatePageAligned(ptr, size);
	}
}

bool ShardedMemoryBuffer::isInitialized() const noexcept {
	return impl_ && impl_->initialized;
}

uint64_t ShardedMemoryBuffer::getPageSize() const noexcept {
	return impl_ ? impl_->page_size : 0;
}

uint64_t ShardedMemoryBuffer::getBufferSize() const noexcept {
	return impl_ ? impl_->total_size : 0;
}

uint64_t ShardedMemoryBuffer::getMaximumBlockSize() const noexcept {
	return impl_ ? impl_->max_block_size : 0;
}

bool ShardedMemoryBuffer::contains(const void *ptr) const noexcept {
	return impl_ && impl_->FindShard(ptr) != nullptr;
}

unsigned ShardedMemoryBuffer::getShardCount() const noexcept {
	return impl_ ? static_cast<unsigned>(impl_->buffers.size()) : 0;
}

MemoryBufferStats ShardedMemoryBuffer::getStats() const {
	MemoryBufferStats result;
	if (!impl_) {
		return result;
	}
	for (const auto &buffer : impl_->buffers) {
		const auto stats = buffer->getStats();
		result.allocation_requests += stats.allocation_requests;
		result.allocation_failures += stats.allocation_failures;
		result.requested_bytes += stats.requested_bytes;
		result.returned_bytes += stats.returned_bytes;
		result.deallocation_requests += stats.deallocation_requests;
		result.deallocated_bytes += stats.deallocated_bytes;
		result.current_allocated_bytes += stats.current_allocated_bytes;
		result.high_water_bytes += stats.high_water_bytes;
		result.splits += stats.splits;
		result.merges += stats.merges;
		result.lock_contentions += stats.lock_contentions;
	}
	return result;
}

} // namespace umbra_allocator
