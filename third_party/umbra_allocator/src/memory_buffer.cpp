//===----------------------------------------------------------------------===//
//                         Umbra MemoryBuffer (Fibonacci allocator, ported)
//
// Ported from umbra-students/rts/buffer/MemoryBuffer.cpp for the Scope 1 MVP.
// Keep this library free of DuckDB dependencies.
//===----------------------------------------------------------------------===//

#include "umbra_allocator/memory_buffer.hpp"

#include <cassert>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#else
#include <sys/mman.h>
#endif

namespace umbra_allocator {

namespace {

#if defined(_MSC_VER)
unsigned ctz64(uint64_t value) noexcept {
	unsigned long index = 0;
	_BitScanForward64(&index, value);
	return static_cast<unsigned>(index);
}
unsigned clz64(uint64_t value) noexcept {
	unsigned long index = 0;
	_BitScanReverse64(&index, value);
	return 63u - static_cast<unsigned>(index);
}
#else
unsigned ctz64(uint64_t value) noexcept {
	return static_cast<unsigned>(__builtin_ctzll(value));
}
unsigned clz64(uint64_t value) noexcept {
	return static_cast<unsigned>(__builtin_clzll(value));
}
#endif

//! Rarely used, exact high 64 bits of a 64x64-bit product.
uint64_t multiplyHigh(uint64_t a, uint64_t b) noexcept {
	const uint64_t aLow = static_cast<uint32_t>(a);
	const uint64_t aHigh = a >> 32;
	const uint64_t bLow = static_cast<uint32_t>(b);
	const uint64_t bHigh = b >> 32;
	const uint64_t lowLow = aLow * bLow;
	const uint64_t highLow = aHigh * bLow;
	const uint64_t lowHigh = aLow * bHigh;
	const uint64_t highHigh = aHigh * bHigh;
	const uint64_t middle = ((lowLow >> 32) + (highLow & 0xffffffffull) + (lowHigh & 0xffffffffull)) >> 32;
	return highHigh + (highLow >> 32) + (lowHigh >> 32) + middle;
}

//! Exact check: a * p > desired + desired / 8 (without overflow).
bool productExceedsSlack(uint64_t a, uint64_t p, uint64_t desired) noexcept {
	const uint64_t productLow = a * p;
	const uint64_t productHigh = multiplyHigh(a, p);
	const uint64_t boundLow = desired + desired / 8;
	const uint64_t boundHigh = (boundLow < desired) ? 1u : 0u;
	return (productHigh > boundHigh) || ((productHigh == boundHigh) && (productLow > boundLow));
}

#if defined(_WIN32)
void *allocateArena(std::size_t size) noexcept {
	return VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}
void freeArena(void *ptr, std::size_t /*size*/) noexcept {
	if (ptr) {
		VirtualFree(ptr, 0, MEM_RELEASE);
	}
}
void hugePageHint(void * /*ptr*/, std::size_t /*size*/) noexcept {
}
#else
void *allocateArena(std::size_t size) noexcept {
#if !defined(MAP_ANONYMOUS) && defined(MAP_ANON)
	const int flags = MAP_PRIVATE | MAP_ANON;
#else
	const int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#endif
	void *ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, flags, -1, 0);
	if (ptr == MAP_FAILED) {
		return nullptr;
	}
	return ptr;
}
void freeArena(void *ptr, std::size_t size) noexcept {
	if (ptr) {
		munmap(ptr, size);
	}
}
void hugePageHint(void *ptr, std::size_t size) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
	madvise(ptr, size, MADV_HUGEPAGE);
#else
	(void)ptr;
	(void)size;
#endif
}
#endif

} // namespace

//===----------------------------------------------------------------------===//
// FreeListSummary
//===----------------------------------------------------------------------===//

unsigned MemoryBuffer::FreeListSummary::findNextNonEmpty(unsigned min) const noexcept {
	if (min >= 128) {
		return notFound;
	}
	if (min < 64) {
		const uint64_t probe = words[0] & (~uint64_t {0} << min);
		if (probe) {
			return ctz64(probe);
		}
		return words[1] ? (ctz64(words[1]) + 64) : notFound;
	}
	const uint64_t probe = words[1] & (~uint64_t {0} << (min - 64));
	return probe ? (ctz64(probe) + 64) : notFound;
}

unsigned MemoryBuffer::FreeListSummary::findNonEmptyInRange(unsigned min, unsigned max) const noexcept {
	if (min > max || min >= 128) {
		return notFound;
	}
	if (max >= 128) {
		max = 127;
	}
	auto bitsBetween = [](unsigned low, unsigned high) {
		assert((low <= high) && (high < 64));
		return (((~uint64_t {0}) >> low) << (low + 63 - high)) >> (63 - high);
	};
	if (max >= 64) {
		uint64_t mask = words[1] & bitsBetween((min < 64) ? 0 : (min - 64), max - 64);
		if (mask) {
			return 127 - clz64(mask);
		}
		if (min < 64) {
			mask = words[0] & bitsBetween(min, 63);
			if (mask) {
				return 63 - clz64(mask);
			}
		}
	} else {
		const uint64_t mask = words[0] & bitsBetween(min, max);
		if (mask) {
			return 63 - clz64(mask);
		}
	}
	return notFound;
}

//===----------------------------------------------------------------------===//
// Constructor / destructor
//===----------------------------------------------------------------------===//

MemoryBuffer::MemoryBuffer(uint64_t bufferSize, uint64_t pageSize, bool trackStats)
    : track_stats_(trackStats) {
	// Effective page size must be a multiple of the OS page so that every block start
	// (arena base + page index * page_size_) is OS-page aligned.
	const uint64_t osPageSize = static_cast<uint64_t>(MemorySource::getPhysicalPageSize());
	const uint64_t osPage = osPageSize ? osPageSize : uint64_t {4096};
	uint64_t requestedPageSize = pageSize ? pageSize : defaultPageSize;
	const uint64_t remainder = requestedPageSize % osPage;
	if (remainder != 0) {
		const uint64_t padding = osPage - remainder;
		if (requestedPageSize > std::numeric_limits<uint64_t>::max() - padding) {
			return; // Overflow rounding: stay uninitialized.
		}
		requestedPageSize += padding;
	}
	if (requestedPageSize == 0) {
		return;
	}

	uint64_t pages = bufferSize ? (bufferSize / requestedPageSize + (bufferSize % requestedPageSize != 0 ? 1 : 0)) : 1;
	if (pages == 0 || pages > std::numeric_limits<uint64_t>::max() / requestedPageSize) {
		return; // Overflow: stay uninitialized.
	}
	const uint64_t allocationSize = pages * requestedPageSize;
	if (allocationSize > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
		return;
	}

	void *arena = allocateArena(static_cast<std::size_t>(allocationSize));
	if (!arena) {
		return;
	}
	Description *descriptions =
	    static_cast<Description *>(std::calloc(static_cast<std::size_t>(pages), sizeof(Description)));
	if (!descriptions) {
		freeArena(arena, static_cast<std::size_t>(allocationSize));
		return;
	}

	page_size_ = requestedPageSize;
	page_count_ = pages;
	memory_ = static_cast<std::byte *>(arena);
	descriptions_ = descriptions;
	hugePageHint(memory_, static_cast<std::size_t>(allocationSize));

	// Greedy Zeckendorf decomposition of the page count into the initial free forest.
	uint64_t offset = 0;
	uint64_t remaining = page_count_;
	bool firstRoot = true;
	while (remaining) {
		const unsigned sizeClass = getSizeClassForSizeRoundingDown(remaining * page_size_);
		const uint64_t blockPages = Fibonacci::numbers[sizeClass];
		Description *descriptor = descriptions_ + offset;
		descriptor->sizeClass = static_cast<uint8_t>(sizeClass);
		descriptor->depth = 0;
		descriptor->leftSizeClass = 0;
		descriptor->state = Description::buildStateFree(true, false);
		addToFreeList(sizeClass, descriptor);
		if (firstRoot) {
			max_block_size_ = blockPages * page_size_;
			firstRoot = false;
		}
		offset += blockPages;
		remaining -= blockPages;
	}
}

MemoryBuffer::~MemoryBuffer() {
	if (memory_) {
		freeArena(memory_, static_cast<std::size_t>(page_count_ * page_size_));
	}
	if (descriptions_) {
		std::free(descriptions_);
	}
}

//===----------------------------------------------------------------------===//
// Size-class helpers
//===----------------------------------------------------------------------===//

unsigned MemoryBuffer::getSizeClassForSizeRoundingUp(uintptr_t size) const noexcept {
	static_assert(sizeClassCount == static_cast<unsigned>(Fibonacci::numberCount), "");
	const uint64_t effectivePageSize = page_size_ ? page_size_ : defaultPageSize;
	const uint64_t pages = size / effectivePageSize + ((size % effectivePageSize) != 0 ? 1 : 0);
	if (pages <= 1) {
		return 0;
	}
	if (pages > Fibonacci::numbers.back()) {
		return sizeClassCount; // Sentinel: too large for any size class.
	}
	return static_cast<unsigned>(Fibonacci::computeFibonacciIndex(static_cast<std::size_t>(pages)));
}

unsigned MemoryBuffer::getSizeClassForSizeRoundingDown(uintptr_t size) const noexcept {
	const unsigned sizeClass = getSizeClassForSizeRoundingUp(size);
	if (sizeClass == 0) {
		return 0;
	}
	if (sizeClass >= sizeClassCount) {
		return sizeClassCount;
	}
	const uint64_t effectivePageSize = page_size_ ? page_size_ : defaultPageSize;
	// Fibonacci::numbers[sizeClass] * pageSize > size, overflow-free.
	return (Fibonacci::numbers[sizeClass] > size / effectivePageSize) ? (sizeClass - 1) : sizeClass;
}

uint64_t MemoryBuffer::getPageIndex(const void *ptr) const noexcept {
	const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
	const uintptr_t base = reinterpret_cast<uintptr_t>(memory_);
	return static_cast<uint64_t>((address - base) / page_size_);
}

//===----------------------------------------------------------------------===//
// Free tree management (stores nodes inside the free block memory)
//===----------------------------------------------------------------------===//

MemoryBuffer::FreeTreeNode *MemoryBuffer::accessFreeTreeNode(uint64_t id) noexcept {
	return reinterpret_cast<FreeTreeNode *>(memory_ + page_size_ * (id - 1));
}

void MemoryBuffer::rotateFreeTreeNode(uint64_t id) noexcept {
	FreeTreeNode *x = accessFreeTreeNode(id);
	const uint64_t parentId = x->parent;
	FreeTreeNode *p = accessFreeTreeNode(parentId);
	const uint64_t grandparentId = p->parent;
	const bool isParentRoot = !grandparentId;
	const bool isLeftChild = (id == p->left);

	if (isLeftChild) {
		if (x->right) {
			accessFreeTreeNode(x->right)->parent = parentId;
		}
		p->left = x->right;
	} else {
		if (x->left) {
			accessFreeTreeNode(x->left)->parent = parentId;
		}
		p->right = x->left;
	}
	p->parent = id;
	if (!isLeftChild) {
		x->left = parentId;
	} else {
		x->right = parentId;
	}
	x->parent = grandparentId;
	if (!isParentRoot) {
		FreeTreeNode *g = accessFreeTreeNode(grandparentId);
		if (parentId == g->left) {
			g->left = id;
		} else {
			g->right = id;
		}
	}
}

void MemoryBuffer::splayFreeTreeNode(uint64_t id) noexcept {
	while (true) {
		FreeTreeNode *node = accessFreeTreeNode(id);
		if (!node->parent) {
			break;
		}
		FreeTreeNode *parent = accessFreeTreeNode(node->parent);
		if (parent->parent) {
			FreeTreeNode *grandparent = accessFreeTreeNode(parent->parent);
			const bool zigZig = ((id == parent->left) == (node->parent == grandparent->left));
			rotateFreeTreeNode(zigZig ? node->parent : id);
		}
		rotateFreeTreeNode(id);
	}
}

void MemoryBuffer::addToFreeList(unsigned sizeClass, Description *descriptor) noexcept {
	assert((descriptor->sizeClass == sizeClass) && (descriptor->isFree()));

	const uint64_t id = static_cast<uint64_t>(descriptor - descriptions_) + 1;
	FreeTreeNode *node = accessFreeTreeNode(id);
	node->left = node->right = node->parent = 0;
	if (!free_lists_[sizeClass]) {
		free_lists_[sizeClass] = id;
		free_list_summary_.markNonEmpty(sizeClass);
	} else {
		uint64_t parentId = 0;
		uint64_t current = free_lists_[sizeClass];
		while (current) {
			parentId = current;
			FreeTreeNode *currentNode = accessFreeTreeNode(current);
			current = (id > current) ? currentNode->right : currentNode->left;
		}
		FreeTreeNode *parent = accessFreeTreeNode(parentId);
		node->parent = parentId;
		if (id > parentId) {
			parent->right = id;
		} else {
			parent->left = id;
		}

		splayFreeTreeNode(id);
		free_lists_[sizeClass] = id;
	}
}

MemoryBuffer::Description *MemoryBuffer::pickFromFreeList(unsigned sizeClass) noexcept {
	// Pick the largest id.
	uint64_t id = free_lists_[sizeClass];
	while (true) {
		FreeTreeNode *node = accessFreeTreeNode(id);
		if (node->right) {
			id = node->right;
			continue;
		}
		splayFreeTreeNode(id);

		free_lists_[sizeClass] = node->left;
		if (!node->left) {
			free_list_summary_.markEmpty(sizeClass);
		} else {
			accessFreeTreeNode(node->left)->parent = 0;
		}

		return descriptions_ + id - 1;
	}
}

void MemoryBuffer::removeFromFreeList(unsigned sizeClass, Description *descriptor) noexcept {
	const uint64_t id = static_cast<uint64_t>(descriptor - descriptions_) + 1;
	splayFreeTreeNode(id);

	FreeTreeNode *node = accessFreeTreeNode(id);
	if (!node->left) {
		free_lists_[sizeClass] = node->right;
		if (!node->right) {
			free_list_summary_.markEmpty(sizeClass);
		} else {
			accessFreeTreeNode(node->right)->parent = 0;
		}
	} else if (!node->right) {
		free_lists_[sizeClass] = node->left;
		accessFreeTreeNode(node->left)->parent = 0;
	} else {
		uint64_t iter = node->right;
		FreeTreeNode *i = accessFreeTreeNode(iter);
		while (i->left) {
			iter = i->left;
			i = accessFreeTreeNode(iter);
		}
		i->left = node->left;
		accessFreeTreeNode(i->left)->parent = iter;
		accessFreeTreeNode(node->right)->parent = 0;
		splayFreeTreeNode(iter);
		free_lists_[sizeClass] = iter;
	}
}

std::byte *MemoryBuffer::getMemory(Description *descriptor) noexcept {
	return memory_ + (static_cast<uint64_t>(descriptor - descriptions_) * page_size_);
}

//===----------------------------------------------------------------------===//
// Single-threaded allocation / deallocation logic
//===----------------------------------------------------------------------===//

std::pair<void *, uintptr_t> MemoryBuffer::allocateImpl(unsigned minClass, unsigned maxClass) noexcept {
	unsigned selected = free_list_summary_.findNonEmptyInRange(minClass, maxClass);
	if (selected != FreeListSummary::notFound) {
		Description *descriptor = pickFromFreeList(selected);
		descriptor->state = Description::buildStateOccupied(descriptor->isLeft(), descriptor->getParentBit());
		return {getMemory(descriptor), static_cast<uintptr_t>(Fibonacci::numbers[selected] * page_size_)};
	}

	// Check whether a larger block can be split.
	selected = free_list_summary_.findNextNonEmpty(maxClass);
	if (selected == FreeListSummary::notFound) {
		return {nullptr, 0};
	}

	// Break the block into Fibonacci pieces until the desired class is reached.
	Description *descriptor = pickFromFreeList(selected);
	while (true) {
		const bool parentLeft = descriptor->isLeft();
		const bool parentParent = descriptor->getParentBit();

		if (track_stats_) {
			++stats_.splits;
		}

		const unsigned leftClass = selected - 1;
		const unsigned rightClass = leftClass ? (leftClass - 1) : 0;
		Description *leftDescriptor = descriptor;
		Description *rightDescriptor = leftDescriptor + Fibonacci::numbers[leftClass];
		leftDescriptor->depth++;
		rightDescriptor->depth = leftDescriptor->depth;
		leftDescriptor->sizeClass = static_cast<uint8_t>(leftClass);
		rightDescriptor->sizeClass = static_cast<uint8_t>(rightClass);
		rightDescriptor->leftSizeClass = static_cast<uint8_t>(leftClass);

		if (maxClass == rightClass) {
			leftDescriptor->state = Description::buildStateFree(true, parentLeft);
			rightDescriptor->state = Description::buildStateOccupied(false, parentParent);
			addToFreeList(leftClass, leftDescriptor);
			return {getMemory(rightDescriptor), static_cast<uintptr_t>(Fibonacci::numbers[rightClass] * page_size_)};
		} else if (maxClass == leftClass) {
			leftDescriptor->state = Description::buildStateOccupied(true, parentLeft);
			rightDescriptor->state = Description::buildStateFree(false, parentParent);
			addToFreeList(rightClass, rightDescriptor);
			return {getMemory(leftDescriptor), static_cast<uintptr_t>(Fibonacci::numbers[leftClass] * page_size_)};
		} else {
			leftDescriptor->state = Description::buildStateFree(true, parentLeft);
			rightDescriptor->state = Description::buildStateOccupied(false, parentParent);
			addToFreeList(leftClass, leftDescriptor);
			descriptor = rightDescriptor;
			selected = rightClass;
		}
	}
}

void MemoryBuffer::deallocateImpl(void *ptr) noexcept {
	// Merge with free buddies as far as possible.
	Description *descriptor = descriptions_ + getPageIndex(ptr);
	while (descriptor->depth) {
		if (descriptor->isLeft()) {
			Description *otherDescriptor = descriptor + Fibonacci::numbers[descriptor->sizeClass];
			if ((!otherDescriptor->isFree()) || (otherDescriptor->depth != descriptor->depth)) {
				break;
			}
			removeFromFreeList(otherDescriptor->sizeClass, otherDescriptor);
			descriptor->state =
			    Description::buildStateOccupied(descriptor->getParentBit(), otherDescriptor->getParentBit());
			*otherDescriptor = {};
			if (track_stats_) {
				++stats_.merges;
			}
		} else {
			Description *otherDescriptor = descriptor - Fibonacci::numbers[descriptor->leftSizeClass];
			if ((!otherDescriptor->isFree()) || (otherDescriptor->depth != descriptor->depth)) {
				break;
			}
			removeFromFreeList(otherDescriptor->sizeClass, otherDescriptor);
			otherDescriptor->state =
			    Description::buildStateOccupied(otherDescriptor->getParentBit(), descriptor->getParentBit());
			*descriptor = {};
			descriptor = otherDescriptor;
			if (track_stats_) {
				++stats_.merges;
			}
		}
		descriptor->sizeClass++;
		descriptor->depth--;
	}

	// And mark as free.
	descriptor->state = Description::buildStateFree(descriptor->isLeft(), descriptor->getParentBit());
	addToFreeList(descriptor->sizeClass, descriptor);
}

//===----------------------------------------------------------------------===//
// Locking / statistics
//===----------------------------------------------------------------------===//

MemoryBufferStats MemoryBuffer::getStats() const {
	std::lock_guard<std::mutex> lock(mutex_);
	if (!track_stats_) {
		return MemoryBufferStats {};
	}
	MemoryBufferStats result = stats_;
	result.lock_contentions = lock_contentions_.load(std::memory_order_relaxed);
	return result;
}

//===----------------------------------------------------------------------===//
// Public interface
//===----------------------------------------------------------------------===//

std::pair<void *, uintptr_t> MemoryBuffer::tryAllocateImpl(uintptr_t minSize, uintptr_t desiredSize) noexcept {
	if (!desiredSize) {
		return {nullptr, 0};
	}

	const unsigned minClass = getSizeClassForSizeRoundingUp(minSize);
	const unsigned maxClassInitial = getSizeClassForSizeRoundingUp(desiredSize);

	std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
	if (!lock.try_lock()) {
		if (track_stats_) {
			lock_contentions_.fetch_add(1, std::memory_order_relaxed);
		}
		lock.lock();
	}
	if (track_stats_) {
		++stats_.allocation_requests;
	}

	if (!memory_ || (minSize > desiredSize) || (minClass >= sizeClassCount) || (maxClassInitial >= sizeClassCount)) {
		if (track_stats_) {
			++stats_.allocation_failures;
		}
		return {nullptr, 0};
	}

	unsigned maxClass = maxClassInitial;
	if ((maxClass > minClass) && productExceedsSlack(Fibonacci::numbers[maxClass], page_size_, desiredSize)) {
		--maxClass;
	}

	const auto allocation = allocateImpl(minClass, maxClass);
	if (!allocation.first) {
		if (track_stats_) {
			++stats_.allocation_failures;
		}
		return {nullptr, 0};
	}

	if (track_stats_) {
		stats_.requested_bytes += static_cast<uint64_t>(minSize);
		stats_.returned_bytes += static_cast<uint64_t>(allocation.second);
		stats_.current_allocated_bytes += static_cast<uint64_t>(allocation.second);
		if (stats_.current_allocated_bytes > stats_.high_water_bytes) {
			stats_.high_water_bytes = stats_.current_allocated_bytes;
		}
	}
	return allocation;
}

std::pair<void *, uintptr_t> MemoryBuffer::tryAllocate(uintptr_t minSize, uintptr_t desiredSize) noexcept {
	return tryAllocateImpl(minSize, desiredSize);
}

std::pair<void *, uintptr_t> MemoryBuffer::allocate(uintptr_t minSize, uintptr_t desiredSize) {
	auto allocation = tryAllocate(minSize, desiredSize);
	if (!allocation.first && desiredSize) {
		throw std::bad_alloc();
	}
	return allocation;
}

std::pair<std::byte *, uintptr_t> MemoryBuffer::getMemoryRange() const noexcept {
	if (!memory_) {
		return {nullptr, 0};
	}
	return {memory_, static_cast<uintptr_t>(page_count_ * page_size_)};
}

bool MemoryBuffer::contains(const void *ptr) const noexcept {
	if (!memory_ || !ptr) {
		return false;
	}
	const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
	const uintptr_t base = reinterpret_cast<uintptr_t>(memory_);
	const uintptr_t end = base + static_cast<uintptr_t>(page_count_ * page_size_);
	return (address >= base) && (address < end);
}

void MemoryBuffer::deallocate(void *ptr) noexcept {
	if (!ptr) {
		return;
	}
	assert(memory_ != nullptr);
	if (!memory_) {
		return;
	}
	const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
	const uintptr_t base = reinterpret_cast<uintptr_t>(memory_);
	const uintptr_t end = base + static_cast<uintptr_t>(page_count_ * page_size_);
	assert((address >= base) && (address < end));
	assert(((address - base) % page_size_) == 0);
	if ((address < base) || (address >= end)) {
		return;
	}

	std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
	if (!lock.try_lock()) {
		if (track_stats_) {
			lock_contentions_.fetch_add(1, std::memory_order_relaxed);
		}
		lock.lock();
	}

	Description *descriptor = descriptions_ + getPageIndex(ptr);
	const uint64_t size = Fibonacci::numbers[descriptor->sizeClass] * page_size_;
	if (track_stats_) {
		++stats_.deallocation_requests;
		stats_.deallocated_bytes += size;
		assert(stats_.current_allocated_bytes >= size);
		stats_.current_allocated_bytes -= size;
	}
	deallocateImpl(ptr);
}

std::pair<void *, uintptr_t> MemoryBuffer::allocateFlexible(uintptr_t minSize, uintptr_t desiredSize,
                                                            AllocationFlags flags) {
	auto allocation = tryAllocateImpl(minSize, desiredSize);
	if (allocation.first && ((static_cast<unsigned>(flags) & static_cast<unsigned>(AllocationFlags::InitZero)) != 0)) {
		std::memset(allocation.first, 0, allocation.second);
	}
	return allocation;
}

void MemoryBuffer::deallocate(void *ptr, uintptr_t /*size*/) noexcept {
	deallocate(ptr);
}

std::pair<void *, uintptr_t> MemoryBuffer::allocatePageAligned(uintptr_t size, AllocationFlags flags) {
	// Block starts are aligned to at least the OS page size (arena base is OS-page aligned and
	// page_size_ is a multiple of the OS page).
	return allocateFlexible(size, size, flags);
}

void MemoryBuffer::deallocatePageAligned(void *ptr, uintptr_t /*size*/) noexcept {
	deallocate(ptr);
}

} // namespace umbra_allocator
