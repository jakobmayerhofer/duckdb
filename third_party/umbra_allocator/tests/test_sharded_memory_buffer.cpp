// Tests for the ShardedMemoryBuffer wrapper.

#include "test_support.hpp"

#include "umbra_allocator/sharded_memory_buffer.hpp"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

using namespace umbra_allocator;
using namespace umbra_allocator_test;

namespace {

void writePattern(void *ptr, uintptr_t size, uint8_t seed) {
	auto *bytes = static_cast<uint8_t *>(ptr);
	for (uintptr_t i = 0; i < size; i++) {
		bytes[i] = static_cast<uint8_t>((seed + i * 31) & 0xFF);
	}
}

bool checkPattern(const void *ptr, uintptr_t size, uint8_t seed) {
	const auto *bytes = static_cast<const uint8_t *>(ptr);
	for (uintptr_t i = 0; i < size; i++) {
		if (bytes[i] != static_cast<uint8_t>((seed + i * 31) & 0xFF)) {
			return false;
		}
	}
	return true;
}

} // namespace

void run_sharded_memory_buffer_tests() {
	run_case("sharded_buffer/small_single_shard", [] {
		ShardedMemoryBuffer buffer(8 * 1024 * 1024, 64 * 1024, 4);
		REQUIRE(buffer.isInitialized());
		CHECK_EQ(buffer.getShardCount(), 1u);
		CHECK_EQ(buffer.getBufferSize(), uint64_t {8 * 1024 * 1024});
		auto [ptr, size] = buffer.allocateFlexible(1024, 1024);
		REQUIRE(ptr != nullptr);
		CHECK(size >= 1024u);
		REQUIRE(buffer.contains(ptr));
		writePattern(ptr, 1024, 7);
		CHECK(checkPattern(ptr, 1024, 7));
		buffer.deallocate(ptr, size);
		CHECK_EQ(buffer.getStats().current_allocated_bytes, uint64_t {0});
	});

	run_case("sharded_buffer/multi_shard_cross_thread", [] {
		constexpr uint64_t ARENA = 512ULL * 1024 * 1024;
		ShardedMemoryBuffer buffer(ARENA, 64 * 1024, 4);
		REQUIRE(buffer.isInitialized());
		CHECK(buffer.getShardCount() > 1u);
		CHECK_EQ(buffer.getBufferSize(), ARENA);
		CHECK(buffer.getMaximumBlockSize() > 0);

		constexpr int THREADS = 4;
		constexpr int ALLOCS = 200;
		std::vector<std::pair<void *, uintptr_t>> allocated[THREADS];
		std::vector<std::thread> workers;
		std::atomic<int> errors {0};
		for (int t = 0; t < THREADS; t++) {
			workers.emplace_back([&, t]() {
				for (int i = 0; i < ALLOCS; i++) {
					const uintptr_t size = 64 + static_cast<uintptr_t>((t * 97 + i * 53) % 200000);
					auto [ptr, real_size] = buffer.allocateFlexible(size, size);
					if (!ptr || real_size < size || !buffer.contains(ptr)) {
						errors.fetch_add(1);
						continue;
					}
					writePattern(ptr, size, static_cast<uint8_t>(t * 31 + i));
					allocated[t].emplace_back(ptr, real_size);
				}
			});
		}
		for (auto &worker : workers) {
			worker.join();
		}
		CHECK_EQ(errors.load(), 0);
		for (int t = 0; t < THREADS; t++) {
			for (std::size_t i = 0; i < allocated[t].size(); i++) {
				const auto &entry = allocated[t][i];
				const uintptr_t size = 64 + static_cast<uintptr_t>((t * 97 + static_cast<int>(i) * 53) % 200000);
				if (!checkPattern(entry.first, size, static_cast<uint8_t>(t * 31 + static_cast<int>(i)))) {
					errors.fetch_add(1);
				}
			}
		}
		CHECK_EQ(errors.load(), 0);
		// Free from a different thread than the allocator to exercise range dispatch.
		std::thread freer([&]() {
			for (int t = 0; t < THREADS; t++) {
				for (const auto &entry : allocated[t]) {
					buffer.deallocate(entry.first, entry.second);
				}
			}
		});
		freer.join();
		const auto stats = buffer.getStats();
		CHECK_EQ(stats.current_allocated_bytes, uint64_t {0});
		CHECK_EQ(stats.allocation_requests, uint64_t(THREADS * ALLOCS));
		CHECK_EQ(stats.deallocation_requests, uint64_t(THREADS * ALLOCS));
	});
}
