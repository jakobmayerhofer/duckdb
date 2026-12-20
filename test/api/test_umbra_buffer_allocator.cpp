#include "catch.hpp"
#include "test_helpers.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/storage/buffer_manager.hpp"
#include "duckdb/storage/umbra_buffer_allocator.hpp"

#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

using namespace duckdb;

namespace {

constexpr idx_t UMBRA_PAGE_SIZE = 64 * 1024;
constexpr idx_t UMBRA_LARGE_REQUEST = 40 * 1024; // >= 32 KiB large path threshold

void EnableUmbra(DBConfig &config, idx_t arena_bytes, bool fallback = true, idx_t page_size = UMBRA_PAGE_SIZE) {
	config.options.enable_umbra_buffer_allocator = true;
	config.options.umbra_buffer_allocator_memory = arena_bytes;
	config.options.umbra_buffer_allocator_fallback = fallback;
	config.options.umbra_buffer_allocator_page_size = page_size;
}

void FillPattern(data_ptr_t pointer, idx_t size, uint8_t seed) {
	for (idx_t i = 0; i < size; i++) {
		pointer[i] = static_cast<uint8_t>((seed + i * 31) & 0xFF);
	}
}

bool CheckPattern(const_data_ptr_t pointer, idx_t size, uint8_t seed) {
	for (idx_t i = 0; i < size; i++) {
		if (pointer[i] != static_cast<uint8_t>((seed + i * 31) & 0xFF)) {
			return false;
		}
	}
	return true;
}

} // namespace

TEST_CASE("Umbra buffer allocator is disabled by default", "[api][umbra_buffer_allocator]") {
	DuckDB db;
	auto &allocator = BufferAllocator::Get(*db.instance);

	auto stats = allocator.GetUmbraStats();
	REQUIRE_FALSE(stats.enabled);
	REQUIRE_FALSE(stats.fallback_enabled);
	REQUIRE_FALSE(stats.arena_initialized);

	auto pointer = allocator.AllocateData(4096);
	FillPattern(pointer, 4096, 7);
	REQUIRE(CheckPattern(pointer, 4096, 7));
	allocator.FreeData(pointer, 4096);

	stats = allocator.GetUmbraStats();
	REQUIRE_FALSE(stats.enabled);
	REQUIRE_FALSE(stats.arena_initialized);
	REQUIRE(stats.arena_requests == 0);
	REQUIRE(stats.fallback_requests == 0);
	REQUIRE(stats.buffer_allocation_requests == 0);
	REQUIRE(stats.region_allocation_requests == 0);
}

TEST_CASE("Umbra buffer allocator serves arena allocations", "[api][umbra_buffer_allocator]") {
	constexpr idx_t ARENA_SIZE = 8 * 1024 * 1024;
	constexpr idx_t SMALL_SIZE = 1024;
	constexpr idx_t LARGE_SIZE = UMBRA_LARGE_REQUEST;

	DBConfig config;
	EnableUmbra(config, ARENA_SIZE);
	DuckDB db(nullptr, &config);

	auto &allocator = BufferAllocator::Get(*db.instance);
	auto &manager = BufferManager::GetBufferManager(*db.instance);

	auto stats = allocator.GetUmbraStats();
	REQUIRE(stats.enabled);
	REQUIRE(stats.fallback_enabled);
	REQUIRE_FALSE(stats.arena_initialized);
	REQUIRE(stats.configured_arena_memory == ARENA_SIZE);
	REQUIRE(stats.page_size == UMBRA_PAGE_SIZE);

	const auto before = manager.GetUsedMemory();

	auto small_ptr = allocator.AllocateData(SMALL_SIZE);
	REQUIRE(small_ptr != nullptr);
	FillPattern(small_ptr, SMALL_SIZE, 13);
	auto large_ptr = allocator.AllocateData(LARGE_SIZE);
	REQUIRE(large_ptr != nullptr);
	FillPattern(large_ptr, LARGE_SIZE, 29);

	REQUIRE(CheckPattern(small_ptr, SMALL_SIZE, 13));
	REQUIRE(CheckPattern(large_ptr, LARGE_SIZE, 29));
	REQUIRE(manager.GetUsedMemory() == before + SMALL_SIZE + LARGE_SIZE);

	stats = allocator.GetUmbraStats();
	REQUIRE(stats.arena_initialized);
	REQUIRE(stats.arena_size == ARENA_SIZE);
	REQUIRE(stats.arena_requests >= 2);
	REQUIRE(stats.arena_allocated_bytes == SMALL_SIZE + LARGE_SIZE);
	REQUIRE(stats.region_small_allocations >= 1);
	REQUIRE(stats.region_large_allocations >= 1);
	REQUIRE(stats.region_refills >= 1);
	REQUIRE(stats.buffer_allocation_requests >= 1);
	REQUIRE(stats.buffer_requested_bytes >= 1);
	REQUIRE(stats.buffer_returned_bytes >= 1);
	REQUIRE(stats.fallback_requests == 0);
	REQUIRE(stats.fallback_bytes == 0);

	// Free in the opposite order of allocation.
	allocator.FreeData(small_ptr, SMALL_SIZE);
	REQUIRE(manager.GetUsedMemory() == before + LARGE_SIZE);
	auto mid_stats = allocator.GetUmbraStats();
	allocator.FreeData(large_ptr, LARGE_SIZE);
	REQUIRE(manager.GetUsedMemory() == before);

	auto final_stats = allocator.GetUmbraStats();
	REQUIRE(final_stats.buffer_deallocation_requests > mid_stats.buffer_deallocation_requests);
	REQUIRE(final_stats.region_deallocation_requests > mid_stats.region_deallocation_requests);
	REQUIRE(final_stats.buffer_deallocated_bytes > mid_stats.buffer_deallocated_bytes);
	REQUIRE(final_stats.region_deallocated_bytes > mid_stats.region_deallocated_bytes);
	REQUIRE(final_stats.region_deallocation_requests >= 2);
	// Region chunks are retained until the allocator is destroyed, so the buffer-level current
	// allocation may remain non-zero after all user allocations have been freed.
	CHECK(final_stats.buffer_current_allocated_bytes > 0);
}

TEST_CASE("Umbra buffer allocator falls back on oversize and exhausted requests", "[api][umbra_buffer_allocator]") {
	constexpr idx_t TINY_ARENA = 64 * 1024;

	SECTION("Oversize request falls back") {
		DBConfig config;
		EnableUmbra(config, TINY_ARENA, true, UMBRA_PAGE_SIZE);
		DuckDB db(nullptr, &config);
		auto &allocator = BufferAllocator::Get(*db.instance);
		auto &manager = BufferManager::GetBufferManager(*db.instance);
		const auto initial_memory = manager.GetUsedMemory();

		constexpr idx_t OVERSIZE = 128 * 1024;
		auto pointer = allocator.AllocateData(OVERSIZE);
		REQUIRE(pointer != nullptr);
		FillPattern(pointer, OVERSIZE, 41);
		REQUIRE(CheckPattern(pointer, OVERSIZE, 41));
		REQUIRE(manager.GetUsedMemory() == initial_memory + OVERSIZE);

		auto stats = allocator.GetUmbraStats();
		REQUIRE(stats.enabled);
		REQUIRE(stats.arena_initialized);
		REQUIRE(stats.arena_requests >= 1);
		REQUIRE(stats.arena_allocated_bytes == 0);
		REQUIRE(stats.fallback_requests >= 1);
		REQUIRE(stats.fallback_reason_too_large >= 1);
		REQUIRE(stats.fallback_reason_exhausted == 0);
		REQUIRE(stats.fallback_bytes >= OVERSIZE);

		allocator.FreeData(pointer, OVERSIZE);
		REQUIRE(manager.GetUsedMemory() == initial_memory);
	}

	SECTION("Exhausted arena falls back") {
		DBConfig config;
		EnableUmbra(config, TINY_ARENA, true, UMBRA_PAGE_SIZE);
		DuckDB db(nullptr, &config);
		auto &allocator = BufferAllocator::Get(*db.instance);
		auto &manager = BufferManager::GetBufferManager(*db.instance);
		const auto initial_memory = manager.GetUsedMemory();

		// This consumes the single 64 KiB arena page.
		auto first = allocator.AllocateData(UMBRA_LARGE_REQUEST);
		REQUIRE(first != nullptr);
		FillPattern(first, UMBRA_LARGE_REQUEST, 43);
		auto stats = allocator.GetUmbraStats();
		REQUIRE(stats.arena_initialized);
		REQUIRE(stats.arena_allocated_bytes == UMBRA_LARGE_REQUEST);
		REQUIRE(stats.fallback_requests == 0);

		auto second = allocator.AllocateData(UMBRA_LARGE_REQUEST);
		REQUIRE(second != nullptr);
		FillPattern(second, UMBRA_LARGE_REQUEST, 47);
		stats = allocator.GetUmbraStats();
		REQUIRE(stats.arena_failures >= 1);
		REQUIRE(stats.fallback_requests >= 1);
		REQUIRE(stats.fallback_reason_exhausted >= 1);
		REQUIRE(stats.fallback_reason_too_large == 0);
		REQUIRE(stats.fallback_bytes >= UMBRA_LARGE_REQUEST);

		REQUIRE(CheckPattern(first, UMBRA_LARGE_REQUEST, 43));
		REQUIRE(CheckPattern(second, UMBRA_LARGE_REQUEST, 47));
		REQUIRE(manager.GetUsedMemory() == initial_memory + 2 * UMBRA_LARGE_REQUEST);

		allocator.FreeData(first, UMBRA_LARGE_REQUEST);
		allocator.FreeData(second, UMBRA_LARGE_REQUEST);
		REQUIRE(manager.GetUsedMemory() == initial_memory);
	}
}

TEST_CASE("Umbra buffer allocator with fallback disabled fails with OOM", "[api][umbra_buffer_allocator]") {
	constexpr idx_t TINY_ARENA = 64 * 1024;
	constexpr idx_t SMALL_SIZE = 1024;
	constexpr idx_t OVERSIZE = 128 * 1024;

	DBConfig config;
	EnableUmbra(config, TINY_ARENA, false, UMBRA_PAGE_SIZE);
	DuckDB db(nullptr, &config);
	auto &allocator = BufferAllocator::Get(*db.instance);
	auto &manager = BufferManager::GetBufferManager(*db.instance);
	const auto initial_memory = manager.GetUsedMemory();

	auto first = allocator.AllocateData(SMALL_SIZE);
	REQUIRE(first != nullptr);
	FillPattern(first, SMALL_SIZE, 53);
	REQUIRE(manager.GetUsedMemory() == initial_memory + SMALL_SIZE);

	auto stats = allocator.GetUmbraStats();
	REQUIRE(stats.enabled);
	REQUIRE_FALSE(stats.fallback_enabled);
	REQUIRE(stats.arena_initialized);
	REQUIRE(stats.fallback_requests == 0);
	REQUIRE(stats.fallback_disabled_failures == 0);

	REQUIRE_THROWS_WITH(allocator.AllocateData(OVERSIZE), Catch::Contains("bad allocation"));

	stats = allocator.GetUmbraStats();
	REQUIRE(stats.fallback_disabled_failures >= 1);
	REQUIRE(stats.fallback_requests == 0);
	REQUIRE(stats.fallback_reason_too_large == 0);
	REQUIRE(stats.fallback_reason_exhausted == 0);
	REQUIRE(stats.arena_failures >= 1);
	// Logical memory must not grow on failure and the previous allocation must remain intact.
	REQUIRE(manager.GetUsedMemory() == initial_memory + SMALL_SIZE);
	REQUIRE(CheckPattern(first, SMALL_SIZE, 53));

	allocator.FreeData(first, SMALL_SIZE);
	REQUIRE(manager.GetUsedMemory() == initial_memory);
}

TEST_CASE("Umbra buffer allocator reallocation", "[api][umbra_buffer_allocator]") {
	constexpr idx_t TINY_ARENA = 64 * 1024;

	SECTION("Arena reallocation preserves data and records statistics") {
		DBConfig config;
		EnableUmbra(config, 8 * 1024 * 1024);
		DuckDB db(nullptr, &config);
		auto &allocator = BufferAllocator::Get(*db.instance);
		auto &manager = BufferManager::GetBufferManager(*db.instance);
		const auto initial_memory = manager.GetUsedMemory();
		const auto initial_stats = allocator.GetUmbraStats();

		constexpr idx_t OLD_SIZE = 1024;
		constexpr idx_t GROW_SIZE = 4096;
		constexpr idx_t SHRINK_SIZE = 512;

		auto pointer = allocator.AllocateData(OLD_SIZE);
		REQUIRE(pointer != nullptr);
		FillPattern(pointer, OLD_SIZE, 61);
		REQUIRE(manager.GetUsedMemory() == initial_memory + OLD_SIZE);

		auto grown = allocator.ReallocateData(pointer, OLD_SIZE, GROW_SIZE);
		REQUIRE(grown != nullptr);
		REQUIRE(manager.GetUsedMemory() == initial_memory + GROW_SIZE);
		REQUIRE(CheckPattern(grown, OLD_SIZE, 61));
		FillPattern(grown, GROW_SIZE, 67);

		auto shrunk = allocator.ReallocateData(grown, GROW_SIZE, SHRINK_SIZE);
		REQUIRE(shrunk != nullptr);
		REQUIRE(manager.GetUsedMemory() == initial_memory + SHRINK_SIZE);
		REQUIRE(CheckPattern(shrunk, SHRINK_SIZE, 67));

		auto stats = allocator.GetUmbraStats();
		REQUIRE(stats.reallocations == initial_stats.reallocations + 2);
		REQUIRE(stats.reallocation_bytes_copied == initial_stats.reallocation_bytes_copied + OLD_SIZE + SHRINK_SIZE);
		REQUIRE(stats.fallback_requests == 0);
		REQUIRE(stats.fallback_reallocations == 0);

		allocator.FreeData(shrunk, SHRINK_SIZE);
		REQUIRE(manager.GetUsedMemory() == initial_memory);
	}

	SECTION("Fallback reallocation preserves data") {
		DBConfig config;
		EnableUmbra(config, TINY_ARENA, true, UMBRA_PAGE_SIZE);
		DuckDB db(nullptr, &config);
		auto &allocator = BufferAllocator::Get(*db.instance);
		auto &manager = BufferManager::GetBufferManager(*db.instance);
		const auto initial_memory = manager.GetUsedMemory();
		const auto initial_stats = allocator.GetUmbraStats();

		constexpr idx_t FIRST_SIZE = 128 * 1024;
		constexpr idx_t GROW_SIZE = 256 * 1024;
		constexpr idx_t SHRINK_SIZE = 96 * 1024;

		// Larger than max arena block => fallback allocation.
		auto pointer = allocator.AllocateData(FIRST_SIZE);
		REQUIRE(pointer != nullptr);
		REQUIRE(allocator.GetUmbraStats().fallback_requests >= 1);
		FillPattern(pointer, FIRST_SIZE, 71);

		auto grown = allocator.ReallocateData(pointer, FIRST_SIZE, GROW_SIZE);
		REQUIRE(grown != nullptr);
		REQUIRE(CheckPattern(grown, FIRST_SIZE, 71));
		FillPattern(grown, GROW_SIZE, 73);

		auto shrunk = allocator.ReallocateData(grown, GROW_SIZE, SHRINK_SIZE);
		REQUIRE(shrunk != nullptr);
		REQUIRE(CheckPattern(shrunk, SHRINK_SIZE, 73));
		REQUIRE(manager.GetUsedMemory() == initial_memory + SHRINK_SIZE);

		auto stats = allocator.GetUmbraStats();
		REQUIRE(stats.fallback_reallocations == initial_stats.fallback_reallocations + 2);
		REQUIRE(stats.reallocations == initial_stats.reallocations);

		allocator.FreeData(shrunk, SHRINK_SIZE);
		REQUIRE(manager.GetUsedMemory() == initial_memory);
	}

	SECTION("Failed arena reallocation preserves old allocation") {
		DBConfig config;
		EnableUmbra(config, TINY_ARENA, false, UMBRA_PAGE_SIZE);
		DuckDB db(nullptr, &config);
		auto &allocator = BufferAllocator::Get(*db.instance);
		auto &manager = BufferManager::GetBufferManager(*db.instance);
		const auto initial_memory = manager.GetUsedMemory();

		constexpr idx_t OLD_SIZE = 1024;
		constexpr idx_t TOO_LARGE = 128 * 1024;

		auto pointer = allocator.AllocateData(OLD_SIZE);
		REQUIRE(pointer != nullptr);
		FillPattern(pointer, OLD_SIZE, 79);
		REQUIRE(manager.GetUsedMemory() == initial_memory + OLD_SIZE);
		const auto before_stats = allocator.GetUmbraStats();

		REQUIRE_THROWS_WITH(allocator.ReallocateData(pointer, OLD_SIZE, TOO_LARGE),
		                    Catch::Contains("Failed to re-allocate block"));

		auto stats = allocator.GetUmbraStats();
		REQUIRE(stats.fallback_disabled_failures >= before_stats.fallback_disabled_failures + 1);
		REQUIRE(stats.reallocations == before_stats.reallocations);
		REQUIRE(stats.fallback_reallocations == before_stats.fallback_reallocations);
		REQUIRE(manager.GetUsedMemory() == initial_memory + OLD_SIZE);
		REQUIRE(CheckPattern(pointer, OLD_SIZE, 79));

		allocator.FreeData(pointer, OLD_SIZE);
		REQUIRE(manager.GetUsedMemory() == initial_memory);
	}
}

TEST_CASE("Umbra buffer allocator huge allocations", "[api][umbra_buffer_allocator]") {
	constexpr idx_t TINY_ARENA = 64 * 1024;
	constexpr idx_t HUGE_SIZE = 48 * 1024;
	constexpr idx_t FALLBACK_HUGE_SIZE = 128 * 1024;

	SECTION("Arena-served huge allocation") {
		DBConfig config;
		EnableUmbra(config, 8 * 1024 * 1024);
		DuckDB db(nullptr, &config);
		auto &allocator = BufferAllocator::Get(*db.instance);
		auto &manager = BufferManager::GetBufferManager(*db.instance);
		const auto initial_memory = manager.GetUsedMemory();
		const auto initial_stats = allocator.GetUmbraStats();

		auto huge = allocator.AllocateHuge(HUGE_SIZE);
		REQUIRE(huge.IsSet());
		REQUIRE(huge.GetSize() == HUGE_SIZE);
		REQUIRE_FALSE(huge.GetAllocationShard().IsValid());
		FillPattern(huge.get(), HUGE_SIZE, 83);
		REQUIRE(CheckPattern(huge.get(), HUGE_SIZE, 83));
		REQUIRE(manager.GetUsedMemory() == initial_memory + HUGE_SIZE);

		auto stats = allocator.GetUmbraStats();
		REQUIRE(stats.arena_requests >= initial_stats.arena_requests + 1);
		REQUIRE(stats.arena_allocated_bytes >= initial_stats.arena_allocated_bytes + HUGE_SIZE);
		REQUIRE(stats.fallback_requests == initial_stats.fallback_requests);

		huge.Reset();
		REQUIRE_FALSE(huge.IsSet());
		REQUIRE(manager.GetUsedMemory() == initial_memory);
	}

	SECTION("Fallback huge allocation succeeds when fallback is enabled") {
		DBConfig config;
		EnableUmbra(config, TINY_ARENA, true, UMBRA_PAGE_SIZE);
		DuckDB db(nullptr, &config);
		auto &allocator = BufferAllocator::Get(*db.instance);
		auto &manager = BufferManager::GetBufferManager(*db.instance);
		const auto initial_memory = manager.GetUsedMemory();
		const auto initial_stats = allocator.GetUmbraStats();

		auto huge = allocator.AllocateHuge(FALLBACK_HUGE_SIZE);
		REQUIRE(huge.IsSet());
		REQUIRE(huge.GetSize() == FALLBACK_HUGE_SIZE);
		FillPattern(huge.get(), FALLBACK_HUGE_SIZE, 89);
		REQUIRE(CheckPattern(huge.get(), FALLBACK_HUGE_SIZE, 89));
		REQUIRE(manager.GetUsedMemory() == initial_memory + FALLBACK_HUGE_SIZE);

		auto stats = allocator.GetUmbraStats();
		REQUIRE(stats.fallback_requests >= initial_stats.fallback_requests + 1);
		REQUIRE(stats.fallback_reason_too_large >= initial_stats.fallback_reason_too_large + 1);
		REQUIRE(stats.fallback_bytes >= FALLBACK_HUGE_SIZE);

		huge.Reset();
		REQUIRE(manager.GetUsedMemory() == initial_memory);
	}

	SECTION("Fallback disabled huge allocation throws OOM") {
		DBConfig config;
		EnableUmbra(config, TINY_ARENA, false, UMBRA_PAGE_SIZE);
		DuckDB db(nullptr, &config);
		auto &allocator = BufferAllocator::Get(*db.instance);
		auto &manager = BufferManager::GetBufferManager(*db.instance);
		const auto initial_memory = manager.GetUsedMemory();
		const auto initial_stats = allocator.GetUmbraStats();

		REQUIRE_THROWS_WITH(allocator.AllocateHuge(FALLBACK_HUGE_SIZE), Catch::Contains("Failed to allocate block"));
		auto stats = allocator.GetUmbraStats();
		REQUIRE(stats.fallback_disabled_failures >= initial_stats.fallback_disabled_failures + 1);
		REQUIRE(stats.fallback_requests == initial_stats.fallback_requests);
		REQUIRE(manager.GetUsedMemory() == initial_memory);

		// A small huge allocation still fits in the arena.
		auto ok = allocator.AllocateHuge(1024);
		REQUIRE(ok.GetSize() == 1024);
		REQUIRE_FALSE(ok.GetAllocationShard().IsValid());
		FillPattern(ok.get(), 1024, 97);
		REQUIRE(CheckPattern(ok.get(), 1024, 97));
		ok.Reset();
		REQUIRE(manager.GetUsedMemory() == initial_memory);
	}
}

TEST_CASE("Umbra buffer allocator concurrency and cross-thread frees", "[api][umbra_buffer_allocator]") {
	SECTION("Concurrent allocate, reallocate and free") {
		constexpr idx_t ARENA_SIZE = 8 * 1024 * 1024;
		constexpr idx_t THREAD_COUNT = 4;
		constexpr idx_t ITERATIONS = 50;

		DBConfig config;
		EnableUmbra(config, ARENA_SIZE, true, UMBRA_PAGE_SIZE);
		DuckDB db(nullptr, &config);
		auto &allocator = BufferAllocator::Get(*db.instance);
		auto &manager = BufferManager::GetBufferManager(*db.instance);
		const auto initial_memory = manager.GetUsedMemory();
		const auto initial_stats = allocator.GetUmbraStats();

		std::atomic<idx_t> failures {0};
		std::vector<std::thread> threads;
		for (idx_t thread_id = 0; thread_id < THREAD_COUNT; thread_id++) {
			threads.emplace_back([&, thread_id]() {
				try {
					for (idx_t iteration = 0; iteration < ITERATIONS; iteration++) {
						const idx_t small_size = 512 + ((thread_id * 131 + iteration * 17) % 2048);
						const idx_t large_size = 36 * 1024 + ((thread_id + iteration) % 8) * 1024;
						const bool start_small = ((thread_id + iteration) % 2) == 0;
						const idx_t first_size = start_small ? small_size : large_size;
						const idx_t second_size = start_small ? large_size : small_size;
						const uint8_t first_seed = static_cast<uint8_t>(thread_id * 17 + iteration);
						const uint8_t second_seed = static_cast<uint8_t>(first_seed + 91);

						auto pointer = allocator.AllocateData(first_size);
						if (!pointer) {
							failures.fetch_add(1);
							continue;
						}
						FillPattern(pointer, first_size, first_seed);
						if (!CheckPattern(pointer, first_size, first_seed)) {
							failures.fetch_add(1);
						}
						auto resized = allocator.ReallocateData(pointer, first_size, second_size);
						if (!resized) {
							failures.fetch_add(1);
							continue;
						}
						const idx_t copied = MinValue(first_size, second_size);
						if (!CheckPattern(resized, copied, first_seed)) {
							failures.fetch_add(1);
						}
						FillPattern(resized, second_size, second_seed);
						if (!CheckPattern(resized, second_size, second_seed)) {
							failures.fetch_add(1);
						}
						allocator.FreeData(resized, second_size);
					}
				} catch (...) {
					failures.fetch_add(1);
				}
			});
		}
		for (auto &thread : threads) {
			thread.join();
		}

		REQUIRE(failures.load() == 0);
		REQUIRE(manager.GetUsedMemory() == initial_memory);

		const idx_t expected_requests = THREAD_COUNT * ITERATIONS * 2;
		const idx_t expected_reallocations = THREAD_COUNT * ITERATIONS;
		auto stats = allocator.GetUmbraStats();
		REQUIRE(stats.arena_requests >= initial_stats.arena_requests + expected_requests);
		REQUIRE(stats.arena_allocated_bytes > initial_stats.arena_allocated_bytes);
		REQUIRE(stats.reallocations + stats.fallback_reallocations >=
		        initial_stats.reallocations + initial_stats.fallback_reallocations + expected_reallocations);
		REQUIRE(stats.reallocation_bytes_copied > initial_stats.reallocation_bytes_copied);
		REQUIRE(stats.region_deallocation_requests > initial_stats.region_deallocation_requests);
	}

	SECTION("Cross-thread free") {
		constexpr idx_t ARENA_SIZE = 8 * 1024 * 1024;
		constexpr idx_t ALLOCATION_COUNT = 64;
		constexpr idx_t THREAD_COUNT = 4;

		DBConfig config;
		EnableUmbra(config, ARENA_SIZE, true, UMBRA_PAGE_SIZE);
		DuckDB db(nullptr, &config);
		auto &allocator = BufferAllocator::Get(*db.instance);
		auto &manager = BufferManager::GetBufferManager(*db.instance);
		const auto initial_memory = manager.GetUsedMemory();

		std::vector<data_ptr_t> pointers(ALLOCATION_COUNT);
		std::vector<idx_t> sizes(ALLOCATION_COUNT);
		idx_t total_size = 0;
		for (idx_t i = 0; i < ALLOCATION_COUNT; i++) {
			sizes[i] = (i % 3 == 0) ? UMBRA_LARGE_REQUEST : ((i % 3 == 1) ? 1024 : 16384);
			pointers[i] = allocator.AllocateData(sizes[i]);
			REQUIRE(pointers[i] != nullptr);
			FillPattern(pointers[i], sizes[i], static_cast<uint8_t>(i));
			total_size += sizes[i];
		}
		REQUIRE(manager.GetUsedMemory() == initial_memory + total_size);
		const auto before_free_stats = allocator.GetUmbraStats();

		std::atomic<idx_t> failures {0};
		std::vector<std::thread> threads;
		for (idx_t thread_id = 0; thread_id < THREAD_COUNT; thread_id++) {
			threads.emplace_back([&, thread_id]() {
				try {
					for (idx_t i = thread_id; i < ALLOCATION_COUNT; i += THREAD_COUNT) {
						if (!CheckPattern(pointers[i], sizes[i], static_cast<uint8_t>(i))) {
							failures.fetch_add(1);
						}
						allocator.FreeData(pointers[i], sizes[i]);
					}
				} catch (...) {
					failures.fetch_add(1);
				}
			});
		}
		for (auto &thread : threads) {
			thread.join();
		}

		REQUIRE(failures.load() == 0);
		REQUIRE(manager.GetUsedMemory() == initial_memory);
		auto stats = allocator.GetUmbraStats();
		REQUIRE(stats.region_deallocation_requests >=
		        before_free_stats.region_deallocation_requests + ALLOCATION_COUNT);
		REQUIRE(stats.buffer_deallocation_requests > before_free_stats.buffer_deallocation_requests);
	}
}

TEST_CASE("Umbra buffer allocator SQL smoke test", "[api][umbra_buffer_allocator]") {
	DBConfig config;
	EnableUmbra(config, 8 * 1024 * 1024, true, UMBRA_PAGE_SIZE);
	DuckDB db(nullptr, &config);
	Connection con(db);
	auto &allocator = BufferAllocator::Get(*db.instance);
	REQUIRE(allocator.GetUmbraStats().enabled);

	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t AS SELECT i, i * 2 AS j, 'val_' || (i % 10) AS s "
	                          "FROM range(100000) tbl(i)"));

	auto result = con.Query("SELECT CAST(sum(i) AS BIGINT), count(*) FROM range(100000) tbl(i)");
	REQUIRE_NO_FAIL(*result);
	REQUIRE(CHECK_COLUMN(result, 0, {Value::BIGINT(4999950000LL)}));
	REQUIRE(CHECK_COLUMN(result, 1, {Value::BIGINT(100000)}));

	result = con.Query("SELECT count(DISTINCT s), count(*) FROM t");
	REQUIRE_NO_FAIL(*result);
	REQUIRE(CHECK_COLUMN(result, 0, {Value::BIGINT(10)}));
	REQUIRE(CHECK_COLUMN(result, 1, {Value::BIGINT(100000)}));

	result = con.Query("SELECT count(*) FROM (SELECT s FROM t GROUP BY s HAVING count(*) <> 10000) sub");
	REQUIRE_NO_FAIL(*result);
	REQUIRE(CHECK_COLUMN(result, 0, {Value::BIGINT(0)}));

	result = con.Query("SELECT CAST(sum(j) AS BIGINT) FROM t");
	REQUIRE_NO_FAIL(*result);
	REQUIRE(CHECK_COLUMN(result, 0, {Value::BIGINT(9999900000LL)}));

	result = con.Query("SELECT i FROM t ORDER BY i DESC LIMIT 3");
	REQUIRE_NO_FAIL(*result);
	REQUIRE(CHECK_COLUMN(result, 0, {Value::BIGINT(99999), Value::BIGINT(99998), Value::BIGINT(99997)}));

	result = con.Query("SELECT i, CAST(sum(i) OVER (ORDER BY i ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) "
	                   "AS BIGINT) FROM range(5) tbl(i)");
	REQUIRE_NO_FAIL(*result);
	REQUIRE(CHECK_COLUMN(result, 0,
	                     {Value::BIGINT(0), Value::BIGINT(1), Value::BIGINT(2), Value::BIGINT(3), Value::BIGINT(4)}));
	REQUIRE(CHECK_COLUMN(result, 1,
	                     {Value::BIGINT(0), Value::BIGINT(1), Value::BIGINT(3), Value::BIGINT(6), Value::BIGINT(10)}));

	result = con.Query("SELECT count(*) FROM range(1000) a(i) JOIN range(1000) b(j) ON a.i = b.j");
	REQUIRE_NO_FAIL(*result);
	REQUIRE(CHECK_COLUMN(result, 0, {Value::BIGINT(1000)}));

	result = con.Query("SELECT a.i FROM t a JOIN (SELECT i FROM t WHERE i < 10) b ON a.i = b.i ORDER BY a.i");
	REQUIRE_NO_FAIL(*result);
	REQUIRE(CHECK_COLUMN(result, 0,
	                     {Value::BIGINT(0), Value::BIGINT(1), Value::BIGINT(2), Value::BIGINT(3), Value::BIGINT(4),
	                      Value::BIGINT(5), Value::BIGINT(6), Value::BIGINT(7), Value::BIGINT(8), Value::BIGINT(9)}));
}

TEST_CASE("Umbra buffer allocator uses sharded arena for large configurations", "[api][umbra_buffer_allocator]") {
	constexpr idx_t ARENA_SIZE = 256 * 1024 * 1024;
	constexpr idx_t THREADS = 4;
	constexpr idx_t ITERATIONS = 32;

	DBConfig config;
	EnableUmbra(config, ARENA_SIZE, true, UMBRA_PAGE_SIZE);
	DuckDB db(nullptr, &config);
	auto &allocator = BufferAllocator::Get(*db.instance);

	struct Allocation {
		data_ptr_t pointer;
		idx_t size;
		uint8_t seed;
	};
	std::vector<Allocation> per_thread[THREADS];
	std::atomic<bool> failed {false};
	std::vector<std::thread> workers;
	for (idx_t tid = 0; tid < THREADS; tid++) {
		workers.emplace_back([&, tid]() {
			for (idx_t i = 0; i < ITERATIONS; i++) {
				const idx_t sizes[] = {1024, 40 * 1024, 200 * 1024, 512 * 1024};
				const idx_t size = sizes[(tid + i) % 4];
				auto pointer = allocator.AllocateData(size);
				if (!pointer) {
					failed.store(true);
					return;
				}
				const uint8_t seed = static_cast<uint8_t>(tid * 17 + i);
				FillPattern(pointer, size, seed);
				per_thread[tid].push_back(Allocation {pointer, size, seed});
			}
		});
	}
	for (auto &worker : workers) {
		worker.join();
	}
	REQUIRE_FALSE(failed.load());

	// Free cross-thread to exercise pointer-range dispatch in the sharded buffer.
	std::vector<std::thread> freers;
	for (idx_t tid = 0; tid < THREADS; tid++) {
		freers.emplace_back([&, tid]() {
			const idx_t other = (tid + 1) % THREADS;
			for (const auto &allocation : per_thread[other]) {
				if (!CheckPattern(allocation.pointer, allocation.size, allocation.seed)) {
					failed.store(true);
				}
				allocator.FreeData(allocation.pointer, allocation.size);
			}
		});
	}
	for (auto &freer : freers) {
		freer.join();
	}
	REQUIRE_FALSE(failed.load());

	auto stats = allocator.GetUmbraStats();
	REQUIRE(stats.arena_initialized);
	REQUIRE(stats.arena_size == ARENA_SIZE);
	REQUIRE(stats.arena_requests >= THREADS * ITERATIONS);
	REQUIRE(stats.fallback_requests == 0);
	REQUIRE(stats.region_large_allocations > 0);
	REQUIRE(stats.buffer_allocation_requests > 0);
	REQUIRE(stats.buffer_current_allocated_bytes < ARENA_SIZE);
}
