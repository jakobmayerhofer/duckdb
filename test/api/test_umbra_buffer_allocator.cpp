#include "catch.hpp"
#include "test_helpers.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/storage/buffer_manager.hpp"
#include "duckdb/storage/umbra_buffer_allocator.hpp"

#include <atomic>
#include <thread>

using namespace duckdb;

namespace {

void EnableUmbra(DBConfig &config, idx_t arena_bytes) {
	config.options.enable_umbra_buffer_allocator = true;
	config.options.umbra_buffer_allocator_memory = arena_bytes;
	config.options.enable_umbra_buffer_allocator_tracking = true;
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

TEST_CASE("Umbra allocator disabled by default", "[api][umbra_buffer_allocator]") {
	DuckDB db;
	auto &allocator = BufferAllocator::Get(*db.instance);
	auto stats = allocator.GetUmbraStats();
	REQUIRE_FALSE(stats.enabled);
	REQUIRE_FALSE(stats.arena_initialized);

	auto pointer = allocator.AllocateData(4096);
	REQUIRE(pointer != nullptr);
	FillPattern(pointer, 4096, 7);
	REQUIRE(CheckPattern(pointer, 4096, 7));
	allocator.FreeData(pointer, 4096);

	stats = allocator.GetUmbraStats();
	REQUIRE_FALSE(stats.enabled);
	REQUIRE(stats.arena_requests == 0);
}

TEST_CASE("Umbra query regions serve query allocations", "[api][umbra_buffer_allocator]") {
	constexpr idx_t ARENA_SIZE = 32 * 1024 * 1024;
	DBConfig config;
	EnableUmbra(config, ARENA_SIZE);
	DuckDB db(nullptr, &config);
	Connection con(db);

	auto result = con.Query("SELECT i, count(*) FROM range(50000) t(i) GROUP BY i");
	REQUIRE(result);
	REQUIRE_FALSE(result->HasError());

	auto stats = BufferAllocator::Get(*db.instance).GetUmbraStats();
	REQUIRE(stats.enabled);
	REQUIRE(stats.arena_initialized);
	REQUIRE(stats.configured_arena_memory == ARENA_SIZE);
	REQUIRE(stats.page_size == 64 * 1024);
	REQUIRE(stats.arena_size == ARENA_SIZE);
	REQUIRE(stats.query_regions_created == 1);
	REQUIRE(stats.query_regions_retired == 0);
	REQUIRE(stats.arena_requests > 0);
	REQUIRE(stats.budget_charged_bytes > 0);
	REQUIRE(stats.budget_charged_bytes <= stats.arena_size);
	REQUIRE(stats.buffer_allocation_requests > 0);

	const auto charged_after_first = stats.budget_charged_bytes;
	result = con.Query("SELECT i, count(*) FROM range(50000) t(i) GROUP BY i");
	REQUIRE(result);
	REQUIRE_FALSE(result->HasError());
	stats = BufferAllocator::Get(*db.instance).GetUmbraStats();
	REQUIRE(stats.budget_charged_bytes >= charged_after_first);
	REQUIRE(stats.budget_charged_bytes <= stats.arena_size);
	REQUIRE(stats.query_regions_created == 1);
}

TEST_CASE("Umbra memory region persists for the connection lifetime", "[api][umbra_buffer_allocator]") {
	constexpr idx_t ARENA_SIZE = 32 * 1024 * 1024;
	DBConfig config;
	EnableUmbra(config, ARENA_SIZE);
	DuckDB db(nullptr, &config);
	idx_t requests_after_first = 0;
	{
		Connection con(db);
		auto result = con.Query("SELECT i, count(*) FROM range(20000) t(i) GROUP BY i");
		REQUIRE(result);
		REQUIRE_FALSE(result->HasError());
		auto stats = BufferAllocator::Get(*db.instance).GetUmbraStats();
		REQUIRE(stats.query_regions_created == 1);
		REQUIRE(stats.query_regions_retired == 0);
		REQUIRE(stats.region_allocation_requests > 0);
		requests_after_first = stats.arena_requests;
		REQUIRE(requests_after_first > 0);

		result = con.Query("SELECT i, count(*) FROM range(20000) t(i) GROUP BY i");
		REQUIRE(result);
		REQUIRE_FALSE(result->HasError());
		stats = BufferAllocator::Get(*db.instance).GetUmbraStats();
		REQUIRE(stats.query_regions_created == 1);
		REQUIRE(stats.query_regions_retired == 0);
		REQUIRE(stats.arena_requests > requests_after_first);
		REQUIRE(stats.region_allocation_requests > 0);
	}
	auto stats = BufferAllocator::Get(*db.instance).GetUmbraStats();
	REQUIRE(stats.query_regions_created == 1);
	REQUIRE(stats.query_regions_retired == 1);
}

TEST_CASE("Umbra arena is strictly bounded and errors on exhaustion", "[api][umbra_buffer_allocator]") {
	constexpr idx_t ARENA_SIZE = 128 * 1024;
	DBConfig config;
	EnableUmbra(config, ARENA_SIZE);
	DuckDB db(nullptr, &config);
	Connection con(db);

	auto result = con.Query("SELECT i, count(*) FROM range(200000) t(i) GROUP BY i");
	REQUIRE(result);
	REQUIRE(result->HasError());

	auto stats = BufferAllocator::Get(*db.instance).GetUmbraStats();
	REQUIRE(stats.enabled);
	REQUIRE(stats.arena_failures > 0);
	REQUIRE(stats.query_regions_created >= 1);
}

TEST_CASE("Umbra lazy budget charges committed pages once", "[api][umbra_buffer_allocator]") {
	DBConfig config;
	config.options.enable_umbra_buffer_allocator = true;
	config.options.umbra_buffer_allocator_memory = 0;
	config.options.umbra_buffer_allocator_memory_percent = 40.0;
	config.options.enable_umbra_buffer_allocator_tracking = true;
	config.options.maximum_memory = 64 * 1024 * 1024;
	DuckDB db(nullptr, &config);
	Connection con(db);

	auto result = con.Query("SELECT i, count(*) FROM range(10000) t(i) GROUP BY i");
	REQUIRE(result);
	REQUIRE_FALSE(result->HasError());
	auto stats = BufferAllocator::Get(*db.instance).GetUmbraStats();
	REQUIRE(stats.enabled);
	const auto expected_configured = static_cast<idx_t>(64 * 1024 * 1024 * 0.4);
	REQUIRE(stats.configured_arena_memory == expected_configured);
	REQUIRE(stats.arena_size >= expected_configured);
	REQUIRE(stats.arena_size <= expected_configured + 64 * 1024);
	REQUIRE(stats.budget_charged_bytes > 0);
	const auto charged = stats.budget_charged_bytes;

	result = con.Query("SELECT i, count(*) FROM range(10000) t(i) GROUP BY i");
	REQUIRE(result);
	REQUIRE_FALSE(result->HasError());
	stats = BufferAllocator::Get(*db.instance).GetUmbraStats();
	REQUIRE(stats.budget_charged_bytes >= charged);
	REQUIRE(stats.budget_charged_bytes <= stats.arena_size);
}

TEST_CASE("Umbra works with prepared statements and multiple connections", "[api][umbra_buffer_allocator]") {
	constexpr idx_t ARENA_SIZE = 32 * 1024 * 1024;
	DBConfig config;
	EnableUmbra(config, ARENA_SIZE);
	DuckDB db(nullptr, &config);

	Connection con1(db);
	Connection con2(db);
	auto prepared = con1.Prepare("SELECT i, count(*) FROM range(20000) t(i) WHERE i >= ? GROUP BY i");
	REQUIRE(prepared);
	REQUIRE(!prepared->HasError());
	auto result = prepared->Execute(0);
	REQUIRE(result);
	REQUIRE_FALSE(result->HasError());

	result = con2.Query("SELECT i, count(*) FROM range(20000) t(i) GROUP BY i");
	REQUIRE(result);
	REQUIRE_FALSE(result->HasError());

	std::atomic<bool> ok {true};
	std::thread worker([&]() {
		Connection thread_con(db);
		auto thread_result = thread_con.Query("SELECT i, count(*) FROM range(20000) t(i) GROUP BY i");
		if (!thread_result || thread_result->HasError()) {
			ok.store(false);
		}
	});
	worker.join();
	REQUIRE(ok.load());

	auto stats = BufferAllocator::Get(*db.instance).GetUmbraStats();
	REQUIRE(stats.query_regions_created >= 3);
	REQUIRE(stats.arena_requests > 0);
}

TEST_CASE("Umbra context allocator outside a query uses the normal allocator", "[api][umbra_buffer_allocator]") {
	constexpr idx_t ARENA_SIZE = 16 * 1024 * 1024;
	DBConfig config;
	EnableUmbra(config, ARENA_SIZE);
	DuckDB db(nullptr, &config);
	Connection con(db);

	auto &allocator = Allocator::Get(*con.context);
	auto pointer = allocator.AllocateData(4096);
	REQUIRE(pointer != nullptr);
	FillPattern(pointer, 4096, 11);
	REQUIRE(CheckPattern(pointer, 4096, 11));
	allocator.FreeData(pointer, 4096);

	auto stats = BufferAllocator::Get(*db.instance).GetUmbraStats();
	REQUIRE(stats.query_regions_created == 0);
}
