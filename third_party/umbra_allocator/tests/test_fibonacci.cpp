// Tests for the ported Fibonacci number table and index lookup.

#include "test_support.hpp"

#include "umbra_allocator/fibonacci.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

using namespace umbra_allocator;
using namespace umbra_allocator_test;

void run_fibonacci_tests() {
	run_case("fibonacci.table_values", [] {
		REQUIRE_EQ(Fibonacci::numberCount, 92);
		REQUIRE_EQ(Fibonacci::numbers.size(), static_cast<std::size_t>(92));
		CHECK_EQ(Fibonacci::numbers[0], uint64_t {1});
		CHECK_EQ(Fibonacci::numbers[1], uint64_t {2});
		CHECK_EQ(Fibonacci::numbers[2], uint64_t {3});
		CHECK_EQ(Fibonacci::numbers[3], uint64_t {5});
		CHECK_EQ(Fibonacci::numbers[10], uint64_t {144});
		CHECK_EQ(Fibonacci::numbers[20], uint64_t {17711});
		CHECK_EQ(Fibonacci::numbers[50], uint64_t {32951280099ull});
		CHECK_EQ(Fibonacci::numbers[90], uint64_t {7540113804746346429ull});
		CHECK_EQ(Fibonacci::numbers.back(), uint64_t {12200160415121876738ull});

		for (int i = 2; i < Fibonacci::numberCount; ++i) {
			REQUIRE_EQ(Fibonacci::numbers[static_cast<std::size_t>(i)],
			           Fibonacci::numbers[static_cast<std::size_t>(i - 1)] +
			               Fibonacci::numbers[static_cast<std::size_t>(i - 2)]);
		}
		for (int i = 1; i < Fibonacci::numberCount; ++i) {
			REQUIRE(Fibonacci::numbers[static_cast<std::size_t>(i)] >
			        Fibonacci::numbers[static_cast<std::size_t>(i - 1)]);
		}
	});

	run_case("fibonacci.compute_index_exact_boundaries", [] {
		for (int i = 0; i < Fibonacci::numberCount; ++i) {
			REQUIRE_EQ(Fibonacci::computeFibonacciIndex(
			               static_cast<std::size_t>(Fibonacci::numbers[static_cast<std::size_t>(i)])),
			           i);
		}

		// One above each Fibonacci number maps to the next class.
		for (int i = 0; i + 1 < Fibonacci::numberCount; ++i) {
			const std::size_t value = static_cast<std::size_t>(Fibonacci::numbers[static_cast<std::size_t>(i)]) + 1;
			REQUIRE_EQ(Fibonacci::computeFibonacciIndex(value), i + 1);
		}
		// One below each Fibonacci number stays in its class (or the previous one for 1 and
		// 2, where the gap to the previous Fibonacci number is a single page).
		for (int i = 1; i < Fibonacci::numberCount; ++i) {
			const std::size_t value = static_cast<std::size_t>(Fibonacci::numbers[static_cast<std::size_t>(i)]) - 1;
			const int expected = (i <= 2) ? (i - 1) : i;
			REQUIRE_EQ(Fibonacci::computeFibonacciIndex(value), expected);
		}
		CHECK_EQ(Fibonacci::computeFibonacciIndex(1), 0);
		CHECK_EQ(Fibonacci::computeFibonacciIndex(4), 3);
		CHECK_EQ(Fibonacci::computeFibonacciIndex(Fibonacci::numbers.back()), 91);
	});

	run_case("fibonacci.compute_index_matches_lower_bound", [] {
		const auto begin = Fibonacci::numbers.begin();
		const auto end = Fibonacci::numbers.end();
		for (std::size_t n = 1; n <= 20000; ++n) {
			const int expected = static_cast<int>(std::lower_bound(begin, end, static_cast<uint64_t>(n)) - begin);
			const int actual = Fibonacci::computeFibonacciIndex(n);
			REQUIRE_EQ(actual, expected);
		}
		// Sample large values around the upper end of the table.
		const std::vector<uint64_t> samples = {
		    Fibonacci::numbers[80] - 1, Fibonacci::numbers[80], Fibonacci::numbers[80] + 1,
		    Fibonacci::numbers[89] - 1, Fibonacci::numbers[89], Fibonacci::numbers[89] + 1,
		    Fibonacci::numbers[90] - 1, Fibonacci::numbers[90], Fibonacci::numbers[90] + 1,
		    Fibonacci::numbers[91] - 1, Fibonacci::numbers[91],
		};
		for (uint64_t n : samples) {
			const int expected = static_cast<int>(std::lower_bound(begin, end, n) - begin);
			REQUIRE_EQ(Fibonacci::computeFibonacciIndex(static_cast<std::size_t>(n)), expected);
		}
	});
}
