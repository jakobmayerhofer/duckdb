//===----------------------------------------------------------------------===//
//                         Umbra Fibonacci Numbers (ported)
//
// Ported from umbra-students/infra/util/Fibonacci.hpp for the Scope 1 MVP.
// Keep this library free of DuckDB dependencies.
//===----------------------------------------------------------------------===//

#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace umbra_allocator {

class Fibonacci {
public:
	static constexpr int numberCount = 92;

	//! Fibonacci numbers F_0 = 1, F_1 = 2, F_2 = 3, F_3 = 5, ...
	static const std::array<uint64_t, numberCount> numbers;

	//! Smallest index whose Fibonacci number is >= n (same behavior as lower_bound on numbers).
	static int computeFibonacciIndex(std::size_t n) {
		assert(n);
		assert(n <= numbers.back());
		int low = 0;
		int high = numberCount - 1;
		while (low < high) {
			const int mid = low + (high - low) / 2;
			if (numbers[static_cast<std::size_t>(mid)] < n) {
				low = mid + 1;
			} else {
				high = mid;
			}
		}
		return low;
	}
};

} // namespace umbra_allocator
