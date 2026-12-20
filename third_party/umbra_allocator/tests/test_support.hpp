// Minimal assert-based test support for standalone umbra_allocator tests.
#pragma once

#include <cstdio>
#include <exception>
#include <string>

namespace umbra_allocator_test {

inline int failures = 0;
inline int checks = 0;

struct TestFailure : std::exception {};

inline void report_failure(const char *file, int line, const char *expr, const char *detail = "") {
	++failures;
	std::fprintf(stderr, "FAIL %s:%d: %s", file, line, expr);
	if (detail && detail[0]) {
		std::fprintf(stderr, " (%s)", detail);
	}
	std::fprintf(stderr, "\n");
}

inline void check_impl(bool ok, bool fatal, const char *file, int line, const char *expr) {
	++checks;
	if (!ok) {
		report_failure(file, line, expr);
		if (fatal) {
			throw TestFailure();
		}
	}
}

template <class F>
inline void run_case(const char *name, F &&fn) {
	const int before = failures;
	try {
		fn();
	} catch (const TestFailure &) {
		// Already reported.
	} catch (const std::exception &ex) {
		++failures;
		std::fprintf(stderr, "FAIL %s: unexpected exception: %s\n", name, ex.what());
	}
	if (failures == before) {
		std::printf("  ok: %s\n", name);
	} else {
		std::printf("  FAILED: %s\n", name);
	}
}

} // namespace umbra_allocator_test

#define CHECK(expr)   ::umbra_allocator_test::check_impl(static_cast<bool>(expr), false, __FILE__, __LINE__, #expr)
#define REQUIRE(expr) ::umbra_allocator_test::check_impl(static_cast<bool>(expr), true, __FILE__, __LINE__, #expr)
#define CHECK_EQ(actual, expected)                                                                                     \
	do {                                                                                                               \
		const auto _actual = (actual);                                                                                 \
		const auto _expected = (expected);                                                                             \
		::umbra_allocator_test::check_impl(_actual == _expected, false, __FILE__, __LINE__, #actual " == " #expected); \
	} while (false)
#define REQUIRE_EQ(actual, expected)                                                                                   \
	do {                                                                                                               \
		const auto _actual = (actual);                                                                                 \
		const auto _expected = (expected);                                                                             \
		::umbra_allocator_test::check_impl(_actual == _expected, true, __FILE__, __LINE__, #actual " == " #expected);  \
	} while (false)
