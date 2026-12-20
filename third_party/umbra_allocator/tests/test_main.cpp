#include "test_support.hpp"

#include <cstdio>
#include <cstring>

void run_fibonacci_tests();
void run_memory_buffer_tests();
void run_sharded_memory_buffer_tests();
void run_memory_region_tests();

int main(int argc, char **argv) {
	auto selected = [&](const char *name) {
		if (argc <= 1) {
			return true;
		}
		for (int i = 1; i < argc; ++i) {
			if (std::strstr(name, argv[i]) != nullptr) {
				return true;
			}
		}
		return false;
	};

	if (selected("fibonacci")) {
		std::printf("== fibonacci ==\n");
		run_fibonacci_tests();
	}
	if (selected("memory_buffer")) {
		std::printf("== memory_buffer ==\n");
		run_memory_buffer_tests();
	}
	if (selected("sharded_memory_buffer")) {
		std::printf("== sharded_memory_buffer ==\n");
		run_sharded_memory_buffer_tests();
	}
	if (selected("memory_region")) {
		std::printf("== memory_region ==\n");
		run_memory_region_tests();
	}

	std::printf("\n%d checks, %d failures\n", umbra_allocator_test::checks, umbra_allocator_test::failures);
	return umbra_allocator_test::failures == 0 ? 0 : 1;
}
