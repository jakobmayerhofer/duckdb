cmake_minimum_required(VERSION 3.16)
project(umbra_allocator LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(
  umbra_allocator STATIC
  src/fibonacci.cpp
  src/memory_source.cpp
  src/memory_buffer.cpp
  src/sharded_memory_buffer.cpp
  src/memory_region.cpp)
target_include_directories(
  umbra_allocator PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(umbra_allocator PUBLIC Threads::Threads)
if(NOT MSVC)
  target_compile_options(umbra_allocator PRIVATE -Wall -Wextra)
endif()

enable_testing()

add_executable(
  umbra_allocator_tests
  tests/test_main.cpp
  tests/test_fibonacci.cpp
  tests/test_memory_buffer.cpp
  tests/test_sharded_memory_buffer.cpp
  tests/test_memory_region.cpp)
target_link_libraries(umbra_allocator_tests PRIVATE umbra_allocator
                                                   Threads::Threads)
target_include_directories(umbra_allocator_tests
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
if(NOT MSVC)
  target_compile_options(umbra_allocator_tests PRIVATE -Wall -Wextra)
endif()
add_test(NAME umbra_allocator_tests COMMAND umbra_allocator_tests)

add_executable(umbra_allocator_microbench
               tests/umbra_allocator_microbench.cpp)
target_link_libraries(umbra_allocator_microbench PRIVATE umbra_allocator
                                                          Threads::Threads)
