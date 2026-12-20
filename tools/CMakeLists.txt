if(NOT SUN AND BUILD_SHELL)
  add_subdirectory(shell)
endif()

if(BUILD_SHELL)
  add_executable(plan_serializer utils/plan_serializer.cpp)
  if(TARGET duckdb AND NOT WIN32)
    target_link_libraries(plan_serializer duckdb ${DUCKDB_EXTRA_LINK_FLAGS})
  else()
    target_link_libraries(plan_serializer duckdb_static
                          ${DUCKDB_EXTRA_LINK_FLAGS})
    link_extension_libraries(plan_serializer "")
  endif()

  add_executable(
    umbra_buffer_allocator_bench
    umbra_buffer_allocator/umbra_buffer_allocator_bench.cpp)
  if(TARGET duckdb AND NOT WIN32)
    target_link_libraries(umbra_buffer_allocator_bench duckdb
                          ${DUCKDB_EXTRA_LINK_FLAGS})
  else()
    target_link_libraries(umbra_buffer_allocator_bench duckdb_static
                          ${DUCKDB_EXTRA_LINK_FLAGS})
    link_extension_libraries(umbra_buffer_allocator_bench "")
  endif()
endif()

add_subdirectory(cpp)
