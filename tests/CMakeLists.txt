set(TEST_SOURCES
  test_tensor.cpp
  test_autograd.cpp
  test_pinn.cpp
  test_rag.cpp
  test_license.cpp
  test_honesty.cpp
  test_threephase.cpp
  test_history_data.cpp
  test_data_loss.cpp
  test_router.cpp
  test_ai_response.cpp
  test_agent.cpp
  test_command_defaults.cpp
  test_markdown.cpp
)

foreach(TEST_FILE ${TEST_SOURCES})
  get_filename_component(TEST_NAME ${TEST_FILE} NAME_WE)
  add_executable(${TEST_NAME} ${TEST_FILE})
  target_include_directories(${TEST_NAME} PRIVATE
    ${CMAKE_SOURCE_DIR}/include
  )
  target_link_libraries(${TEST_NAME} PRIVATE haql_core m)
  add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
endforeach()

# ── haql-schema tests — isolated, no haql_core linkage (proves one-way dependency) ──
add_executable(test_schema test_schema.cpp)
target_include_directories(test_schema PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(test_schema PRIVATE haql_schema m)
add_test(NAME test_schema COMMAND test_schema)

# ── eclipse integration (haql-rs run --from-eclipse) ──
add_executable(test_eclipse_integration test_eclipse_integration.cpp)
target_include_directories(test_eclipse_integration PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(test_eclipse_integration PRIVATE m)
add_test(NAME test_eclipse_integration COMMAND test_eclipse_integration)
