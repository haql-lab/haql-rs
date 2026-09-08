set(TEST_SOURCES
  test_tensor.cpp
  test_autograd.cpp
  test_pinn.cpp
  test_rag.cpp
  test_license.cpp
  test_honesty.cpp
  test_threephase.cpp
  test_router.cpp
  test_ai_response.cpp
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
