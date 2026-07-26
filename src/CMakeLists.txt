set(HAQL_SOURCES
  core/tensor.cpp
  core/math.cpp
  autograd/autograd.cpp
  nn/layer.cpp
  nn/activation.cpp
  nn/loss.cpp
  optim/adam.cpp
  pinn/pinn.cpp
  pinn/collocation.cpp
  pinn/reservoir.cpp
  pinn/pvt.cpp
  pinn/twophase.cpp
  pinn/pinn2p.cpp
  pinn/reservoir3d.cpp
  pinn/pinn3d.cpp
  eos/eos.cpp
  io/csv.cpp
  io/config.cpp
  cli/cli.cpp
  cli/terminal.cpp
  cli/run.cpp
  cli/predict.cpp
  cli/validate.cpp
  cli/status.cpp
)

set(HAQL_HEADERS
  ${CMAKE_SOURCE_DIR}/include/haql/haql.h
  ${CMAKE_SOURCE_DIR}/include/haql/core/types.h
  ${CMAKE_SOURCE_DIR}/include/haql/core/tensor.h
  ${CMAKE_SOURCE_DIR}/include/haql/core/math.h
  ${CMAKE_SOURCE_DIR}/include/haql/autograd/autograd.h
  ${CMAKE_SOURCE_DIR}/include/haql/eos/eos.h
  ${CMAKE_SOURCE_DIR}/include/haql/nn/layer.h
  ${CMAKE_SOURCE_DIR}/include/haql/nn/activation.h
  ${CMAKE_SOURCE_DIR}/include/haql/nn/loss.h
  ${CMAKE_SOURCE_DIR}/include/haql/optim/adam.h
  ${CMAKE_SOURCE_DIR}/include/haql/pinn/pinn.h
  ${CMAKE_SOURCE_DIR}/include/haql/pinn/collocation.h
  ${CMAKE_SOURCE_DIR}/include/haql/pinn/pinn3d.h
  ${CMAKE_SOURCE_DIR}/include/haql/pinn/pvt.h
  ${CMAKE_SOURCE_DIR}/include/haql/pinn/reservoir.h
  ${CMAKE_SOURCE_DIR}/include/haql/pinn/reservoir3d.h
  ${CMAKE_SOURCE_DIR}/include/haql/io/csv.h
  ${CMAKE_SOURCE_DIR}/include/haql/io/config.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/cli.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/terminal.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/run.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/predict.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/validate.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/status.h
)

# ── Core library ──────────────────────────────────────────────────────────
add_library(haql_core STATIC ${HAQL_SOURCES} ${HAQL_HEADERS})
target_include_directories(haql_core PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_compile_features(haql_core PUBLIC cxx_std_20)
target_link_libraries(haql_core PUBLIC m)

if(MSVC)
  target_compile_options(haql_core PRIVATE /W4 /WX)
else()
  target_compile_options(haql_core PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

# ── Main CLI ──────────────────────────────────────────────────────────────
add_executable(haql main.cpp)
set_target_properties(haql PROPERTIES OUTPUT_NAME haql-rs)
target_link_libraries(haql PRIVATE haql_core)
install(TARGETS haql DESTINATION bin RENAME haql-rs)

# ── Interactive test interface ────────────────────────────────────────────
add_executable(test_haql ../tools/test_interface.cpp)
target_link_libraries(test_haql PRIVATE haql_core)

# ── PINN vs FDM benchmark ────────────────────────────────────────────────
add_executable(benchmark_fdm ../tools/benchmark_fdm.cpp)
target_link_libraries(benchmark_fdm PRIVATE haql_core)

# ── Heterogeneous permeability benchmark ────────────────────────────────
add_executable(benchmark_hetero ../tools/benchmark_hetero.cpp)
target_link_libraries(benchmark_hetero PRIVATE haql_core)

# ── Multi-well interference benchmark ──────────────────────────────────
add_executable(benchmark_multiwell ../tools/benchmark_multiwell.cpp)
target_link_libraries(benchmark_multiwell PRIVATE haql_core)

# ── SPE-1 comparative solution benchmark ──────────────────────────────
add_executable(benchmark_spe1 ../tools/benchmark_spe1.cpp)
target_link_libraries(benchmark_spe1 PRIVATE haql_core)

# ── SPE-1 two-phase benchmark ──────────────────────────────────────
add_executable(benchmark_spe1_2p ../tools/benchmark_spe1_2p.cpp)
target_link_libraries(benchmark_spe1_2p PRIVATE haql_core)

# ── Two-phase FDM reference solver ────────────────────────────────
add_executable(benchmark_fdm_2p ../tools/benchmark_fdm_2p.cpp)
target_link_libraries(benchmark_fdm_2p PRIVATE haql_core)

# ── Adaptive collocation (RAR) benchmark ──────────────────────────
add_executable(benchmark_adaptive ../tools/benchmark_adaptive.cpp)
target_link_libraries(benchmark_adaptive PRIVATE haql_core)

# ── SPE-1 3D full cross-section benchmark ──────────────────────
add_executable(benchmark_spe1_3d ../tools/benchmark_spe1_3d.cpp)
target_link_libraries(benchmark_spe1_3d PRIVATE haql_core)

# ── EOS phase envelope benchmark ──────────────────────────────────
add_executable(benchmark_eos ../tools/benchmark_eos.cpp)
target_link_libraries(benchmark_eos PRIVATE haql_core)
