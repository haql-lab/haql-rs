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
  pinn/threephase.cpp
  pinn/pinn2p.cpp
  pinn/reservoir3d.cpp
  pinn/pinn3d.cpp
  pinn/pinn3p.cpp
  eos/eos.cpp
  rag/rag.cpp
  license/license.cpp
  io/csv.cpp
  io/config.cpp
  io/history_data.cpp
  cli/cli.cpp
  cli/doctor.cpp
  cli/terminal.cpp
  cli/run.cpp
  cli/eclipse_bridge.cpp
  cli/predict.cpp
  cli/validate.cpp
  cli/status.cpp
  cli/license_cli.cpp
  cli/onboard.cpp
  cli/agent.cpp
  cli/repl.cpp
  cli/router.cpp
)

set(HAQL_HEADERS
  ${CMAKE_SOURCE_DIR}/include/haql/haql.h
  ${CMAKE_SOURCE_DIR}/include/haql/core/types.h
  ${CMAKE_SOURCE_DIR}/include/haql/core/tensor.h
  ${CMAKE_SOURCE_DIR}/include/haql/core/math.h
  ${CMAKE_SOURCE_DIR}/include/haql/autograd/autograd.h
  ${CMAKE_SOURCE_DIR}/include/haql/eos/eos.h
  ${CMAKE_SOURCE_DIR}/include/haql/rag/rag.h
  ${CMAKE_SOURCE_DIR}/include/haql/nn/layer.h
  ${CMAKE_SOURCE_DIR}/include/haql/nn/activation.h
  ${CMAKE_SOURCE_DIR}/include/haql/nn/loss.h
  ${CMAKE_SOURCE_DIR}/include/haql/optim/adam.h
  ${CMAKE_SOURCE_DIR}/include/haql/pinn/pinn.h
  ${CMAKE_SOURCE_DIR}/include/haql/pinn/collocation.h
  ${CMAKE_SOURCE_DIR}/include/haql/pinn/pinn3d.h
  ${CMAKE_SOURCE_DIR}/include/haql/pinn/pinn3p.h
  ${CMAKE_SOURCE_DIR}/include/haql/pinn/pvt.h
  ${CMAKE_SOURCE_DIR}/include/haql/pinn/threephase.h
  ${CMAKE_SOURCE_DIR}/include/haql/pinn/reservoir.h
  ${CMAKE_SOURCE_DIR}/include/haql/pinn/reservoir3d.h
  ${CMAKE_SOURCE_DIR}/include/haql/io/csv.h
  ${CMAKE_SOURCE_DIR}/include/haql/io/config.h
  ${CMAKE_SOURCE_DIR}/include/haql/io/history_data.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/cli.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/terminal.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/run.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/repl.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/router.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/agent.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/ai_response.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/predict.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/validate.h
  ${CMAKE_SOURCE_DIR}/include/haql/cli/status.h
)

# ── Core library ──────────────────────────────────────────────────────────
set(ED25519_SOURCES
  ${CMAKE_SOURCE_DIR}/third_party/ed25519/add_scalar.c
  ${CMAKE_SOURCE_DIR}/third_party/ed25519/fe.c
  ${CMAKE_SOURCE_DIR}/third_party/ed25519/ge.c
  ${CMAKE_SOURCE_DIR}/third_party/ed25519/keypair.c
  ${CMAKE_SOURCE_DIR}/third_party/ed25519/sc.c
  ${CMAKE_SOURCE_DIR}/third_party/ed25519/sha512.c
  ${CMAKE_SOURCE_DIR}/third_party/ed25519/sign.c
  ${CMAKE_SOURCE_DIR}/third_party/ed25519/verify.c
)
add_library(haql_core STATIC ${HAQL_SOURCES} ${HAQL_HEADERS} ${ED25519_SOURCES})
if(CMAKE_C_COMPILER_ID MATCHES "Clang")
  set(ED25519_RELAX "-Wno-sign-conversion;-Wno-conversion;-Wno-unused-function;-Wno-newline-eof")
else()
  set(ED25519_RELAX "-Wno-sign-conversion;-Wno-conversion;-Wno-unused-function")
endif()
# Suppress UBSan for vendored ed25519 (known shift UB in ge.c:359, not exploitable)
set_source_files_properties(${ED25519_SOURCES} PROPERTIES COMPILE_OPTIONS
  "${ED25519_RELAX};-fno-sanitize=undefined;-fno-sanitize=address")
target_include_directories(haql_core PUBLIC ${CMAKE_SOURCE_DIR}/include PRIVATE ${CMAKE_SOURCE_DIR}/third_party)

# ── Optional OpenMP: parallel collocation evaluation + backward pass ──────
find_package(OpenMP COMPONENTS CXX QUIET)
if(OpenMP_CXX_FOUND)
  target_link_libraries(haql_core PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(haql_core PUBLIC HAQL_OMP)
endif()
target_compile_features(haql_core PUBLIC cxx_std_20)
target_link_libraries(haql_core PUBLIC m)

if(MSVC)
  target_compile_options(haql_core PRIVATE /W4 /WX)
else()
  target_compile_options(haql_core PRIVATE -Wall -Wextra -Wpedantic -Werror)
  if(MINGW)
    # GCC 9 (mingw) enables extra diagnostics clang 16 does not
    target_compile_options(haql_core PRIVATE -Wno-type-limits -Wno-shadow)
  endif()
endif()

# ── haql-schema: canonical reservoir data conversion library ─────────────
# Zero-dependency C++20 library: grid/rock/fluids/wells/schedule + ECLIPSE parser + CLI serializer
# No PINN/autograd dependencies — one-directional, reusable by haql-rs run, web API, etc.
set(HAQL_SCHEMA_SOURCES
  schema/schema.cpp
  schema/eclipse_parser.cpp
  schema/cli_serializer.cpp
)
set(HAQL_SCHEMA_HEADERS
  ${CMAKE_SOURCE_DIR}/include/haql/schema/schema.h
  ${CMAKE_SOURCE_DIR}/include/haql/schema/units.h
  ${CMAKE_SOURCE_DIR}/include/haql/schema/eclipse_parser.h
  ${CMAKE_SOURCE_DIR}/include/haql/schema/cli_serializer.h
)
add_library(haql_schema STATIC ${HAQL_SCHEMA_SOURCES} ${HAQL_SCHEMA_HEADERS})
target_include_directories(haql_schema PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_compile_features(haql_schema PUBLIC cxx_std_20)
target_link_libraries(haql_schema PUBLIC m)

# haql_core depends on haql_schema for eclipse bridge (run.cpp)
# This is PUBLIC so benchmarks transitively link schema and resolve symbols
target_link_libraries(haql_core PUBLIC haql_schema)
if(MSVC)
  target_compile_options(haql_schema PRIVATE /W4 /WX)
else()
  target_compile_options(haql_schema PRIVATE -Wall -Wextra -Wpedantic -Werror)
  if(MINGW)
    target_compile_options(haql_schema PRIVATE -Wno-type-limits -Wno-shadow)
  endif()
endif()

# ── Main CLI ──────────────────────────────────────────────────────────────
add_executable(haql main.cpp)
set_target_properties(haql PROPERTIES OUTPUT_NAME haql-rs)
target_link_libraries(haql PRIVATE haql_core)
install(TARGETS haql RUNTIME DESTINATION "${HAQL_INSTALL_BINDIR}" RENAME haql-rs)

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

# ── RAG retrieval engine (BM25, zero-dep) ─────────────────────────
add_executable(haql_rag ../tools/rag_cli.cpp)
target_link_libraries(haql_rag PRIVATE haql_core)


# ── Three-phase waterflood benchmark (P1-6) ──────────────────────────
add_executable(benchmark_threephase ../tools/benchmark_threephase.cpp)
target_link_libraries(benchmark_threephase PRIVATE haql_core)
# ── License tool (seller-side license server) ────────────────────────────
add_executable(haql_license ../tools/license_cli.cpp)
target_link_libraries(haql_license PRIVATE haql_core)
install(TARGETS haql_license RUNTIME DESTINATION "${HAQL_INSTALL_BINDIR}")
