cmake_minimum_required(VERSION 3.20)
project(haql VERSION 0.1.6 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(GNUInstallDirs)
if(DEFINED SKBUILD_SCRIPTS_DIR)
  set(HAQL_INSTALL_BINDIR "${SKBUILD_SCRIPTS_DIR}")
else()
  set(HAQL_INSTALL_BINDIR "${CMAKE_INSTALL_BINDIR}")
endif()
if(DEFINED SKBUILD_HEADERS_DIR)
  set(HAQL_INSTALL_INCLUDEDIR "${SKBUILD_HEADERS_DIR}")
else()
  set(HAQL_INSTALL_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
endif()
install(DIRECTORY include/ DESTINATION "${HAQL_INSTALL_INCLUDEDIR}")

# ── Compiler hardening flags ──────────────────────────────────────────────
if(MSVC)
  add_compile_options(
    /W4 /WX
    /GS                         # Buffer security check
    /guard:cf                   # Control flow guard
    /sdl                        # Additional security checks
    /DYNAMICBASE
  )
  add_link_options(
    /DYNAMICBASE
    /NXCOMPAT
    /HIGHENTROPYVA
  )
else()
  set(CXX_WARNS
    -Wall -Wextra -Wpedantic -Werror
    -Wshadow -Wnon-virtual-dtor -Wold-style-cast -Wcast-align
    -Wunused -Woverloaded-virtual -Wconversion -Wsign-conversion
    -Wnull-dereference -Wdouble-promotion -Wformat=2)
  foreach(flag IN LISTS CXX_WARNS)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:${flag}>)
  endforeach()
  # Level 3 needs GCC 12+; older GCC (e.g. Ubuntu 20.04's GCC 9) predefines
  # level 2 via specs, so redefining to 3 errors out under -Werror.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS "12")
    add_compile_options(-D_FORTIFY_SOURCE=2)
  else()
    add_compile_options(-D_FORTIFY_SOURCE=3)
  endif()
  include(CheckCXXCompilerFlag)
  foreach(flag IN LISTS -fstack-protector-strong -fstack-clash-protection
                         -fcf-protection=full -fvisibility=hidden)
    string(REPLACE "-" "_" flag_var "${flag}")
    string(REPLACE "=" "_" flag_var "${flag_var}")
    check_cxx_compiler_flag("${flag}" "HAS_${flag_var}")
    if(HAS_${flag_var})
      add_compile_options($<$<COMPILE_LANGUAGE:CXX>:${flag}>)
    endif()
  endforeach()
  add_compile_options(-fno-common)
  if(NOT MINGW)
    add_link_options(
      -Wl,-z,relro,-z,now            # RELRO + BIND_NOW
      -Wl,-z,noexecstack             # NX stack
      -Wl,--as-needed
      -s                             # strip symbols (harder to decompile)
    )
  endif()
  # Release strip (harder to decompile)
  if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_compile_options(-ffunction-sections -fdata-sections)
    add_link_options(-Wl,--gc-sections -Wl,--strip-all)
  endif()
endif()

# ── Sanitisers (debug builds only) ─────────────────────────────────────────
if(CMAKE_BUILD_TYPE STREQUAL "Debug" OR CMAKE_BUILD_TYPE STREQUAL "Sanitize")
  add_compile_options(
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
    -fno-sanitize-recover=all
  )
  add_link_options(
    -fsanitize=address,undefined
  )
endif()

# ── Performance: OpenMP + host CPU (Release only, no functional change) ──
# The training loop already carries OpenMP worker-mirror + mass-conservation
# parallelism (src/pinn/pinn2p.cpp); without -fopenmp it silently runs serial.
# -march=native adds AVX2/FMA auto-vectorisation. Math is bitwise identical,
# only summation order across threads may differ (FP noise well inside gates).
option(HAQL_USE_OPENMP "Enable OpenMP parallel training" ON)
option(HAQL_MARCH_NATIVE "Compile for the host CPU (-march=native)" ON)
if(CMAKE_BUILD_TYPE STREQUAL "Release"
   AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  if(HAQL_USE_OPENMP)
    # Link the versioned libgomp soname directly: find_package(OpenMP) needs
    # the -dev symlink (libgomp.so), which isn't always installed. GCC bundles
    # omp.h; clang needs -fopenmp=libgomp (emit GOMP symbols) + gcc's omp.h.
    include(CheckCXXCompilerFlag)
    set(HAQL_OPENMP_CONFIGURED OFF)
    find_library(GOMP_RT_LIB NAMES libgomp.so.1 libgomp.so)
    if(GOMP_RT_LIB AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      check_cxx_compiler_flag("-fopenmp" HAS_OPENMP_FLAG)
      if(HAS_OPENMP_FLAG)
        add_compile_options(-fopenmp)
        add_link_options(${GOMP_RT_LIB})
        set(HAQL_OPENMP_CONFIGURED ON)
      endif()
    elseif(GOMP_RT_LIB AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
      check_cxx_compiler_flag("-fopenmp=libgomp" HAS_OPENMP_GOMP_FLAG)
      # Vendor gcc's standalone omp.h (third_party/omp) so clang needn't pull
      # the whole gcc include dir (its intrinsics leak into clang and break).
      if(HAS_OPENMP_GOMP_FLAG AND EXISTS
         "${CMAKE_CURRENT_SOURCE_DIR}/third_party/omp/omp.h")
        add_compile_options("-fopenmp=libgomp"
                            "-isystem;${CMAKE_CURRENT_SOURCE_DIR}/third_party/omp")
        add_link_options(${GOMP_RT_LIB})
        set(HAQL_OPENMP_CONFIGURED ON)
      endif()
    endif()
    if(HAQL_OPENMP_CONFIGURED)
      message(STATUS "haql: OpenMP training enabled (${GOMP_RT_LIB})")
    else()
      message(WARNING "haql: HAQL_USE_OPENMP=ON but OpenMP toolchain could not "
                      "be configured; building serial path")
    endif()
  endif()
  if(HAQL_MARCH_NATIVE)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-march=native" HAS_MARCH_NATIVE)
    if(HAS_MARCH_NATIVE)
      add_compile_options(-march=native)
      message(STATUS "haql: compiling for host CPU (-march=native)")
    endif()
  endif()
endif()

# ── Modules ────────────────────────────────────────────────────────────────
add_subdirectory(src)

# ── Tests ──────────────────────────────────────────────────────────────────
option(BUILD_TESTS "Build unit tests" OFF)
if(BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
