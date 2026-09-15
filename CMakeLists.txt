cmake_minimum_required(VERSION 3.20)
project(haql VERSION 0.1.6 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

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

# ── Modules ────────────────────────────────────────────────────────────────
add_subdirectory(src)

# ── Tests ──────────────────────────────────────────────────────────────────
option(BUILD_TESTS "Build unit tests" OFF)
if(BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
