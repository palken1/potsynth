cmake_minimum_required(VERSION 3.15)

# the version is written once, in include/potsynth.h
file(STRINGS include/potsynth.h POTSYNTH_VERSION_LINES
     REGEX "^#define POTSYNTH_VERSION_(MAJOR|MINOR|PATCH) +[0-9]+")
string(REGEX REPLACE ".*MAJOR +([0-9]+).*MINOR +([0-9]+).*PATCH +([0-9]+).*" "\\1.\\2.\\3"
       POTSYNTH_VERSION "${POTSYNTH_VERSION_LINES}")
if(NOT POTSYNTH_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
  message(FATAL_ERROR "POTSYNTH_VERSION_MAJOR, _MINOR and _PATCH not found in include/potsynth.h")
endif()

project(potsynth VERSION ${POTSYNTH_VERSION} LANGUAGES C CXX)

# built on its own, or as a part of another project (add_subdirectory, FetchContent): then
# without tests and examples unless they are asked for
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(POTSYNTH_TOP_LEVEL ON)
else()
  set(POTSYNTH_TOP_LEVEL OFF)
endif()

option(POTSYNTH_OPENMP "Use OpenMP threads" ON)
option(POTSYNTH_NATIVE "Optimize for the build machine (-march=native)" ON)
option(POTSYNTH_TESTS "Build the tests" ${POTSYNTH_TOP_LEVEL})
option(POTSYNTH_EXAMPLES "Build the example programs" ${POTSYNTH_TOP_LEVEL})
option(POTSYNTH_NO_VECEXT "Use the portable scalar kernels instead of vector extensions" OFF)
option(POTSYNTH_WHEEL "Python wheel layout: the library in the package directory; on x86-64 an AVX2/FMA build and a portable build" OFF)

if(POTSYNTH_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# the citation file gives the version too: it is not derived, so it is checked
if(POTSYNTH_TOP_LEVEL AND EXISTS "${PROJECT_SOURCE_DIR}/CITATION.cff")
  file(STRINGS CITATION.cff POTSYNTH_CFF_VERSION REGEX "^version: ")
  if(NOT POTSYNTH_CFF_VERSION STREQUAL "version: ${PROJECT_VERSION}")
    message(SEND_ERROR "CITATION.cff has '${POTSYNTH_CFF_VERSION}', include/potsynth.h has version ${PROJECT_VERSION}")
  endif()
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
# one C++ file, src/fft.cc: the FFTs of the set-up from the header-only C++ pocketfft
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(POTSYNTH_SOURCES
  ${PROJECT_SOURCE_DIR}/src/alf.c
  ${PROJECT_SOURCE_DIR}/src/check.c
  ${PROJECT_SOURCE_DIR}/src/components.c
  ${PROJECT_SOURCE_DIR}/src/direct.c
  ${PROJECT_SOURCE_DIR}/src/error.c
  ${PROJECT_SOURCE_DIR}/src/eval.c
  ${PROJECT_SOURCE_DIR}/src/fast.c
  ${PROJECT_SOURCE_DIR}/src/frame.c
  ${PROJECT_SOURCE_DIR}/src/geodesy.c
  ${PROJECT_SOURCE_DIR}/src/gfc.c
  ${PROJECT_SOURCE_DIR}/src/grav.c
  ${PROJECT_SOURCE_DIR}/src/io.c
  ${PROJECT_SOURCE_DIR}/src/mag.c
  ${PROJECT_SOURCE_DIR}/src/ops.c
  ${PROJECT_SOURCE_DIR}/src/radial.c
  ${PROJECT_SOURCE_DIR}/src/setup.c
  ${PROJECT_SOURCE_DIR}/src/shc.c
  ${PROJECT_SOURCE_DIR}/src/tensor.c
  ${PROJECT_SOURCE_DIR}/src/text.c
  ${PROJECT_SOURCE_DIR}/src/util.c
  ${PROJECT_SOURCE_DIR}/src/vsh.c
  ${PROJECT_SOURCE_DIR}/src/window.c
  ${PROJECT_SOURCE_DIR}/src/fft.cc)

find_library(MATH_LIBRARY m)

if(POTSYNTH_OPENMP)
  # Apple clang has no OpenMP of its own; look for Homebrew's libomp unless the
  # caller gave OpenMP_ROOT (Apple silicon, then Intel prefix)
  if(APPLE AND NOT DEFINED OpenMP_ROOT AND NOT DEFINED ENV{OpenMP_ROOT})
    foreach(prefix /opt/homebrew/opt/libomp /usr/local/opt/libomp)
      if(EXISTS "${prefix}/include/omp.h")
        set(OpenMP_ROOT "${prefix}")
        break()
      endif()
    endforeach()
  endif()
  find_package(OpenMP COMPONENTS C)
  if(NOT OpenMP_C_FOUND)
    message(WARNING "OpenMP not found: potsynth is built single-threaded. On macOS, install "
                    "libomp (brew install libomp) or give -DOpenMP_ROOT=<its prefix>.")
  endif()
endif()

# -march=native where supported; Apple clang on arm64 only accepts -mcpu=native
include(CheckCCompilerFlag)
set(POTSYNTH_NATIVE_FLAG "")
if(POTSYNTH_NATIVE AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  check_c_compiler_flag(-march=native POTSYNTH_HAVE_MARCH_NATIVE)
  if(POTSYNTH_HAVE_MARCH_NATIVE)
    set(POTSYNTH_NATIVE_FLAG -march=native)
  else()
    check_c_compiler_flag(-mcpu=native POTSYNTH_HAVE_MCPU_NATIVE)
    if(POTSYNTH_HAVE_MCPU_NATIVE)
      set(POTSYNTH_NATIVE_FLAG -mcpu=native)
    endif()
  endif()
endif()

# compile options shared by the library and by targets built from its sources (tests)
function(potsynth_target_options target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/extern/pocketfft_cpp)
  target_compile_definitions(${target} PRIVATE POTSYNTH_BUILDING)
  # pocketfft: no threads of its own (potsynth threads with OpenMP), a cache of plans
  target_compile_definitions(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:POCKETFFT_NO_MULTITHREADING;POCKETFFT_CACHE_SIZE=16>")

  if(POTSYNTH_NO_VECEXT)
    target_compile_definitions(${target} PRIVATE POTSYNTH_NO_VECEXT)
  endif()

  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    # -ffp-contract=fast: allow fused multiply-add (strict ISO modes disable it,
    # which halves the speed of every inner loop)
    target_compile_options(${target} PRIVATE -Wall -Wextra -fno-math-errno)
    if(POTSYNTH_NO_VECEXT)
      # the portable kernels: no fusion by the compiler. A compiler can make several
      # copies of a loop, vectorized or not, and fuse the multiply-adds in some of them
      # only, so that a functional's value would depend on the other functionals of the
      # model; with AVX-512 and newer compilers it does. Only the multiply-adds written
      # as fma() (the Legendre columns, the direct sum) are fused; the other portable
      # kernels have none, so this build is slower than the vector build
      target_compile_options(${target} PRIVATE -ffp-contract=off)
    else()
      target_compile_options(${target} PRIVATE -ffp-contract=fast)
    endif()
    if(POTSYNTH_NATIVE_FLAG)
      target_compile_options(${target} PRIVATE ${POTSYNTH_NATIVE_FLAG})
    endif()
  elseif(MSVC)
    # C99 restrict is only a keyword in MSVC's C11 mode; __restrict always works. No
    # /fp:contract: MSVC builds the portable kernels, which are compiled without fusion
    # by the compiler (see -ffp-contract=off above)
    target_compile_definitions(${target} PRIVATE restrict=__restrict _CRT_SECURE_NO_WARNINGS)
  endif()

  if(OpenMP_C_FOUND)
    target_link_libraries(${target} PRIVATE OpenMP::OpenMP_C)
  elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -Wno-unknown-pragmas)
  endif()

  if(MATH_LIBRARY)
    target_link_libraries(${target} PUBLIC ${MATH_LIBRARY})
  endif()
endfunction()

add_library(potsynth ${POTSYNTH_SOURCES})
add_library(potsynth::potsynth ALIAS potsynth) # the name find_package(potsynth) gives
potsynth_target_options(potsynth)

target_include_directories(potsynth PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)

# only the public API is exported: also not the C++ symbols of the FFT (src/fft.cc)
set_target_properties(potsynth PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden
                      VISIBILITY_INLINES_HIDDEN ON)

if(BUILD_SHARED_LIBS)
  target_compile_definitions(potsynth PUBLIC POTSYNTH_SHARED)
else()
  # a program in C that links the static library is linked by a C compiler: it needs
  # the C++ runtime of src/fft.cc by name (libc++ for Apple's clang, libstdc++ for GCC
  # and for clang elsewhere; MSVC finds its own)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    target_link_libraries(potsynth INTERFACE c++)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_link_libraries(potsynth INTERFACE stdc++)
  endif()
endif()

if(POTSYNTH_WHEEL)
  # Python wheel (scikit-build-core, see pyproject.toml): no versioned file names
  # (wheels cannot hold symlinks); the libraries go into the package directory.
  # On x86-64 the main library is built for AVX2/FMA and a portable build
  # (potsynth_generic) is added; the Python loader asks the portable library
  # whether the CPU supports AVX2/FMA (potsynth_cpu_avx2_fma) and loads the
  # matching build.
  if(NOT BUILD_SHARED_LIBS OR POTSYNTH_NATIVE)
    message(FATAL_ERROR "POTSYNTH_WHEEL needs BUILD_SHARED_LIBS=ON and POTSYNTH_NATIVE=OFF")
  endif()

  if(DEFINED SKBUILD_PROJECT_VERSION AND NOT SKBUILD_PROJECT_VERSION VERSION_EQUAL PROJECT_VERSION)
    message(FATAL_ERROR "Python package version ${SKBUILD_PROJECT_VERSION} differs from the library version ${PROJECT_VERSION}")
  endif()

  set(potsynth_x86_64 OFF)
  if(CMAKE_OSX_ARCHITECTURES)
    if(CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
      set(potsynth_x86_64 ON)
    endif()
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(potsynth_x86_64 ON)
  endif()

  if(potsynth_x86_64)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(potsynth PRIVATE -mavx2 -mfma)
    elseif(MSVC)
      target_compile_options(potsynth PRIVATE /arch:AVX2)
    endif()

    add_library(potsynth_generic SHARED ${POTSYNTH_SOURCES})
    potsynth_target_options(potsynth_generic)
    target_compile_definitions(potsynth_generic PUBLIC POTSYNTH_SHARED)
    set_target_properties(potsynth_generic PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden
                          VISIBILITY_INLINES_HIDDEN ON)
    install(TARGETS potsynth_generic LIBRARY DESTINATION potsynth RUNTIME DESTINATION potsynth)
  endif()

  install(TARGETS potsynth LIBRARY DESTINATION potsynth RUNTIME DESTINATION potsynth)
else()
  # the soname follows the layout of the public structs (POTSYNTH_ABI), not the version:
  # a library with another layout cannot be loaded by a program built for this one
  file(STRINGS include/potsynth.h POTSYNTH_ABI_LINE REGEX "^#define POTSYNTH_ABI +[0-9]+")
  string(REGEX REPLACE ".*POTSYNTH_ABI +([0-9]+).*" "\\1" POTSYNTH_ABI "${POTSYNTH_ABI_LINE}")
  if(NOT POTSYNTH_ABI MATCHES "^[0-9]+$")
    message(FATAL_ERROR "POTSYNTH_ABI not found in include/potsynth.h")
  endif()
  set_target_properties(potsynth PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${POTSYNTH_ABI})

  include(GNUInstallDirs)
  install(TARGETS potsynth EXPORT potsynthTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(FILES include/potsynth.h include/potsynth_mag.h include/potsynth_grav.h include/potsynth_vsh.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

  # CMake package: find_package(potsynth) and the target potsynth::potsynth. Before
  # version 1 the interface may change between minor versions
  include(CMakePackageConfigHelpers)
  set(POTSYNTH_CONFIG_OPENMP OFF)
  if(OpenMP_C_FOUND AND NOT BUILD_SHARED_LIBS)
    set(POTSYNTH_CONFIG_OPENMP ON)
  endif()
  set(POTSYNTH_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/potsynth)
  configure_package_config_file(cmake/potsynthConfig.cmake.in potsynthConfig.cmake
    INSTALL_DESTINATION ${POTSYNTH_CMAKE_DIR})
  write_basic_package_version_file(potsynthConfigVersion.cmake
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
  install(EXPORT potsynthTargets NAMESPACE potsynth:: DESTINATION ${POTSYNTH_CMAKE_DIR})
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/potsynthConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/potsynthConfigVersion.cmake DESTINATION ${POTSYNTH_CMAKE_DIR})

  # pkg-config file. Libs.private holds what a static link needs in addition
  # (pkg-config --static): the math library and the OpenMP flags
  set(POTSYNTH_PC_CFLAGS "")
  if(BUILD_SHARED_LIBS)
    set(POTSYNTH_PC_CFLAGS " -DPOTSYNTH_SHARED")
  endif()
  set(POTSYNTH_PC_LIBS_PRIVATE "")
  if(MATH_LIBRARY)
    string(APPEND POTSYNTH_PC_LIBS_PRIVATE " -lm")
  endif()
  # the C++ runtime of src/fft.cc, for a static link with a C compiler
  # (libc++ for Apple's clang, libstdc++ for GCC and for clang elsewhere)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    string(APPEND POTSYNTH_PC_LIBS_PRIVATE " -lc++")
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    string(APPEND POTSYNTH_PC_LIBS_PRIVATE " -lstdc++")
  endif()
  if(OpenMP_C_FOUND)
    string(APPEND POTSYNTH_PC_LIBS_PRIVATE " ${OpenMP_C_FLAGS}")
  endif()
  configure_file(potsynth.pc.in potsynth.pc @ONLY)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/potsynth.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
endif()

if(POTSYNTH_EXAMPLES)
  add_executable(example_mag examples/example_mag.c)
  target_link_libraries(example_mag PRIVATE potsynth)
  add_executable(example_grav examples/example_grav.c)
  target_link_libraries(example_grav PRIVATE potsynth)
  add_executable(example_vsh examples/example_vsh.c)
  target_link_libraries(example_vsh PRIVATE potsynth)
endif()

if(POTSYNTH_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
