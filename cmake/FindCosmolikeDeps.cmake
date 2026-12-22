# Native inputs for the standalone Python package
#
# An INTERFACE library builds no binary. Instead, each target that links it
# inherits its include paths, compiler options and libraries. The main
# extension uses the whole list. BiHalofit only needs SIMDE_INCLUDE_DIR
# from our header searches, plus Python and OpenMP. Neither needs a survey.

# Search roots
#
# Each prefix can provide include/, lib/ and lib/cmake/. Keep prefixes
# passed with -DCMAKE_PREFIX_PATH first. The active SDK prefix from CONDA_PREFIX
# and Cocoa's local libraries can fill gaps in local builds.
if(IS_DIRECTORY "$ENV{CONDA_PREFIX}")
  list(APPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
endif()
if(DEFINED ENV{ROOTDIR} AND NOT "$ENV{ROOTDIR}" STREQUAL ""
   AND IS_DIRECTORY "$ENV{ROOTDIR}/.local")
  list(APPEND CMAKE_PREFIX_PATH "$ENV{ROOTDIR}/.local")
endif()

# Python and parallel execution
#
# Interpreter locates the Python that can report NumPy's include directory.
# Development.Module supplies headers for an extension loaded into Python.
# CONFIG reads pybind11Config.cmake, which defines pybind11_add_module.
# The C kernels and the C++ bindings must both compile with OpenMP.
find_package(Python 3.10...<3.13 REQUIRED COMPONENTS Interpreter Development.Module NumPy)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS C CXX)
add_library(cosmolike_dependencies INTERFACE)
target_link_libraries(cosmolike_dependencies INTERFACE
  OpenMP::OpenMP_C OpenMP::OpenMP_CXX Python::NumPy)

# Third-party headers
#
# For example, core_header(GSL gsl/gsl_math.h) stores the directory above
# gsl/ in GSL_INCLUDE_DIR. ARGN holds any extra directory suffixes to try.
# SYSTEM marks external headers so their warnings do not obscure ours.
function(core_header id header)
  find_path(${id}_INCLUDE_DIR NAMES ${header} PATH_SUFFIXES ${ARGN} REQUIRED)
  target_include_directories(cosmolike_dependencies SYSTEM INTERFACE "${${id}_INCLUDE_DIR}")
  message(STATUS "CosmoLike ${id}: ${${id}_INCLUDE_DIR}")
endfunction()

# Boost supplies string parsing. Armadillo holds matrices and dense solvers.
core_header(BOOST boost/version.hpp)
core_header(ARMADILLO armadillo)
# FFTW handles Fourier transforms, including FFTLog. GSL supplies numerical
# integration, splines and special functions. The baryon tables use HDF5.
core_header(FFTW fftw3.h)
core_header(GSL gsl/gsl_math.h)
# Some distributions keep serial and MPI headers in separate directories.
core_header(HDF5 hdf5.h hdf5/serial)

# Diagnostics
#
# Read the version from the selected headers even if no CMake package
# file was installed. Each parenthesized group captures a number, which
# CMake stores in CMAKE_MATCH_1. Keep the tested 1.15.x formatting API.
core_header(SPDLOG spdlog/spdlog.h)
foreach(part IN ITEMS MAJOR MINOR PATCH)
  file(STRINGS "${SPDLOG_INCLUDE_DIR}/spdlog/version.h" definition
       REGEX "^#define SPDLOG_VER_${part} +[0-9]+")
  if(NOT definition MATCHES " +([0-9]+)$")
    message(FATAL_ERROR "Cannot identify spdlog ${part} version")
  endif()
  set(spdlog_${part} "${CMAKE_MATCH_1}")
endforeach()
set(spdlog_headers "${spdlog_MAJOR}.${spdlog_MINOR}.${spdlog_PATCH}")
if(spdlog_headers VERSION_LESS 1.15.3 OR NOT spdlog_headers VERSION_LESS 1.16)
  message(FATAL_ERROR "CosmoLike requires spdlog >=1.15.3,<1.16 (found ${spdlog_headers})")
endif()

# Prefer an exact match. The imported target carries the compiled-library
# definitions and any external fmt dependency. Without it, spdlog defaults
# to header-only mode. Link a library if present for builds whose flags or
# installed headers explicitly request compiled mode.
find_package(spdlog ${spdlog_headers} EXACT CONFIG QUIET)
if(TARGET spdlog::spdlog)
  target_link_libraries(cosmolike_dependencies INTERFACE spdlog::spdlog)
else()
  find_library(SPDLOG_LIBRARY spdlog)
  if(SPDLOG_LIBRARY)
    target_link_libraries(cosmolike_dependencies INTERFACE "${SPDLOG_LIBRARY}")
  endif()
endif()

# CARMA converts between NumPy and Armadillo. SIMDe supplies portable
# vector operations. Look for installed headers before any download.
# Cocoa uses carma.h. Upstream can install include/carma/carma, so search
# for its configuration file to avoid mistaking the directory for a file.
find_path(CARMA_INCLUDE_DIR NAMES carma.h carma_bits/config.h PATH_SUFFIXES carma)
find_path(SIMDE_INCLUDE_DIR simde/x86/avx2.h HINTS "$ENV{ROOTDIR}/external_modules/code/simde")

# The default is offline. In wheel builds, SOURCE_SUBDIR names an absent
# directory so CMake fetches the source without adding the upstream build
# and its own Python or Armadillo configuration.
if(COSMOLIKE_ALLOW_FETCHCONTENT)
  include(FetchContent)
  if(NOT CARMA_INCLUDE_DIR)
    FetchContent_Declare(carma_headers GIT_REPOSITORY https://github.com/RUrlus/carma.git
      GIT_TAG v0.7.0 SOURCE_SUBDIR headers_only)
    FetchContent_MakeAvailable(carma_headers)
    set(CARMA_INCLUDE_DIR "${carma_headers_SOURCE_DIR}/include")
  endif()
  if(NOT SIMDE_INCLUDE_DIR)
    # Pin the source revision of SIMDe v0.8.2.
    FetchContent_Declare(simde_headers GIT_REPOSITORY https://github.com/simd-everywhere/simde.git
      GIT_TAG 71fd833d9666141edcd1d3c109a80e228303d8d7 SOURCE_SUBDIR headers_only)
    FetchContent_MakeAvailable(simde_headers)
    set(SIMDE_INCLUDE_DIR "${simde_headers_SOURCE_DIR}")
  endif()
endif()

# CARMA includes "carma_bits/cnalloc.h" relative to its own top-level
# header. Keep the complete set together so every source file uses the
# same allocator, even when the SDK also supplies other dependencies.
set(carma_build "${CMAKE_CURRENT_BINARY_DIR}/generated_carma")
if(EXISTS "${CARMA_INCLUDE_DIR}/carma.h")
  set(carma_main carma.h)
elseif(EXISTS "${CARMA_INCLUDE_DIR}/carma" AND NOT IS_DIRECTORY "${CARMA_INCLUDE_DIR}/carma")
  set(carma_main carma)
else()
  message(FATAL_ERROR "Set CARMA_INCLUDE_DIR to the directory containing carma or carma.h")
endif()
configure_file("${CARMA_INCLUDE_DIR}/${carma_main}" "${carma_build}/carma.h" COPYONLY)

# Accept upstream v0.7.0 or the corresponding Cocoa header. Compare the
# result with Cocoa as well, so a change to either fix cannot pass silently.
function(carma_header name upstream cocoa)
  set(src "${CARMA_INCLUDE_DIR}/carma_bits/${name}.h")
  set(dst "${carma_build}/carma_bits/${name}.h")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${src}")
  file(READ "${src}" text)
  string(SHA256 version "${text}")
  if(version STREQUAL cocoa)
    configure_file("${src}" "${dst}" COPYONLY)
    return()
  elseif(NOT version STREQUAL upstream)
    message(FATAL_ERROR "Unrecognized ${src}. Use CARMA v0.7.0 or Cocoa's patched headers.")
  endif()

  if(name STREQUAL "cnalloc")
    # Use the NumPy API loaded at allocation, even when a different C++
    # file destroys the array after Python has stopped accepting imports.
    string(REPLACE "#include <cstddef>" "#include <carma_bits/numpyapi.h>\n#include <cstddef>" text "${text}")
    string(REPLACE "inline void* npy_malloc" [=[// Allocation and destruction can run in different C++ source files.
// Use CARMA's shared NumPy function table for both. A capsule can outlive
// Python's import machinery, so its destructor cannot import NumPy anew.
inline void* npy_malloc]=] text "${text}")
    string(REPLACE "    if (PyArray_API == nullptr) {\n        _import_array();\n    }\n" "" text "${text}")
    foreach(op IN ITEMS NEW FREE)
      string(REPLACE "PyDataMem_${op}(" "carman::npy_api::get().PyDataMem_${op}_(" text "${text}")
    endforeach()
  else()
    # A temporary conversion needs its own storage after load() returns.
    string(REPLACE "        // borrow the array" [=[        // A dtype or list conversion can produce a temporary NumPy array.
        // Own its contents before the local buffer is released.
        if (buffer.ptr() != src.ptr()) {
            value = carma::to_arma<armaT>::from(buffer, true);
            return true;
        }
        // borrow the array]=] text "${text}")
  endif()
  string(SHA256 result "${text}")
  if(NOT result STREQUAL cocoa)
    message(FATAL_ERROR "CARMA fix for ${src} differs from Cocoa's tested header.")
  endif()
  file(CONFIGURE OUTPUT "${dst}" CONTENT "${text}" @ONLY)
endfunction()

carma_header(cnalloc
  e71179e04cca003cc04b91d5a535e968d17cda719c9a5ef8242c5641020aeba5
  ad601a4cceee5e00f1d0b265d04cfc371f15efbb0a8357829cfcad08cd5a915e)
carma_header(converters
  7ee1c3b92540cadcdae6bf4c45c98729ed72f9fa72b2d944a3675ef77eeba277
  488490abb05790e7f06504df379fcbfd11a970d20e801238c3980e72c27c3584)

file(GLOB carma_bits CONFIGURE_DEPENDS "${CARMA_INCLUDE_DIR}/carma_bits/*.h")
foreach(header IN LISTS carma_bits)
  if(NOT header MATCHES "/(cnalloc|converters)\\.h$")
    configure_file("${header}" "${carma_build}/carma_bits/" COPYONLY)
  endif()
endforeach()
if(NOT EXISTS "${CARMA_INCLUDE_DIR}/carma_bits/config.h")
  configure_file("${CARMA_INCLUDE_DIR}/carma_bits/config.h.in"
                 "${carma_build}/carma_bits/config.h" @ONLY)
endif()
target_include_directories(cosmolike_dependencies SYSTEM BEFORE INTERFACE "${carma_build}")
message(STATUS "CosmoLike CARMA: ${CARMA_INCLUDE_DIR} -> ${carma_build}")

# Leave this variable visible to the separate BiHalofit target.
core_header(SIMDE simde/x86/avx2.h)

# Compiled libraries
#
# The uppercase name identifies a cached path such as FFTW3_LIBRARY.
# ARGN lists alternative library names, including the serial HDF5 name.
function(core_library name)
  string(TOUPPER "${name}" var)
  find_library(${var}_LIBRARY NAMES ${name} ${ARGN} REQUIRED)
  target_link_libraries(cosmolike_dependencies INTERFACE "${${var}_LIBRARY}")
  message(STATUS "CosmoLike ${name}: ${${var}_LIBRARY}")
endfunction()

# LAPACK supplies the non-Limber singular value decomposition. OpenBLAS
# supplies BLAS and its thread control. Armadillo can also use ARPACK.
core_library(armadillo)
core_library(lapack)
core_library(openblas)
core_library(arpack)
core_library(gsl)
core_library(gslcblas)
core_library(fftw3)
core_library(hdf5 hdf5_serial)
# dlsym finds symbols at runtime. CMAKE_DL_LIBS selects the system loader
# library where one is needed. The final m requests the math library.
target_link_libraries(cosmolike_dependencies INTERFACE ${CMAKE_DL_LIBS} m)
