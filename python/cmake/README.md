# Native dependencies for standalone builds

## Contents

1. [Role in the build](#role)
2. [Native dependency map](#dependencies)
3. [Configure with a local SDK](#offline)
4. [Allow pinned header downloads](#fetch)
5. [Appendix about CMake discovery](#appendix)
   1. [What does the dependency target contain?](#target)
   2. [Why does Python use Development.Module?](#python)
   3. [How does spdlog link?](#spdlog)
   4. [Where does CMake find serial HDF5?](#hdf5)
   5. [What do the header adapters create?](#adapters)

## 1. Role in the build <a name="role"></a>

For a survey likelihood, follow the Cocoa installation workflow beginning
with `setup_cocoa.sh`. For standalone theory calculations, follow the
[pip installation guide](../../STANDALONE.md). A **wheel** is a Python package
that already contains compiled code. CMake runs when building a wheel
from source. Installing a compatible wheel with pip needs no compiler.

[FindCosmolikeDeps.cmake](FindCosmolikeDeps.cmake) locates headers and
libraries for the two extensions in [CMakeLists.txt](../../CMakeLists.txt).
`_cosmolike_core` computes spectra, covariances and three-point statistics.
`_native` builds the BiHalofit table using SIMDe. Both work without a
survey checkout or Cobaya likelihood.

A software development kit (SDK) supplies the native headers and libraries.
Its *prefix* is the directory above `include/` and `lib/`. List your SDK
prefix in `CMAKE_PREFIX_PATH`. The finder can also search the active
environment and Cocoa's `$ROOTDIR/.local` when available.

## 2. Native dependency map <a name="dependencies"></a>

**Table 1.** Native inputs by calculation and build environment. The
[wheel workflow](../../.github/workflows/wheels.yml) specifies the AlmaLinux
and Homebrew columns. “SDK source” means building that dependency separately
from the specified source release. The Debian and Ubuntu names are guidance
for finding development packages. Check the versions on your system.

| Input | Use in the extensions | Cocoa | Debian/Ubuntu | AlmaLinux wheel | Homebrew wheel |
| --- | --- | --- | --- | --- | --- |
| Python | Interpreter and C extension headers | `.local` Python | `python3`, `python3-dev` | wheel Python | wheel Python |
| NumPy | Array C headers and Python arrays | `.local` pip | `python3-numpy` | wheel build environment | wheel build environment |
| pybind11 | Python bindings for both extensions | `.local` pip | `pybind11-dev` | wheel build environment | wheel build environment |
| OpenMP | Parallel C kernels and C++ wrappers | compiler runtime | GCC OpenMP or `libomp-dev` | GCC OpenMP runtime | `llvm`, `libomp` |
| Boost headers | String splitting and lexical conversion | Boost | `libboost-dev` | `boost-devel` | `boost` |
| Armadillo | C++ matrices, cubes and dense solvers | Armadillo | `libarmadillo-dev` | SDK source at `12.8.4` | SDK source at `12.8.4` |
| FFTW3 | FFTLog, non-Limber, covariance and 3PCF transforms | FFTW | `libfftw3-dev` | `fftw-devel` | `fftw` |
| GSL and GSL CBLAS | Quadrature, splines, special functions and CBLAS | GSL | `libgsl-dev` | `gsl-devel` | `gsl` |
| HDF5 | Serial baryon power-ratio input | HDF5 | `libhdf5-dev` | SDK source at `1.14.6` | SDK source at `1.14.6` |
| spdlog | C++ diagnostics and formatted errors | spdlog | `libspdlog-dev` | static SDK source at `1.15.3` | static SDK source at `1.15.3` |
| CARMA | Armadillo and NumPy array ownership | Cocoa's patched `v0.7.0` | SDK headers at `v0.7.0` | pinned header download | pinned header download |
| SIMDe | Portable vector operations in kernels and BiHalofit | checked-out SIMDe | SDK source at `v0.8.2` | pinned header download | pinned header download |
| LAPACK | SVD and Armadillo linear algebra | LAPACK | `liblapack-dev` | OpenBLAS: ARPACK's LP64 `openblas-threads` library, linked as `liblapack.so` | `lapack` |
| OpenBLAS | BLAS backend and direct thread control | OpenBLAS | `libopenblas-dev` | `openblas-devel`, `openblas-threads` | `openblas` |
| ARPACK | Armadillo eigenvalue routines | ARPACK | `libarpack2-dev` | `arpack-devel` | `arpack` |
| dynamic loader | `dlsym` in a C++ interface | system C library | `libc6-dev` | system C library | macOS system library |
| math library | C math functions | system C library | `libc6-dev` | system C library | macOS system library |

## 3. Configure with a local SDK <a name="offline"></a>

Start in the repository root with Python 3.10, 3.11 or 3.12,
NumPy `>=1.26,<2`, pybind11 `>=2.12,<3`, CMake `>=3.20,<5`,
Ninja `>=1.11,<2`, and compilers with GNU C99 and C++23 support.
Install the native headers and libraries in one SDK prefix. The SDK must
provide spdlog 1.15.3 through 1.15.x, Armadillo 12.8.4 for parity with the
wheel builds, plus the CARMA and SIMDe headers. A Clang build on
macOS needs an OpenMP-capable compiler and runtime.

**Step :one:** Configure with an explicit SDK prefix and local headers.
Replace `/path/to/native/sdk` with the prefix on this computer. The shell
substitutes the active interpreter path for `$(command -v python)`. The
second substitution locates the CMake files of that interpreter's pybind11,
which can live outside the SDK when installed by pip.

```bash
cmake -S . -B build/standalone-offline -G Ninja -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" -DCMAKE_PREFIX_PATH=/path/to/native/sdk -DCOSMOLIKE_NATIVE=OFF -DCOSMOLIKE_ALLOW_FETCHCONTENT=OFF
```

**Step :two:** Compile the configured extensions.

```bash
cmake --build build/standalone-offline --parallel
```

`-S .` selects the source directory, `-B` names the separate build tree,
and `-G Ninja` chooses Ninja to run compilation commands.
`COSMOLIKE_NATIVE=OFF` avoids tuning to the build CPU. On Linux x86-64,
[CMakeLists.txt](../../CMakeLists.txt) still selects `-march=x86-64-v3` unless
`COSMOLIKE_ARCH_FLAGS` sets another baseline. The configure step reports
the resolved paths for headers and libraries. Check the `CosmoLike CARMA`
line for the original include directory and the private copy used by the
compiler.

## 4. Allow pinned header downloads <a name="fetch"></a>

Use this route when the SDK contains the compiled libraries but lacks CARMA
or SIMDe. CMake's `FetchContent` obtains their pinned source revisions at
configuration. This route needs network access at that time. The default is
`COSMOLIKE_ALLOW_FETCHCONTENT=OFF`.

**Step :one:** Configure a separate build tree with header downloads enabled.

```bash
cmake -S . -B build/standalone-fetch -G Ninja -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" -DCMAKE_PREFIX_PATH=/path/to/native/sdk -DCOSMOLIKE_NATIVE=OFF -DCOSMOLIKE_ALLOW_FETCHCONTENT=ON
```

**Step :two:** Compile the configured extensions.

```bash
cmake --build build/standalone-fetch --parallel
```

The CARMA revision is `v0.7.0`. The SIMDe revision is
`71fd833d9666141edcd1d3c109a80e228303d8d7`, the `v0.8.2` source used
by Cocoa.

## 5. Appendix about CMake discovery <a name="appendix"></a>

### What does the dependency target contain? <a name="target"></a>

An `INTERFACE` library is a CMake target that produces no binary. The
`cosmolike_dependencies` target passes include paths, OpenMP and NumPy
usage requirements, and native link libraries to `_cosmolike_core`.
`SYSTEM` include paths tell the compiler to treat third-party headers as
external, which suppresses warnings from those headers. Warnings in
CosmoLike sources remain visible.

### Why does Python use Development.Module? <a name="python"></a>

`Interpreter` runs Python during configuration. `NumPy` locates its C
headers. `Development.Module` supplies the headers needed to compile a
Python extension without requiring a link to `libpython`. The extension
loads into an existing Python process. The broader `Development` component
also requests support for embedding Python in another executable. `pybind11 CONFIG` reads the installed
`pybind11Config.cmake` and provides `pybind11_add_module`.

### How does spdlog link? <a name="spdlog"></a>

The finder reads `spdlog/version.h` from the selected include directory and
requires version `>=1.15.3,<1.16`. An installed `spdlog::spdlog` CMake target
supplies its compiled-library settings and any external `fmt` dependency.
Without that target, the finder can use spdlog's header-only mode and links
`libspdlog` when it finds one. Matching the headers and compiled library
matters when spdlog was built with an external `fmt` library.
The wheel workflow builds spdlog 1.15.3 as a static library with its
bundled `fmt`, so the wheel carries no spdlog shared library.

### Where does CMake find serial HDF5? <a name="hdf5"></a>

Debian and Ubuntu commonly place `hdf5.h` under `include/hdf5/serial/` so
serial and MPI installations can coexist. The finder checks that directory
suffix. Homebrew can place the header directly under `include/`.
The native link search accepts `hdf5` and `hdf5_serial` library names.
The wheel workflow builds serial HDF5 1.14.6 from its release archive,
checked by SHA-256, with the system zlib and without SZIP, remote-file
drivers or the C++, Fortran and high-level libraries.

### What do the header adapters create? <a name="adapters"></a>

Whether CARMA comes from a local SDK or a download, CMake copies its
headers into `generated_carma/` in the build directory. The top-level
header becomes `carma.h`. Its quoted includes look beside it first, so the
whole set must stay together. CMake copies an installed `config.h` or
generates it from `config.h.in`. The original headers remain unchanged.

Two headers control how long array data stays valid.

- `cnalloc.h` uses one shared NumPy allocation table. One C++ file can
  allocate a covariance array and another can release it as Python exits.
  At that point Python may already have disabled imports.
- `converters.h` copies data when converting an input creates a temporary
  NumPy array. The native matrix then survives the temporary array.

The finder accepts each of these headers from CARMA `v0.7.0` or from
Cocoa's patched copy. It checks that both resulting headers match Cocoa's
versions. If configuration rejects an unfamiliar header, point
`CARMA_INCLUDE_DIR` at a supported installation. The
[shutdown test](../../tests/test_standalone_packaging.py) keeps a returned
array alive until the Python process exits and checks both import orders.

`SOURCE_SUBDIR headers_only` tells `FetchContent` to fetch the pinned headers
without configuring their upstream CMake projects. The subdirectory name is
intentionally absent. The finder also passes `SIMDE_INCLUDE_DIR` to the
parent CMake file because `_native` includes SIMDe directly and does not
link the full `cosmolike_dependencies` target.
