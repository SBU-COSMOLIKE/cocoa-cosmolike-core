#!/usr/bin/env bash
set -euo pipefail

prefix=${1:?Expected an absolute install prefix}
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
work=$(mktemp -d)
cd "$work"

fetch_source() {
  local name=$1 url=$2 sha=$3
  shift 3
  if [[ -n ${COSMOLIKE_SOURCE_CACHE:-} ]]; then
    cp "$COSMOLIKE_SOURCE_CACHE/$name" "$name"
  else
    curl --fail --location --retry 3 "$url" -o "$name"
  fi
  if [[ $(cmake -E sha256sum "$name" | awk '{print $1}') != "$sha" ]]; then
    echo "SHA-256 mismatch for $name from $url" >&2
    exit 1
  fi
  tar -xf "$name" "$@"
}

build_library() {
  local src=$1
  shift
  cmake -S "$src" -B "$src-build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON "$@"
  cmake --build "$src-build" --parallel 4
  cmake --install "$src-build"
}

if [[ $(uname -s) == Linux ]]; then
  provider=$(readelf -d /usr/lib64/libarpack.so |
    awk -F '[][]' '/NEEDED/ && $2 ~ /^libopenblas[po]?[.]so[.]0$/ {print $2}')
  blas="/usr/lib64/$provider"
  [[ -f "$blas" ]] || { echo "Cannot identify ARPACK's LP64 OpenBLAS dependency" >&2; exit 1; }
  nm -D --defined-only "$blas" > openblas-symbols
  for symbol in dgemm_ dgesdd_ openblas_set_num_threads; do
    grep -E " $symbol$" openblas-symbols
  done
  echo "ARPACK, Armadillo, BLAS and LAPACK will use $(readlink -f "$blas")"
  mkdir -p "$prefix/lib"
  ln -s "$blas" "$prefix/lib/libopenblas.so"
  ln -s "$blas" "$prefix/lib/liblapack.so"
  arma=(-Dopenblaso_LIBRARY=OFF -Dopenblasp_LIBRARY=OFF -Dopenblas_LIBRARY="$blas"
        -DOPENBLAS_PROVIDES_LAPACK=ON -DALLOW_FLEXIBLAS_LINUX=OFF)
  zlib=(-DZLIB_LIBRARY=/usr/lib64/libz.so -DZLIB_INCLUDE_DIR=/usr/include)
else
  sdk=$(xcrun --show-sdk-path)
  llvm_version=22.1.8
  llvm_source="llvm-project-$llvm_version.src"
  # The release archive contains both the OpenMP sources and their CMake modules.
  fetch_source "$llvm_source.tar.xz" \
    "https://github.com/llvm/llvm-project/releases/download/llvmorg-$llvm_version/$llvm_source.tar.xz" \
    922f1817a0df7b1489272d18134ee0087a8b068828f87ac63b9861b1a9965888 \
    "$llvm_source/openmp" "$llvm_source/cmake"
  python3 - "$llvm_source/openmp/runtime/src/kmp_runtime.cpp" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
source = path.read_text()
old = '"__KMP_REGISTERED_LIB_'
assert source.count(old) == 2
path.write_text(source.replace(old, '"__CL_KMP_REG_'))
PY
  cat > "$work/omp-exports.txt" <<'EOF'
_omp_*
_ompc_*
_kmp_*
_kmpc_*
___kmpc_*
_GOMP_*
_OMP_*
_KMP_*
EOF
  build_library "$llvm_source/openmp" \
    -DLLVM_COMMON_CMAKE_UTILS="$work/$llvm_source/cmake" \
    -DLIBOMP_ENABLE_SHARED=ON -DLIBOMP_LIB_NAME=libcosmolike_omp \
    -DLIBOMP_INSTALL_ALIASES=OFF -DLIBOMP_OMPT_SUPPORT=OFF -DLIBOMP_USE_HWLOC=OFF \
    -DLIBOMP_LDFLAGS="-Wl,-exported_symbols_list,$work/omp-exports.txt"
  private_omp="$prefix/lib/libcosmolike_omp.dylib"
  install_name_tool -id "$private_omp" "$private_omp"
  codesign --force --sign - "$private_omp"
  python3 "$script_dir/stage-macos-libraries.py" "$prefix" \
    libopenblas.dylib libarpack.dylib liblapack.dylib libgsl.dylib libgslcblas.dylib libfftw3.dylib
  export CMAKE_PREFIX_PATH="$prefix:$CMAKE_PREFIX_PATH"
  arma=(-DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON)
  zlib=(-DZLIB_LIBRARY="$sdk/usr/lib/libz.tbd" -DZLIB_INCLUDE_DIR="$sdk/usr/include")
fi

fetch_source armadillo.tar.xz \
  https://sourceforge.net/projects/arma/files/armadillo-12.8.4.tar.xz/download \
  558fe526b990a1663678eff3af6ec93f79ee128c81a4c8aef27ad328fae61138
build_library armadillo-12.8.4 "${arma[@]}"

fetch_source spdlog.tar.gz \
  https://github.com/gabime/spdlog/archive/v1.15.3.tar.gz \
  15a04e69c222eb6c01094b5c7ff8a249b36bb22788d72519646fb85feb267e67
build_library spdlog-1.15.3 -DSPDLOG_BUILD_SHARED=OFF -DSPDLOG_FMT_EXTERNAL=OFF \
  -DSPDLOG_BUILD_EXAMPLE=OFF -DSPDLOG_BUILD_TESTS=OFF -DSPDLOG_INSTALL=ON

fetch_source hdf5.tar.gz \
  https://github.com/HDFGroup/hdf5/releases/download/hdf5_1.14.6/hdf5-1.14.6.tar.gz \
  e4defbac30f50d64e1556374aa49e574417c9e72c6b1de7a4ff88c4b1bea6e9b
build_library hdf5-1.14.6 -DBUILD_SHARED_LIBS=ON -DBUILD_STATIC_LIBS=OFF \
  -DHDF5_ENABLE_PARALLEL=OFF -DHDF5_ENABLE_ROS3_VFD=OFF -DHDF5_ENABLE_HDFS=OFF \
  -DHDF5_ENABLE_NONSTANDARD_FEATURE_FLOAT16=OFF -DHDF5_ENABLE_SZIP_SUPPORT=OFF \
  -DHDF5_ENABLE_Z_LIB_SUPPORT=ON "${zlib[@]}" \
  -DHDF5_BUILD_CPP_LIB=OFF -DHDF5_BUILD_FORTRAN=OFF -DHDF5_BUILD_HL_LIB=OFF \
  -DHDF5_BUILD_TOOLS=OFF -DHDF5_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF

test -s "$prefix/lib/libspdlog.a"
grep -E '^#define H5_HAVE_FILTER_DEFLATE +1' "$prefix/include/H5pubconf.h"
