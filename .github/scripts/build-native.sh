#!/usr/bin/env bash
set -euo pipefail

prefix=${1:?Expected an absolute install prefix}
work=$(mktemp -d)
cd "$work"

fetch_source() {
  local name=$1 url=$2 sha=$3
  curl --fail --location --retry 3 "$url" -o "$name"
  if [[ $(cmake -E sha256sum "$name" | awk '{print $1}') != "$sha" ]]; then
    echo "SHA-256 mismatch for $name from $url" >&2
    exit 1
  fi
  tar -xf "$name"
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
