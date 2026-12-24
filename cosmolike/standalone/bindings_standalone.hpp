#ifndef COSMOLIKE_STANDALONE_BINDINGS_HPP
#define COSMOLIKE_STANDALONE_BINDINGS_HPP

// ---------------------------------------------------------------------------
// Copies of Python array inputs and the registration declarations of the
// pip module _cosmolike_core.
//
// Survey project modules compile this header too: pt_cfastpt_wrapper.cpp
// includes it without a condition, and its notebook branch calls
// owned_column. Nothing here depends on COSMOLIKE_STANDALONE_EXCEPTIONS.
//
// The file holds two kinds of declarations with different purposes:
//   - conversions at the Python boundary, called during each Python call:
//     real_numeric_array, owned_column, owned_matrix and positive_column
//     copy inputs before a C function runs, and array_result copies a
//     result after it. check_theta checks the angular binning;
//   - the bind_standalone_* functions, which register Python functions in
//     the pip module once, at import. The pip-only files of
//     cosmolike/standalone/ define them.
//
// carma.h comes before armadillo: CARMA sets the allocator that lets
// NumPy own Armadillo memory, and it refuses to compile in the other order.
// ---------------------------------------------------------------------------
#include <carma.h>
#include <algorithm>
#include <armadillo>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "cosmolike/structs.h"

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// Turn a Python input into a float64 NumPy array. NumPy handles strided
// input and conversion from ordinary Python sequences. A native-endian
// float64 array passes without a copy, so the result can be a strided
// view of the caller's memory, of any dimension. Numbers, lists, tuples
// and arrays of bool, integer or float type are accepted.
//
// Throws pybind11::type_error (TypeError) for text, objects, complex
// numbers or ragged lists, and when the conversion to float64 fails.
// ---------------------------------------------------------------------------
inline pybind11::array_t<double, pybind11::array::forcecast>
real_numeric_array(
    pybind11::handle input,  // Python object from the caller
    std::string_view name)   // argument name in the error messages
{
  const pybind11::array raw = pybind11::array::ensure(input);
  if (!raw ||
      std::string("biuf").find(raw.dtype().kind()) == std::string::npos) {
    throw pybind11::type_error(
        std::string(name) + " must contain real numeric values");
  }
  pybind11::array_t<double, pybind11::array::forcecast> array =
      pybind11::array_t<double, pybind11::array::forcecast>::ensure(raw);
  if (!array) {
    throw pybind11::type_error(
        std::string(name) + " must be convertible to float64");
  }
  return array;
}

// ---------------------------------------------------------------------------
// Copy a one-dimensional Python input into a new Armadillo column.
//
// The Armadillo result always owns its memory. Later changes to the NumPy
// array do not reach it, and the C code never holds a pointer into Python
// memory. The input itself is never modified.
//
// The loop reads entry i at byte offset i * strides(0), so slices such as
// x[::2], x[::-1] or a column of a 2-D array copy correctly. std::memcpy
// also reads values that are not aligned to 8 bytes.
//
// It runs on the calling thread before any OpenMP region and changes no
// model state or cache key. Throws:
//   - pybind11::type_error (TypeError), as real_numeric_array;
//   - pybind11::value_error (ValueError) when the input is not 1-D, is
//     empty or holds NaN or infinity.
// ---------------------------------------------------------------------------
inline arma::Col<double> owned_column(
    pybind11::handle input,  // Python sequence or NumPy array
    std::string_view name)   // argument name in the error messages
{
  pybind11::array_t<double, pybind11::array::forcecast> array =
      real_numeric_array(input, name);
  if (1 != array.ndim() || 0 == array.shape(0)) {
    throw pybind11::value_error(
        std::string(name) + " must be a nonempty 1D array");
  }
  arma::Col<double> result(array.shape(0));
  const char* data = reinterpret_cast<const char*>(array.data());
  for (pybind11::ssize_t i = 0; i < array.shape(0); ++i) {
    std::memcpy(&result(i), data + i*array.strides(0), sizeof(double));
  }
  if (!result.is_finite()) {
    throw pybind11::value_error(
        std::string(name) + " must contain finite values");
  }
  return result;
}

// ---------------------------------------------------------------------------
// Copy a two-dimensional Python input into a new Armadillo matrix of the
// same shape: rows = axis 0, columns = axis 1.
//
// NumPy may store the input in C order, in Fortran order or as a strided
// view. The loop reads entry (row, col) at byte offset
// row * strides(0) + col * strides(1) and fills Armadillo's column-major
// memory in order. Ownership, threading and cache keys are as in
// owned_column.
//
// An empty axis is accepted: callers check their own shapes. Throws
// TypeError as real_numeric_array, and ValueError when the input is not
// 2-D or holds NaN or infinity.
// ---------------------------------------------------------------------------
inline arma::Mat<double> owned_matrix(
    pybind11::handle input,  // Python sequence of rows or NumPy array
    std::string_view name)   // argument name in the error messages
{
  pybind11::array_t<double, pybind11::array::forcecast> array =
      real_numeric_array(input, name);
  if (2 != array.ndim()) {
    throw pybind11::value_error(std::string(name) + " must be a 2D array");
  }
  arma::Mat<double> result(array.shape(0), array.shape(1));
  const char* data = reinterpret_cast<const char*>(array.data());
  for (pybind11::ssize_t col = 0; col < array.shape(1); ++col) {
    for (pybind11::ssize_t row = 0; row < array.shape(0); ++row) {
      std::memcpy(&result(row, col),
          data + row*array.strides(0) + col*array.strides(1), sizeof(double));
    }
  }
  if (!result.is_finite()) {
    throw pybind11::value_error(
        std::string(name) + " must contain finite values");
  }
  return result;
}

// ---------------------------------------------------------------------------
// owned_column, then refuse an entry that is not above zero (ValueError).
// ---------------------------------------------------------------------------
inline arma::Col<double> positive_column(
    const pybind11::handle input,  // Python sequence or NumPy array
    std::string_view name          // argument name in the error messages
  )
{
  arma::Col<double> values = owned_column(input, name);
  if (0.0 >= values.min()) {
    throw pybind11::value_error(std::string(name) + " must be positive");
  }
  return values;
}

// ---------------------------------------------------------------------------
// Copy an Armadillo column into a new one-dimensional NumPy array of shape
// (n,), owned by Python. CARMA's col_to_arr would return shape (n, 1). It
// creates a Python object, so it runs with the GIL held, outside OpenMP
// regions.
//
// Parameters:
//   values - result column of a C++ wrapper
// ---------------------------------------------------------------------------
inline pybind11::array_t<double> array_result(const arma::Col<double>& values)
{
  pybind11::array_t<double> result(values.n_elem);
  std::copy_n(values.memptr(), values.n_elem, result.mutable_data());
  return result;
}

// ---------------------------------------------------------------------------
// Require the real-space angular binning of init_binning: at least minimum
// bins and 0 < theta_min < theta_max (Ntable.vt, radians). The cluster Y
// transform asks for 5 bins, the width of its derivative stencil. Throws
// std::runtime_error.
//
// Parameters:
//   minimum - fewest angular bins the caller needs
// ---------------------------------------------------------------------------
inline void check_theta(const int minimum = 1)
{
  if (Ntable.Ntheta < minimum ||
      !(0.0 < Ntable.vt[RANGE_MIN] &&
        Ntable.vt[RANGE_MAX] > Ntable.vt[RANGE_MIN])) {
    throw std::runtime_error("Initialize real-space angular binning first");
  }
}

// ---------------------------------------------------------------------------
// Registration functions of the pip module. PYBIND11_MODULE in
// module_standalone.cpp calls each one once, at import. Each adds a group
// of Python functions to target through guarded_scope: every function
// gets the thread guard, and every function that changes the model also
// invalidates the cached tables after a successful call.
//   - samples:  survey settings, n(z) samples, nuisance parameters,
//               FAST-PT tables from Python and baryon scenarios;
//   - optical:  angular spectra and correlations, scale-cut tools, HOD
//               and halo-model IA spectra, REPT spectra;
//   - physics:  background, matter power, variance, halo model, n(z)
//               and lensing efficiencies;
//   - cmb:      CMB lensing filters and spectra;
//   - clusters: cluster selection, abundance, kernels and spectra.
// A survey project never calls them: its interface.cpp registers its own
// functions.
// ---------------------------------------------------------------------------
void bind_standalone_samples(pybind11::module_& target);
void bind_standalone_optical(pybind11::module_& target);
void bind_standalone_physics(pybind11::module_& target);
void bind_standalone_cmb(pybind11::module_& target);
void bind_standalone_clusters(pybind11::module_& target);

} // namespace cosmolike_interface
#endif
