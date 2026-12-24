#ifndef COSMOLIKE_STANDALONE_BINDINGS_HPP
#define COSMOLIKE_STANDALONE_BINDINGS_HPP

// Shared owning array inputs and registration declarations for the
// standalone Python module, which binds Cocoa in place of survey interfaces.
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
// NumPy handles strided input and conversion from ordinary Python sequences.
// The Armadillo result always owns its memory.
inline pybind11::array_t<double, pybind11::array::forcecast>
real_numeric_array(
    pybind11::handle input,
    std::string_view name)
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

inline arma::Col<double> owned_column(
    pybind11::handle input,
    std::string_view name)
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

inline arma::Mat<double> owned_matrix(
    pybind11::handle input,
    std::string_view name)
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

inline arma::Col<double> positive_column(
    const pybind11::handle input,
    std::string_view name
  )
{
  arma::Col<double> values = owned_column(input, name);
  if (0.0 >= values.min()) {
    throw pybind11::value_error(std::string(name) + " must be positive");
  }
  return values;
}

inline pybind11::array_t<double> array_result(const arma::Col<double>& values)
{
  pybind11::array_t<double> result(values.n_elem);
  std::copy_n(values.memptr(), values.n_elem, result.mutable_data());
  return result;
}

inline void check_theta(const int minimum = 1)
{
  if (Ntable.Ntheta < minimum ||
      !(0.0 < Ntable.vt[RANGE_MIN] &&
        Ntable.vt[RANGE_MAX] > Ntable.vt[RANGE_MIN])) {
    throw std::runtime_error("Initialize real-space angular binning first");
  }
}

void bind_standalone_samples(pybind11::module_& target);
void bind_standalone_optical(pybind11::module_& target);
void bind_standalone_physics(pybind11::module_& target);
void bind_standalone_cmb(pybind11::module_& target);
void bind_standalone_clusters(pybind11::module_& target);

} // namespace cosmolike_interface
#endif
