#pragma once
// Parser declarations only. The native build uses CARMA's real conversions.
#include <armadillo>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace carma {
template <typename T>
pybind11::array_t<T> col_to_arr(const arma::Col<T>&);
template <typename T>
pybind11::array_t<T> mat_to_arr(const arma::Mat<T>&);
template <typename T>
pybind11::array_t<T> cube_to_arr(const arma::Cube<T>&);
}
