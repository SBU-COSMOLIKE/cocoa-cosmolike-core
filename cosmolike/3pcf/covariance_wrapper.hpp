#ifndef COSMOLIKE_COVARIANCE_WRAPPER_3PCF_HPP
#define COSMOLIKE_COVARIANCE_WRAPPER_3PCF_HPP

#include <carma.h>
#include <armadillo>
#include "threepcf_wrapper.hpp"
#include <map>
#include <string>
#include <utility>
#include "covariance_3pcf.h"

namespace cosmolike_interface {

// Register the copying notebook API without the production submodule.
void bind_threepcf_covariance_notebook(pybind11::module_& module);

// Notebook twins of the covariance kernels of covariance_3pcf.h. Each
// copies its Armadillo inputs into C order, calls the kernel and
// returns an Armadillo container with the same physical axes.

// Returns K[field, field, r], the filtered pair correlations.
arma::Cube<double> filtered_pair_cpp_3pcf(
    const arma::Col<double>& ell, // [nell], angular multipoles
    const arma::Col<double>& ell_weights, // [nell], integration d ell
    const arma::Col<double>& radius, // [nr], separation in radians
    const arma::Mat<double>& filters, // [field,nell], Fourier filters
    const arma::Cube<double>& power // [field,field,nell], angular power
  );

// Returns the [row, row] weighted contraction of the responses.
arma::Mat<double> connected_gram_cpp_3pcf(
    const arma::Mat<double>& responses, // [row,node], halo responses
    const arma::Col<double>& weights // [node], nonnegative measure
  );

// Returns the [row, row] Gaussian covariance of the cubic aperture
// fields; pair and pair_zero must be symmetric, and each triplet label
// must lie in [0, nfield), with nfield the field-axis length of pair.
arma::Mat<double> gaussian_aperture_covariance_cpp_3pcf(
    const arma::Mat<int>& triplets, // [row,3], field labels
    const arma::Cube<double>& pair, // [field,field,r], pair correlations
    const arma::Mat<double>& pair_zero, // [field,field], at zero distance
    const arma::Col<double>& radial_weights // [nr], window-weighted area
  );

// Notebook calculations own all numerical input buffers. Each Armadillo
// column below stores a flattened C-order array, so no implicit matrix
// transpose can swap source, mass, or Fourier axes. The physics model,
// which Python prepares and owns through a separate object, stays
// immutable here.
class covariance_request_cpp_3pcf {
 public:
  covariance_request_cpp_3pcf(
    // validated arrays and scalars copied into this owner
    const covariance_input_3pcf& input,
    int nsource // full source-bin count, including bins not selected
  );
  // Copies are deleted: a copy's request would point into this object's maps.
  covariance_request_cpp_3pcf(
    const covariance_request_cpp_3pcf& // copying this owner is disabled
  ) = delete;
  covariance_request_cpp_3pcf& operator=(
    const covariance_request_cpp_3pcf& // assigning this owner is disabled
  ) = delete;
  // The packed C request; its pointers stay valid while this object lives.
  const covariance_input_3pcf& get() const;

 private:
  covariance_input_3pcf request;  // pointers into real/integer below
  std::map<std::string, arma::Col<double>> real; // owned real copies
  std::map<std::string, arma::Col<int>> integer; // owned integer copies
};

// Returns (mean, terms): mean[nrow], and a cube indexed
// (row, column, term) holding the six covariance families in the
// order covariance_3pcf.h documents. A request that
// covariance_physical_error_3pcf rejects, such as a model with a
// pixel window, goes to fail_interactive.
std::pair<arma::Col<double>, arma::Cube<double>> covariance_physical_cpp_3pcf(
  const physics_model_3pcf* model,          // immutable physical tables
  const covariance_request_cpp_3pcf& input  // owned covariance inputs
);

// Internal: the same result without a second domain check. The caller
// has already run covariance_physical_error_3pcf on this model and
// request: covariance_physical_cpp_3pcf above, or the notebook route
// of the Python binding. Hidden visibility keeps the symbol out of the
// shared library's exported interface.
__attribute__((visibility("hidden")))
std::pair<arma::Col<double>, arma::Cube<double>> covariance_validated_cpp_3pcf(
  const physics_model_3pcf* model, // immutable physical tables
  const covariance_request_cpp_3pcf& input // checked inputs
);

// Halo arrays keep C axis order: [redshift,mass], or
// [redshift,mass,k] for the NFW profile.
struct covariance_halo_tables_cpp_3pcf {
  explicit covariance_halo_tables_cpp_3pcf(
    size_t count,     // number of halo table samples
    size_t nk_profile // number of halo-profile wavenumbers
  )
    : sigma2(count), dndm(count), bias(count), concentration(count),
      profile(count*nk_profile) {}
  arma::Col<double> sigma2; // mass variance sigma^2(M,z), dimensionless
  arma::Col<double> dndm; // dn/dM in (Mpc/h)^-3 (Msun/h)^-1
  arma::Col<double> bias; // linear halo bias, dimensionless
  arma::Col<double> concentration; // Duffy et al. c(M,z), dimensionless
  arma::Col<double> profile; // NFW u(k|M,z), u(k=0) = 1
};

// Halo tables of one notebook request at the redshifts z. Unlike the
// physical covariance, a model with a pixel window is accepted;
// covariance_wrapper.cpp lists the refusals.
covariance_halo_tables_cpp_3pcf covariance_halos_cpp_3pcf(
  const physics_model_3pcf* model,          // read-only cosmology
  const covariance_request_cpp_3pcf& input, // owned halo quadratures
  const arma::Col<double>& z,               // redshift grid
  const arma::Col<double>& k_profile        // profile wavenumbers, h/Mpc
);

}
#endif
