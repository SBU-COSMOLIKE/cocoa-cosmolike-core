#include <string_view>
#include "cosmolike/standalone/bindings_standalone.hpp"
#include "cosmolike/standalone/checks_standalone.hpp"
#include "cosmolike/cosmo3D_wrapper.hpp"
#include "cosmolike/cosmo2D_wrapper.hpp"
#include "cosmolike/cosmo2D_scuts_wrapper.hpp"
#include "cosmolike/halo_model/halo_wrapper.hpp"
#include "cosmolike/halo_model/halo_ia_wrapper.hpp"
#include "cosmolike/redshift_spline_wrapper.hpp"
#include "cosmolike/baryons_wrapper.hpp"
#include "cosmolike/pk_1loop/rept_wrapper.hpp"
#include "cosmolike/IA.h"
#include "cosmolike/cosmo2D.h"
#include "cosmolike/basics.h"
#include "cosmolike/bias.h"
#include "cosmolike/structs.h"
#include "cosmolike/cmb_data_vector/cosmo2D_cmb.h"
#include "cosmolike/cmb_data_vector/generic_interface_cmb.hpp"
#include "cosmolike/cmb_data_vector/cosmo2D_wrapper_cmb.hpp"
#include "cosmolike/cmb_data_vector/cosmo2D_scuts_wrapper_cmb.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <variant>

namespace py = pybind11;
// ---------------------------------------------------------------------------
// Matter, angular and CMB-lensing functions of the pip module
// _cosmolike_core. With module_standalone.cpp and clusters_standalone.cpp
// this file is the pip equivalent of a survey project's
// interface/interface.cpp. No survey project compiles it.
//
// A project interface.cpp binds the data vector of its likelihood. This
// file binds the single quantities behind it, so a notebook can evaluate
// one power spectrum, kernel or angular spectrum at a time:
//   - bind_standalone_physics: background, matter power, mass variance,
//     halo model, n(z) and lensing efficiencies;
//   - bind_standalone_optical: shear, galaxy-shear and clustering spectra
//     and correlations, scale-cut tools, HOD and halo-model IA spectra,
//     REPT spectra;
//   - bind_standalone_cmb: CMB lensing filters and spectra.
//
// Units, unless a docstring says otherwise: k in (c/H0)^-1, P in
// (c/H0)^3, distances in c/H0, masses in M_sun/h. The scale-cut
// responses take k in h/Mpc, and the k windows take kmax in h/Mpc at
// z = 0. Array results follow the axis order of each docstring, for
// example [ell, source bin, source bin].
//
// Each function first checks the tables it reads (the helpers below and
// the standalone:: checks), so a missing table or a bad input raises
// RuntimeError or ValueError before the C call.
// ---------------------------------------------------------------------------
namespace cosmolike_interface
{
using standalone::shear_projection;

namespace
{
// ---------------------------------------------------------------------------
// True when NumPy sees value as a 0-D array, such as a Python number or a
// NumPy scalar.
//
// Parameters:
//   value - Python argument
// ---------------------------------------------------------------------------
bool is_scalar(py::handle value)
{
  const py::array array = py::array::ensure(value);
  return array && 0 == array.ndim();
}

// ---------------------------------------------------------------------------
// Read one finite real number: a Python number or a 0-D array of bool,
// integer or float type. std::memcpy reads the double without assuming
// an aligned address. Throws TypeError for other shapes and types, and
// ValueError for NaN or infinity.
// ---------------------------------------------------------------------------
double scalar(
    py::handle value,              // Python argument
    const std::string_view name    // argument name in the error messages
  )
{
  py::array_t<double, py::array::forcecast> array =
      real_numeric_array(value, name);
  if (0 != array.ndim()) {
    throw py::type_error(std::string(name) + " must be a real scalar");
  }

  double result;
  std::memcpy(&result, array.data(), sizeof(result));
  standalone::finite(result, name);
  return result;
}

// Function-pointer types of the scalar and vector C++ readers that the
// bind_* helpers below pair. ScalarOne takes one value; ScalarAtA also
// takes a scale factor a, and ScalarAtBin a bin index. Each Vector* form
// takes a column and returns a column of the same length.
using Column = const arma::Col<double>&;
using ScalarOne = double(*)(double);
using VectorOne = arma::Col<double>(*)(Column);
using ScalarAtA = double(*)(double, double);
using VectorAtA = arma::Col<double>(*)(Column, double);
using ScalarAtBin = double(*)(double, int);
using VectorAtBin = arma::Col<double>(*)(Column, int);

// ---------------------------------------------------------------------------
// Call the scalar reader for a scalar input. Otherwise copy the input
// (owned_column) and call the vector reader.
//
// Returns:
//   a Python float, or a 1-D NumPy array of the input's length
// ---------------------------------------------------------------------------
py::object scalar_or_vector(
    py::handle input,                // number or 1-D array from Python
    const std::string_view name,     // argument name in the error messages
    ScalarOne scalar_function,       // reader for one value
    VectorOne vector_function        // reader for a column
  )
{
  if (is_scalar(input)) {
    return py::float_(scalar_function(scalar(input, name)));
  }
  return array_result(vector_function(owned_column(input, name)));
}

// ---------------------------------------------------------------------------
// scalar_or_vector for readers that also take one scale factor a.
// ---------------------------------------------------------------------------
py::object scalar_or_vector_at_a(
    py::handle input,                // number or 1-D array from Python
    const std::string_view name,     // argument name in the error messages
    double a,                        // scale factor
    ScalarAtA scalar_function,       // reader for one value
    VectorAtA vector_function        // reader for a column
  )
{
  if (is_scalar(input)) {
    return py::float_(scalar_function(scalar(input, name), a));
  }
  return array_result(vector_function(owned_column(input, name), a));
}

// ---------------------------------------------------------------------------
// scalar_or_vector for readers that also take one tomographic bin.
// ---------------------------------------------------------------------------
py::object scalar_or_vector_at_bin(
    py::handle input,                // number or 1-D array from Python
    const std::string_view name,     // argument name in the error messages
    int ni,                          // tomographic bin index
    ScalarAtBin scalar_function,     // reader for one value
    VectorAtBin vector_function      // reader for a column
  )
{
  if (is_scalar(input)) {
    return py::float_(scalar_function(scalar(input, name), ni));
  }
  return array_result(vector_function(owned_column(input, name), ni));
}

// ---------------------------------------------------------------------------
// Register a reader f(x) with m.def: the thread guard, and no cache
// invalidation, because a reader changes no model state.
//
// Python passes x (keyword name: axis) as a number or a 1-D array; None
// raises TypeError. A number returns a float, and an array returns a 1-D
// array of the same length. The C++ readers check their inputs.
//
// The registered function keeps the pointer axis for its error messages,
// so axis must outlive the module: the callers pass string literals.
// ---------------------------------------------------------------------------
void bind_one(
    standalone::guarded_scope& m,  // module with the call guards
    const char* name,              // Python function name
    const char* axis,              // keyword and error name of x
    const char* description,       // Python docstring
    ScalarOne sf,                  // reader for one value
    VectorOne vf                   // reader for a column
  )
{
  m.def(name, [axis, sf, vf](py::handle x) {
    return scalar_or_vector(x, axis, sf, vf);
  }, py::arg(axis).none(false), description);
}

// ---------------------------------------------------------------------------
// bind_one for readers f(x, a): x as in bind_one, and a one scale factor
// given as a number or a 0-D array (keyword a).
// ---------------------------------------------------------------------------
void bind_at_a(
    standalone::guarded_scope& m,  // module with the call guards
    const char* name,              // Python function name
    const char* axis,              // keyword and error name of x
    const char* description,       // Python docstring
    ScalarAtA sf,                  // reader for one value
    VectorAtA vf                   // reader for a column
  )
{
  m.def(name, [axis, sf, vf](py::handle x, py::handle a_input) {
    const double a = scalar(a_input, "a");
    return scalar_or_vector_at_a(x, axis, a, sf, vf);
  }, py::arg(axis).none(false), py::arg("a"), description);
}

// ---------------------------------------------------------------------------
// bind_one for readers f(x, ni): x as in bind_one, and ni an int bin index
// (keyword ni). noconvert refuses a float such as 1.0 with TypeError.
// ---------------------------------------------------------------------------
void bind_at_bin(
    standalone::guarded_scope& m,  // module with the call guards
    const char* name,              // Python function name
    const char* axis,              // keyword and error name of x
    const char* description,       // Python docstring
    ScalarAtBin sf,                // reader for one value
    VectorAtBin vf                 // reader for a column
  )
{
  m.def(name, [axis, sf, vf](py::handle x, int ni) {
    return scalar_or_vector_at_bin(x, axis, ni, sf, vf);
  }, py::arg(axis).none(false), py::arg("ni").noconvert(), description);
}

// ---------------------------------------------------------------------------
// The checks below throw std::runtime_error (RuntimeError) for a missing
// setup step and ValueError for an unsupported model choice.
//
// fourier_binning: require the Fourier band centers of
// init_binning_fourier or init_binning_fourier_ells.
// ---------------------------------------------------------------------------
void fourier_binning()
{
  if (!like.ell || 0 >= like.Ncl) {
    throw std::runtime_error("Initialize Fourier band centers first");
  }
}

// ---------------------------------------------------------------------------
// Require the source sample and all shear_nbin (shear_nbin + 1)/2 source
// pairs of init_ntomo_powerspectra.
// ---------------------------------------------------------------------------
void source_pairs()
{
  standalone::source();
  if (tomo.shear_Npowerspectra !=
      redshift.shear_nbin*(redshift.shear_nbin+1)/2) {
    throw std::runtime_error("Initialize tomographic power spectra first");
  }
}

// ---------------------------------------------------------------------------
// Require the lens sample and one clustering spectrum per lens bin.
// ---------------------------------------------------------------------------
void lens_pairs()
{
  standalone::lens();
  if (tomo.clustering_Npowerspectra != redshift.clustering_nbin) {
    throw std::runtime_error("Initialize tomographic power spectra first");
  }
}

// ---------------------------------------------------------------------------
// Require both samples, their pairs, and a galaxy-shear pair count between
// 0 and (lens bins) x (source bins).
// ---------------------------------------------------------------------------
void lens_source_pairs()
{
  lens_pairs();
  source_pairs();
  if (0 > tomo.ggl_Npowerspectra ||
      tomo.ggl_Npowerspectra > redshift.clustering_nbin*redshift.shear_nbin) {
    throw std::runtime_error("Initialize tomographic power spectra first");
  }
}

// ---------------------------------------------------------------------------
// Require the inputs of halo-model IA: the source sample, the inputs of
// the cold-matter variance at a = 1, power through the source support,
// and the IA HOD and red-fraction parameters of set_nuisance_ia_halo.
// ---------------------------------------------------------------------------
void check_ia_halo()
{
  standalone::source();
  standalone::variance(1.0, 1);
  standalone::power_redshift(zmax_source_photoz());
  if (!(10.0 <= nuisance.ia_hod[0] && 16.0 >= nuisance.ia_hod[0]) ||
      !(0.0 < nuisance.ia_hod[1]) || !(0.0 < nuisance.ia_red[1]) ||
      !(0.0 < nuisance.ia_red[3])) {
    throw std::runtime_error("Install halo-model IA and IA HOD parameters first");
  }
}

// ---------------------------------------------------------------------------
// standalone::hod, plus a positive galaxy concentration factor in every
// lens bin.
// ---------------------------------------------------------------------------
void check_hod()
{
  standalone::hod();
  for (int ni = 0; ni < redshift.clustering_nbin; ++ni) {
    standalone::positive(nuisance.gc[ni], "Galaxy concentration factor");
  }
}

// ---------------------------------------------------------------------------
// For a non-Limber request, require a non-Limber multipole cap
// (init_lmax_nonlimber) between 2 and INT_MAX/2.
//
// Parameters:
//   limber - true for a Limber projection, which needs no cap
// ---------------------------------------------------------------------------
void check_limber(bool limber)
{
  if (!limber && (2 > Ntable.LMAX_NOLIMBER ||
                  INT_MAX/2 < Ntable.LMAX_NOLIMBER)) {
    throw py::value_error("Invalid non-Limber multipole cap");
  }
}

// ---------------------------------------------------------------------------
// Check galaxy clustering: the background tables, lens pairs, tables
// through the lens support (and through nonlimber_zmax without Limber),
// and the one-loop bias terms. The HOD needs Limber and a complete HOD.
//
// Parameters:
//   limber - false for the non-Limber projection
// ---------------------------------------------------------------------------
void galaxy_projection(bool limber)
{
  standalone::projection();
  lens_pairs();
  standalone::projection_redshift(zmax_lens_photoz());
  standalone::bias_terms();
  check_limber(limber);
  if (!limber) {
    standalone::nonlimber_support(zmax_lens_photoz(), "Lens");
    standalone::projection_redshift(Ntable.NL_zmax);
  }
  if (include_HOD_GX) {
    if (!limber) {
      throw py::value_error("HOD clustering requires Limber projection");
    }
    check_hod();
  }
}

// ---------------------------------------------------------------------------
// Check galaxy-shear: galaxy_projection, the Limber shear checks and the
// lens-source pairs. The HOD needs NLA intrinsic alignments, and
// halo-model IA needs Limber and perturbative galaxy bias.
//
// Parameters:
//   limber - false for the non-Limber projection
// ---------------------------------------------------------------------------
void galaxy_shear_projection(bool limber)
{
  galaxy_projection(limber);
  shear_projection();
  if (!limber) {
    standalone::nonlimber_support(zmax_source_photoz(), "Source");
  }
  lens_source_pairs();
  if (include_HOD_GX && IA_MODEL_NLA != nuisance.IA_MODEL) {
    throw py::value_error("HOD galaxy-shear requires NLA");
  }
  if (include_halo_IA && (include_HOD_GX || !limber)) {
    throw py::value_error("Halo-model IA galaxy-shear requires Limber and perturbative galaxy bias");
  }
}

// ---------------------------------------------------------------------------
// Check the shear scale-cut responses: the Limber shear inputs without
// halo-model IA, and the angular binning in real space.
//
// Parameters:
//   realspace - true for the xi responses
// ---------------------------------------------------------------------------
void shear_response(bool realspace = false)
{
  shear_projection();
  if (include_halo_IA) {
    throw py::value_error("The scale-cut response requires include_halo_IA=0");
  }
  if (realspace) {
    check_theta();
  }
}

// ---------------------------------------------------------------------------
// Copy a multipole column and check it with standalone::multipoles.
//
// Parameters:
//   input - multipoles from Python
// ---------------------------------------------------------------------------
arma::Col<double> multipoles(py::handle input)
{
  arma::Col<double> ell = owned_column(input, "l");
  standalone::multipoles(ell);
  return ell;
}

// ---------------------------------------------------------------------------
// Check a k-window request: a finite kmax and keep_ir 0 or 1. A window
// (kmax > 0) needs perturbative galaxy bias for clustering, and no
// halo-model IA for shear. Throws ValueError.
// ---------------------------------------------------------------------------
void check_window(
    double kmax,   // window edge in h/Mpc at z = 0; kmax <= 0: no window
    int keep_ir,   // 1 keeps the power below kmax, 0 the power above
    bool gg,       // the spectra include galaxy clustering
    bool ia        // the spectra include shear and its IA
  )
{
  standalone::finite(kmax, "kmax");
  if (0 != keep_ir && 1 != keep_ir) {
    throw py::value_error("keep_ir must be 0 or 1");
  }
  if (0.0 < kmax && ((gg && include_HOD_GX) || (ia && include_halo_IA))) {
    throw py::value_error("The k window requires perturbative galaxy bias or IA for the selected probe");
  }
}

// ---------------------------------------------------------------------------
// HOD clustering has auto spectra only: refuse installed gg cross pairs
// (init_gg_cross_pairs) while the HOD is on. Throws ValueError.
// ---------------------------------------------------------------------------
void check_gg_cross()
{
  if (include_HOD_GX && 0 < gg_cross_npairs) {
    throw py::value_error("HOD clustering supports auto spectra only");
  }
}

// ---------------------------------------------------------------------------
// positive_column with at most INT_MAX entries. Throws ValueError.
// ---------------------------------------------------------------------------
arma::Col<double> bounded_positive_column(
    py::handle input,              // values from Python
    const std::string_view name    // argument name in the error messages
  )
{
  arma::Col<double> values = positive_column(input, name);
  if (INT_MAX < values.n_elem) {
    throw py::value_error(std::string(name) + " must be positive");
  }
  return values;
}

// ---------------------------------------------------------------------------
// Copy and check the kmax grid of the UV-fraction scale cuts: positive and
// strictly increasing, with 0 < alpha < 1. Throws ValueError.
// ---------------------------------------------------------------------------
arma::Col<double> scale_cut_grid(
    py::handle input,   // kmax grid in h/Mpc at z = 0
    double alpha        // largest allowed UV response fraction
  )
{
  arma::Col<double> kmax = bounded_positive_column(input, "kmax");
  if (!kmax.is_sorted("strictascend") || !(0.0 < alpha && 1.0 > alpha)) {
    throw py::value_error("Require strictly increasing kmax and 0 < alpha < 1");
  }
  return kmax;
}

// A positive wavenumber given either as one number or as a column.
using PositiveInput = std::variant<double, arma::Col<double>>;

// ---------------------------------------------------------------------------
// Read a positive k from Python: a 0-D input gives a double, anything else
// a bounded_positive_column. Throws TypeError or ValueError.
// ---------------------------------------------------------------------------
PositiveInput positive_input(
    py::handle value,              // number or 1-D array from Python
    const std::string_view name    // argument name in the error messages
  )
{
  const py::array_t<double, py::array::forcecast> input =
      real_numeric_array(value, name);
  if (0 == input.ndim()) {
    double x;
    std::memcpy(&x, input.data(), sizeof(x));
    standalone::positive(x, name);
    return x;
  }

  return bounded_positive_column(input, name);
}

// ---------------------------------------------------------------------------
// Require the background tables and a distance table that reaches
// z = 1090, the source redshift of CMB lensing. Throws std::runtime_error.
// ---------------------------------------------------------------------------
void cmb_projection()
{
  standalone::projection();
  if (1090.0 > cosmology.chi[0][Ntable.chi_nz-1]) {
    throw std::runtime_error("CMB lensing requires distances through z=1090");
  }
}

// ---------------------------------------------------------------------------
// Real-space CMB cross-correlations need the angular binning and the
// filters of init_cmb_cross_correlation. Throws std::runtime_error.
// ---------------------------------------------------------------------------
void check_cmb_filter()
{
  check_theta();
  if (0 >= cmb.lk_wxk[RANGE_MAX]) {
    throw std::runtime_error("Initialize the CMB cross-correlation filters first");
  }
}

// ---------------------------------------------------------------------------
// Check galaxy x CMB lensing: cmb_projection, the lens sample with tables
// through its support, and perturbative bias (no HOD).
// ---------------------------------------------------------------------------
void cmb_galaxy()
{
  cmb_projection();
  standalone::lens();
  standalone::projection_redshift(zmax_lens_photoz());
  if (get_include_HOD_GX()) {
    throw py::value_error("Galaxy-CMB convergence needs perturbative bias");
  }
  standalone::bias_terms();
}

// ---------------------------------------------------------------------------
// Check CMB lensing x shear: cmb_projection, the source sample with tables
// through its support, no halo-model IA, and the filters in real space.
//
// Parameters:
//   realspace - true for the angular correlation w_ks and its responses
// ---------------------------------------------------------------------------
void cmb_shear(bool realspace = false)
{
  cmb_projection();
  standalone::source();
  standalone::projection_redshift(zmax_source_photoz());
  if (get_include_halo_IA()) {
    throw py::value_error("CMB shear does not support halo-model IA");
  }
  if (realspace) {
    check_cmb_filter();
  }
}

// ---------------------------------------------------------------------------
// Refuse a CMB multipole that is not finite or is negative; l = 0 is
// allowed here. Throws ValueError.
//
// Parameters:
//   ell - multipole
// ---------------------------------------------------------------------------
void cmb_multipole(double ell)
{
  standalone::finite(ell, "l");
  if (0.0 > ell) {
    throw py::value_error("l must be nonnegative");
  }
}

// ---------------------------------------------------------------------------
// Copy a CMB multipole column: entries >= 0, at most INT_MAX of them.
// Throws TypeError or ValueError.
//
// Parameters:
//   values - multipoles from Python
// ---------------------------------------------------------------------------
arma::Col<double> cmb_multipoles(py::handle values)
{
  arma::Col<double> ell = owned_column(values, "l");
  if (0.0 > ell.min() || INT_MAX < ell.n_elem) {
    throw py::value_error("Multipoles must be nonnegative");
  }
  return ell;
}

// ---------------------------------------------------------------------------
// Python init_cmb_cross_correlation: install the multipole range, the
// Gaussian beam and the optional pixel window of the CMB filters.
//
// pixel_window[l] is the window at integer multipole l and must cover
// 0 to lmax. The function copies it into cmb.healpixwin, replacing the
// previous window, and draws a new cmb.random. Refused (ValueError):
// lmin < 0, lmax < lmin, lmax >= INT_MAX, a negative or nonfinite FWHM,
// and a window shorter than lmax + 1.
// ---------------------------------------------------------------------------
void set_cmb_filters(
    int lmin,          // lowest multipole of the filters
    int lmax,          // highest multipole of the filters
    double fwhm,       // beam FWHM in arcmin, stored in radians
    py::object window  // pixel window per multipole, or None for none
  )
{
  standalone::finite(fwhm, "fwhm");
  if (0 > lmin || lmax < lmin || INT_MAX <= lmax || 0.0 > fwhm) {
    throw py::value_error("Require 0 <= lmin <= lmax and a nonnegative beam FWHM");
  }

  arma::Col<double> values;
  if (!window.is_none()) {
    values = owned_column(window, "pixel_window");
    if (INT_MAX < values.n_elem ||
        values.n_elem <= static_cast<arma::uword>(lmax)) {
      throw py::value_error("The pixel window must cover multipoles 0 through lmax");
    }
  }

  double* copy = nullptr;
  if (!values.is_empty()) {
    copy = static_cast<double*>(std::malloc(values.n_elem*sizeof(double)));
    if (!copy) {
      throw std::bad_alloc();
    }
    std::copy_n(values.memptr(), values.n_elem, copy);
  }

  std::free(cmb.healpixwin);
  cmb.healpixwin = copy;
  cmb.healpixwin_ncls = static_cast<int>(values.n_elem);
  cmb.fwhm = fwhm*ARCMIN_TO_RAD;
  cmb.lk_wxk[RANGE_MIN] = lmin;
  cmb.lk_wxk[RANGE_MAX] = lmax;
  cmb.random = cosmolike_next_tag();
}
}

// ---------------------------------------------------------------------------
// Check cosmic shear (declared in checks_standalone.hpp).
//   - Limber: background tables, all source pairs, tables through the
//     source support, and the Python IA table for TATT with IA_code = 1;
//     halo-model IA needs NLA and its own inputs (check_ia_halo);
//   - non-Limber (FKEM) also: no halo-model IA, a non-Limber multipole
//     cap between 2 and the real-space lmax (and INT_MAX/2), tables
//     through nonlimber_zmax, source support up to nonlimber_zmax and on
//     the FKEM grid, finite mean source redshifts, and the k window off.
// Throws ValueError or RuntimeError.
// ---------------------------------------------------------------------------
void standalone::shear_projection(bool limber)
{
  standalone::projection();
  source_pairs();
  standalone::projection_redshift(zmax_source_photoz());
  standalone::ia_tables();
  if (!limber && include_halo_IA) {
    throw py::value_error("Non-Limber shear requires include_halo_IA=0");
  }
  if (include_halo_IA) {
    if (IA_MODEL_NLA != nuisance.IA_MODEL) {
      throw py::value_error("Halo-model IA requires NLA");
    }
    check_ia_halo();
  }
  if (limber) {
    return;
  }

  if (2 > Ntable.LMAX_NOLIMBER || INT_MAX/2 < Ntable.LMAX_NOLIMBER ||
      Ntable.LMAX_NOLIMBER > Ntable.LMAX) {
    throw py::value_error("Invalid non-Limber shear multipole cap");
  }
  standalone::projection_redshift(Ntable.NL_zmax);
  const double zmax = zmax_ss_limber();
  if (!std::isfinite(zmax) || zmax > Ntable.NL_zmax) {
    throw py::value_error("Shear support exceeds nonlimber_zmax");
  }
  if (1./(1. + zmax) >= ss_fkem_amax()) {
    throw py::value_error("No source support on the FKEM shear grid");
  }
  for (int b = 0; b < redshift.shear_nbin; ++b) {
    const double mean = zmean_source(b);
    if (!std::isfinite(mean) || 0. > mean) {
      throw py::value_error("Invalid mean source redshift");
    }
  }
  if (0 != gg_kwin.active) {
    throw py::value_error("Non-Limber shear requires the k window to be off");
  }
}

// ---------------------------------------------------------------------------
// Register the readers of background, matter power, mass variance, halo
// model, n(z) and lensing efficiencies. All use def: none changes the
// model. Most take a number or a 1-D array and return a float or a 1-D
// array of the same length (bind_one, bind_at_a, bind_at_bin).
//
// Units: a is the scale factor; k in (c/H0)^-1; P in (c/H0)^3; chi in
// c/H0; masses in M_sun/h; the Gaussian radius R in Mpc/h. C_gs_tomo
// (with the non-Limber correction) and C_gg_cross_tomo (Limber or not,
// as init_adopt_limber_gg selects) return [ell, bin, bin] arrays.
//
// Parameters:
//   target - the pip module
// ---------------------------------------------------------------------------
void bind_standalone_physics(py::module_& target)
{
  standalone::guarded_scope m{target};
  using Column = const arma::Col<double>&;

  bind_one(m, "growfac", "a", "Linear growth factor D(a), dimensionless.",
      [](double a) {
        standalone::growth();
        standalone::scale(a);
        return growfac_cpp(a);
      },
      growfac_vec_cpp);
  bind_at_a(m, "p_lin", "k",
      "Linear matter power. k in (c/H0)^-1, P in (c/H0)^3.",
      [](double k, double a) {
        standalone::linear_power();
        standalone::scale(a);
        standalone::wavenumber(k);
        return p_lin_cpp(k, a);
      }, p_lin_vec_cpp);
  bind_at_a(m, "Pdelta", "k",
      "Run-mode matter power. k in (c/H0)^-1, P in (c/H0)^3.",
      [](double k, double a) {
        standalone::power();
        standalone::scale(a);
        standalone::wavenumber(k);
        return Pdelta_cpp(k, a);
      }, Pdelta_vec_cpp);
  bind_one(m, "chi", "a", "Comoving distance in c/H0 units.",
      py::overload_cast<double>(&chi_cpp), py::overload_cast<Column>(&chi_cpp));
  bind_one(m, "a_chi", "chi",
      "Scale factor at comoving distance chi in c/H0 units.",
      py::overload_cast<double>(&a_chi_cpp),
      py::overload_cast<Column>(&a_chi_cpp));
  bind_one(m, "f_K", "chi", "Comoving angular diameter distance in c/H0 units.",
      py::overload_cast<double>(&f_K_cpp), py::overload_cast<Column>(&f_K_cpp));
  bind_one(m, "hoverh0", "a", "H(a)/H0.",
      py::overload_cast<double>(&hoverh0_cpp),
      py::overload_cast<Column>(&hoverh0_cpp));

  const auto variance_binding = [](
      py::handle M, py::handle a_input, int field) {
    const double a = scalar(a_input, "a");
    if (is_scalar(M)) {
      return py::object(py::float_(sigma2_field_cpp(scalar(M, "M"), a, field)));
    }
    return py::object(array_result(
        sigma2_field_cpp(owned_column(M, "M"), a, field)));
  };
  for (const char* name : {"sigma2_field", "sigma2"}) {
    m.def(name, variance_binding, py::arg("M").none(false), py::arg("a") = 1.0,
        py::arg("field") = 0,
        "Top-hat variance, mass in M_sun/h, field 0 = matter, 1 = cb.");
  }
  bind_at_a(m, "sigma2_gauss", "R",
      "Gaussian-window variance, radius R in Mpc/h.",
      py::overload_cast<double, double>(&sigma2_gauss_cpp),
      py::overload_cast<Column, double>(&sigma2_gauss_cpp));
  m.def("bihalofit_background", [](py::handle a) {
    return bihalofit_background_cpp(scalar(a, "a"));
  }, py::arg("a"),
      "Return (R_NL in Mpc/h, n_eff, sigma8) at scale factor a.");

  m.def("get_binning_fourier_space", []() {
    if (!like.ell || 0 >= like.Ncl) {
      throw std::runtime_error("Initialize Fourier binning first");
    }
    return array_result(get_binning_fourier_space());
  }, "Fourier bin centers.");
  m.def("C_gs_tomo", [](py::handle l) {
    arma::Cube<double> values = C_gs_tomo_cpp(owned_column(l, "l"));
    return carma::cube_to_arr(values);
  }, py::arg("l"),
      "C_l^gs (ell, lens, source), including the non-Limber correction.");
  m.def("C_gg_cross_tomo", [](py::handle l) {
    arma::Cube<double> values = C_gg_cross_tomo_cpp(owned_column(l, "l"));
    return carma::cube_to_arr(values);
  }, py::arg("l"),
     "C_l^gg (ell, lens, lens), autos and selected symmetric cross pairs. "
     "init_adopt_limber_gg selects Limber (1) or non-Limber (0).");

  bind_at_a(m, "hb1nu", "nu", "Linear halo bias at peak height nu.",
      py::overload_cast<double,double>(&hb1nu_cpp),
      py::overload_cast<Column,double>(&hb1nu_cpp));
  bind_at_a(m, "fnu", "nu",
      "Halo multiplicity function at peak height nu, 0 < a < 1.",
      py::overload_cast<double,double>(&fnu_cpp),
      py::overload_cast<Column,double>(&fnu_cpp));
  bind_at_a(m, "conc", "m", "Halo concentration, mass m in M_sun/h.",
      py::overload_cast<double,double>(&conc_cpp),
      py::overload_cast<Column,double>(&conc_cpp));
  m.def("dlognudlogm", [](py::handle M, py::handle a_input) {
    const double a = scalar(a_input, "a");
    return scalar_or_vector_at_a(M, "M", a,
        py::overload_cast<double, double>(&dlognudlogm_cpp),
        py::overload_cast<Column, double>(&dlognudlogm_cpp));
  }, py::arg("M"), py::arg("a") = 1.0,
      "Peak height log mass slope, M in M_sun/h.");
  bind_one(m, "bias_norm", "a", "Bias-weighted halo multiplicity integral.",
      py::overload_cast<double>(&bias_norm_cpp),
      py::overload_cast<Column>(&bias_norm_cpp));
  m.def("u_nfw_c", [](
      py::handle c_input, py::handle k, py::handle mass,
      py::handle a_input) -> py::object {
    const double c = scalar(c_input, "c");
    const double a = scalar(a_input, "a");
    if (is_scalar(mass)) {
      const double M = scalar(mass, "m");
      if (is_scalar(k)) {
        return py::float_(u_nfw_c_cpp(c, scalar(k, "k"), M, a));
      }
      return array_result(u_nfw_c_cpp(c, owned_column(k, "k"), M, a));
    }
    const double wave = scalar(k, "k");
    return array_result(u_nfw_c_cpp(c, wave, owned_column(mass, "m"), a));
  }, py::kw_only(),
      py::arg("c"), py::arg("k"), py::arg("m"), py::arg("a"),
      "NFW Fourier transform, k in (c/H0)^-1 and m in M_sun/h. Vectorize over k or m.");
  m.def("ngal", [](int ni, py::handle a) {
    if (is_scalar(a)) {
      return py::object(py::float_(ngal_cpp(ni, scalar(a, "a"))));
    }
    return py::object(array_result(ngal_cpp(ni, owned_column(a, "a"))));
  }, py::arg("ni").noconvert(), py::arg("a"),
      "HOD galaxy density in (c/H0)^-3.");
  m.def("bgal", [](int ni, py::handle a) {
    if (is_scalar(a)) {
      return py::object(py::float_(bgal_cpp(ni, scalar(a, "a"))));
    }
    return py::object(array_result(bgal_cpp(ni, owned_column(a, "a"))));
  }, py::arg("ni").noconvert(), py::arg("a"), "HOD galaxy bias.");

  bind_at_bin(m, "zdistr_photoz", "z", "Source n(z) per unit redshift.",
      py::overload_cast<double,int>(&zdistr_photoz_cpp),
      py::overload_cast<Column,int>(&zdistr_photoz_cpp));
  bind_at_bin(m, "pf_photoz", "z", "Lens n(z) per unit redshift.",
      py::overload_cast<double,int>(&pf_photoz_cpp),
      py::overload_cast<Column,int>(&pf_photoz_cpp));
  bind_at_bin(m, "g_tomo", "a", "Source lensing efficiency.",
      py::overload_cast<double,int>(&g_tomo_cpp),
      py::overload_cast<Column,int>(&g_tomo_cpp));
  bind_one(m, "g_cmb", "a", "CMB lensing efficiency.",
      py::overload_cast<double>(&g_cmb_cpp),
      py::overload_cast<Column>(&g_cmb_cpp));
  m.def("zmean_source", []() { return array_result(zmean_source_cpp()); },
      "Mean redshift of each source bin with the current photo-z shifts: "
      "the shifted first moment divided by the shifted normalization, "
      "integrated over z >= 0. A shifted bin with no finite mean there "
      "raises ValueError.");
  m.def("zmean_lens", []() { return array_result(zmean_lens_cpp()); },
      "Mean redshift of each lens bin with the current photo-z shift dz "
      "and stretch. The stretch acts about the fiducial mean m, so the "
      "mean is m + dz while the moved bin stays at z >= 0; a bin clipped "
      "at z = 0 is renormalized, and a bin with no support left raises "
      "ValueError. The fiducial stretch pivot never changes.");
  m.def("baryon_ratio", [](py::handle k, py::handle a) -> py::object {
    if (is_scalar(a)) {
      const double scale = scalar(a, "a");
      return scalar_or_vector_at_a(k, "k", scale,
          py::overload_cast<double, double>(&baryon_ratio_cpp),
          py::overload_cast<Column, double>(&baryon_ratio_cpp));
    }
    const arma::Col<double> scales = owned_column(a, "a");
    if (is_scalar(k)) {
      return array_result(baryon_ratio_cpp(scalar(k, "k"), scales));
    }
    arma::Mat<double> values = baryon_ratio_cpp(owned_column(k, "k"), scales);
    return carma::mat_to_arr(values);
  }, py::arg("k"), py::arg("a"),
      "P_hydro/P_DMO, k in (c/H0)^-1. For two vectors returns (len(k), len(a)).");
}

// ---------------------------------------------------------------------------
// Register the angular two-point functions and the halo-model spectra:
//   - xi_pm_tomo, w_gammat_tomo and w_gg_tomo at the init_binning angles,
//     Limber or not as the init_adopt_limber_* switches select;
//   - the Limber spectra C_ss, C_gs and C_gg in a scalar form (one l and
//     the bin indices) and an array form (many l) that returns
//     [ell, bin, bin]; C_ss_tomo and C_gg_tomo add the non-Limber terms;
//   - the scale-cut responses dlnxi_*, dlnC_* and rf_*, with k in h/Mpc;
//   - the k windows and UV-fraction scale cuts, kmax in h/Mpc at z = 0;
//   - set_HOD and set_nuisance_hod, with p_gm and p_gg of the HOD;
//   - set_nuisance_ia_halo and the ia_* halo-model IA spectra;
//   - rept_spectra, the REPT one-loop notebook spectra.
// The set_* functions are mutators; the others use def. Bin indices are
// noconvert: a float such as 1.0 raises TypeError.
//
// Parameters:
//   target - the pip module
// ---------------------------------------------------------------------------
void bind_standalone_optical(py::module_& target)
{
  standalone::guarded_scope m{target};
  m.def("get_binning_real_space", []() {
    check_theta();
    return array_result(get_binning_real_space());
  }, "Area-weighted angular-bin centers in arcmin.");

  const auto gs_pairs = []() {
    lens_source_pairs();
    return gs_bins();
  };
  m.def("get_gs_redshift_bins", gs_pairs,
      "Galaxy-shear pairs [lens bin, source bin].");
  m.def("gs_bins", gs_pairs, "Galaxy-shear pairs [lens bin, source bin].");

  m.def("xi_pm_tomo", []() {
    standalone::shear_projection(1 == like.adopt_limber[2]);
    check_theta();
    return xi_pm_tomo_cpp();
  }, "Shear xi+ and xi- [theta, source bin, source bin].");
  m.def("w_gammat_tomo", []() {
    galaxy_shear_projection(like.adopt_limber[1]);
    check_theta();
    return w_gammat_tomo_cpp();
  }, "Galaxy-shear correlation [theta, lens bin, source bin].");
  m.def("w_gg_tomo", []() {
    galaxy_projection(like.adopt_limber[0]);
    check_theta();
    return w_gg_tomo_cpp();
  }, "Galaxy auto-correlations [theta, lens bin, lens bin].");

  m.def("C_ss_tomo_limber", [](double l, int ni, int nj) {
    shear_projection();
    standalone::positive(l, "l");
    standalone::bin(ni, redshift.shear_nbin);
    standalone::bin(nj, redshift.shear_nbin);
    return C_ss_tomo_limber_cpp(l, ni, nj);
  }, py::arg("l"), py::arg("ni").noconvert(), py::arg("nj").noconvert(),
     "Shear E/B angular power at one multipole and source pair.");
  m.def("C_ss_tomo_limber", [](py::handle l) {
    shear_projection();
    return C_ss_tomo_limber_cpp(multipoles(l));
  }, py::arg("l"),
      "Shear EE and BB [ell, source bin, source bin], upper triangle.");
  m.def("get_shear_quadrature_nodes", &get_shear_quadrature_nodes,
        "Number of nodes used for the last full shear quadrature.");
  m.def("C_ss_tomo", [](py::handle l) {
    standalone::shear_projection(false);
    return C_ss_tomo_cpp(multipoles(l));
  }, py::arg("l"),
     "FKEM shear EE and BB [ell, source bin, source bin], upper triangle.");

  m.def("C_gs_tomo_limber", [](double l, int nl, int ns) {
    galaxy_shear_projection(true);
    standalone::positive(l, "l");
    standalone::bin(nl, redshift.clustering_nbin);
    standalone::bin(ns, redshift.shear_nbin);
    if (0 == tomo.ggl_Npowerspectra) {
      return 0.0;
    }
    return C_gs_tomo_limber_cpp(l, nl, ns);
  }, py::arg("l"), py::arg("nl").noconvert(), py::arg("ns").noconvert());
  m.def("C_gs_tomo_limber", [](py::handle l) {
    galaxy_shear_projection(true);
    arma::Col<double> ell = multipoles(l);
    if (0 == tomo.ggl_Npowerspectra) {
      return arma::Cube<double>(ell.n_elem, redshift.clustering_nbin,
                                redshift.shear_nbin, arma::fill::zeros);
    }
    return C_gs_tomo_limber_cpp(ell);
  }, py::arg("l"), "Galaxy-shear angular power [ell, lens bin, source bin].");

  m.def("C_gg_tomo_limber", [](double l, int nz) {
    galaxy_projection(true);
    standalone::positive(l, "l");
    standalone::bin(nz, redshift.clustering_nbin);
    return C_gg_tomo_limber_cpp(l, nz);
  }, py::arg("l"), py::arg("nz").noconvert());
  m.def("C_gg_tomo_limber", [](py::handle l) {
    galaxy_projection(true);
    return C_gg_tomo_limber_cpp(multipoles(l));
  }, py::arg("l"), "Limber galaxy auto-power [ell, lens bin, lens bin].");
  m.def("C_gg_tomo", [](py::handle l) {
    galaxy_projection(false);
    return C_gg_tomo_cpp(multipoles(l));
  }, py::arg("l"), "Galaxy auto-power including the non-Limber correction.");

  m.def("dlnxi_dlnk_pm_tomo_limber", [](py::handle k) {
    shear_response(true);
    if (is_scalar(k)) {
      const double value = scalar(k, "k [h/Mpc]");
      standalone::positive(value, "k [h/Mpc]");
      return dlnxi_dlnk_pm_tomo_limber_cpp(value);
    }
    return dlnxi_dlnk_pm_tomo_limber_cpp(
        bounded_positive_column(k, "k [h/Mpc]"));
  }, py::arg("k"), "Logarithmic xi response to power at k [h/Mpc].");
  m.def("rf_xi_tomo_limber", [](double k, int nt, int ni, int nj) {
    shear_response(true);
    standalone::positive(k, "k [h/Mpc]");
    standalone::bin(nt, Ntable.Ntheta);
    standalone::bin(ni, redshift.shear_nbin);
    standalone::bin(nj, redshift.shear_nbin);
    return RF_xi_tomo_limber_cpp(k, nt, ni, nj);
  }, py::kw_only(),
      py::arg("k"), py::arg("nt").noconvert(), py::arg("ni").noconvert(),
     py::arg("nj").noconvert(),
         "Cumulative absolute xi response up to k [h/Mpc].");
  m.def("rf_xi_tomo_limber", [](py::handle k) {
    shear_response(true);
    return RF_xi_tomo_limber_cpp(bounded_positive_column(k, "k [h/Mpc]"));
  }, py::arg("k"));

  m.def("dlnC_ss_dlnk_tomo_limber", [](double k, double l, int ni, int nj) {
    shear_response();
    standalone::positive(k, "k [h/Mpc]");
    standalone::positive(l, "l");
    standalone::bin(ni, redshift.shear_nbin);
    standalone::bin(nj, redshift.shear_nbin);
    return dlnC_ss_dlnk_tomo_limber_cpp(k, l, ni, nj);
  }, py::kw_only(),
      py::arg("k"), py::arg("l"), py::arg("ni").noconvert(),
      py::arg("nj").noconvert());
  m.def("dlnC_ss_dlnk_tomo_limber", [](py::handle k, py::handle l) {
    shear_response();
    return dlnC_ss_dlnk_tomo_limber_cpp(
        bounded_positive_column(k,"k [h/Mpc]"), multipoles(l));
  }, py::arg("k"), py::arg("l"),
      "Logarithmic shear E/B power response on k and ell grids.");
  m.def("rf_C_ss_tomo_limber", [](double k, double l, int ni, int nj) {
    shear_response();
    standalone::positive(k, "k [h/Mpc]");
    standalone::positive(l, "l");
    standalone::bin(ni, redshift.shear_nbin);
    standalone::bin(nj, redshift.shear_nbin);
    return RF_C_ss_tomo_limber_cpp(k, l, ni, nj);
  }, py::kw_only(),
      py::arg("k"), py::arg("l"), py::arg("ni").noconvert(),
      py::arg("nj").noconvert());
  m.def("rf_C_ss_tomo_limber", [](py::handle k, py::handle l) {
    shear_response();
    return RF_C_ss_tomo_limber_cpp(
        bounded_positive_column(k,"k [h/Mpc]"), multipoles(l));
  }, py::arg("k"), py::arg("l"),
      "Cumulative absolute shear E/B power response.");

  m.def("C_gg_kwindow_tomo", [](double kmax, int keep_ir) {
    galaxy_projection(like.adopt_limber[0]);
    fourier_binning();
    check_gg_cross();
    check_window(kmax, keep_ir, true, false);
    return C_gg_kwindow_tomo_cpp(kmax, keep_ir);
  }, py::arg("kmax"), py::arg("keep_ir")=1,
     "Galaxy angular spectra with IR/UV window, kmax in h/Mpc at z=0.");
  m.def("C_gg_kwindow_white_noise", [](double kmax) {
    galaxy_projection(like.adopt_limber[0]);
    fourier_binning();
    check_gg_cross();
    standalone::positive(kmax, "kmax");
    check_window(kmax, 1, true, false);
    return C_gg_kwindow_white_noise_cpp(kmax);
  }, py::arg("kmax"),
      "Low-rank galaxy clustering white-noise window correction.");
  m.def("C_gg_kwindow_tomo_ells", [](
      double kmax, int keep_ir, py::handle ells) {
    galaxy_projection(like.adopt_limber[0]);
    check_gg_cross();
    check_window(kmax, keep_ir, true, false);
    return C_gg_kwindow_tomo_ells_cpp(kmax, keep_ir, multipoles(ells));
  }, py::arg("kmax"), py::arg("keep_ir"), py::arg("ells"));
  m.def("gg_scale_cuts_tomo", [](py::handle kmax, double alpha) {
    galaxy_projection(like.adopt_limber[0]);
    fourier_binning();
    check_gg_cross();
    check_window(1.0, 1, true, false);
    return gg_scale_cuts_tomo_cpp(scale_cut_grid(kmax, alpha), alpha);
  }, py::arg("kmax"), py::arg("alpha")=0.05);
  m.def("C_ss_kwindow_tomo", [](double kmax, int keep_ir) {
    shear_projection();
    fourier_binning();
    check_window(kmax, keep_ir, false, true);
    return C_ss_kwindow_tomo_cpp(kmax, keep_ir);
  }, py::arg("kmax"), py::arg("keep_ir")=1,
     "Windowed shear EE angular spectra [source pair, ell].");
  m.def("ss_scale_cuts_tomo", [](py::handle kmax, double alpha) {
    shear_projection();
    fourier_binning();
    check_window(1.0, 1, false, true);
    return ss_scale_cuts_tomo_cpp(scale_cut_grid(kmax, alpha), alpha);
  }, py::arg("kmax"), py::arg("alpha")=0.05);
  m.def("C_gs_kwindow_tomo", [](double kmax, int keep_ir) {
    galaxy_shear_projection(like.adopt_limber[1]);
    fourier_binning();
    if (0 == tomo.ggl_Npowerspectra) {
      throw std::runtime_error("No galaxy-shear pairs selected");
    }
    check_window(kmax, keep_ir, true, true);
    return C_gs_kwindow_tomo_cpp(kmax, keep_ir);
  }, py::arg("kmax"), py::arg("keep_ir")=1,
     "Windowed galaxy-shear angular spectra [galaxy-shear pair, ell].");
  m.def("gs_scale_cuts_tomo", [](py::handle kmax, double alpha) {
    galaxy_shear_projection(like.adopt_limber[1]);
    fourier_binning();
    if (0 == tomo.ggl_Npowerspectra) {
      throw std::runtime_error("No galaxy-shear pairs selected");
    }
    check_window(1.0, 1, true, true);
    return gs_scale_cuts_tomo_cpp(scale_cut_grid(kmax, alpha), alpha);
  }, py::arg("kmax"), py::arg("alpha")=0.05);
  m.def("w_gg_kwindow_tomo", [](double kmax, int keep_ir) {
    galaxy_projection(like.adopt_limber[0]);
    check_theta();
    check_window(kmax, keep_ir, true, false);
    return w_gg_kwindow_tomo_cpp(kmax, keep_ir);
  }, py::arg("kmax"), py::arg("keep_ir")=1,
      "Windowed galaxy correlations [lens bin, theta].");
  m.def("w_gg_scale_cuts_tomo", [](py::handle kmax, double alpha) {
    galaxy_projection(like.adopt_limber[0]);
    check_theta();
    check_window(1.0, 1, true, false);
    return w_gg_scale_cuts_tomo_cpp(scale_cut_grid(kmax, alpha), alpha);
  }, py::arg("kmax"), py::arg("alpha")=0.05);

  m.mutate("set_HOD", [](int ni) {
    standalone::lens();
    standalone::variance(1.0, 1);
    standalone::power_redshift(std::max(
        redshift.clustering_zdist_zall[RANGE_MAX], zmax_lens_photoz()));
    set_HOD_cpp(ni);
  }, py::arg("ni").noconvert(),
     "Install the built-in Coupon et al. 2012 HOD for lens bins 0-4. This "
     "also sets the concentration factor of the bin to 1 and replaces its "
     "linear bias b1 with the mean bias of the HOD.");
  m.mutate("set_nuisance_hod", [](int ni, py::handle hod, double gc) {
    arma::Col<double> params = owned_column(hod,"hod");
    set_nuisance_hod_cpp(ni, params, gc);
  }, py::arg("ni").noconvert(), py::arg("hod"), py::arg("gc"),
     "Install HOD {lgMmin, sigma_lgM, lgM1, lgM0, alpha, f_c} and satellite concentration factor gc.");

  m.def("p_gm", [](py::handle k, double a, int ni) {
    standalone::projection();
    check_hod();
    standalone::scale(a);
    standalone::bin(ni, redshift.clustering_nbin);
    const PositiveInput input = positive_input(k, "k");
    if (std::holds_alternative<double>(input)) {
      return py::object(py::float_(p_gm_cpp(std::get<double>(input), a, ni)));
    }
    return py::object(array_result(
        p_gm_cpp(std::get<arma::Col<double>>(input), a, ni)));
  }, py::arg("k"), py::arg("a"), py::arg("ni").noconvert(),
     "Halo galaxy-matter power. k in (c/H0)^-1 and P in (c/H0)^3.");
  m.def("p_gg", [](py::handle k, double a, int ni, int nj) {
    standalone::projection();
    check_hod();
    standalone::scale(a);
    standalone::bin(ni,redshift.clustering_nbin);
    standalone::bin(nj,redshift.clustering_nbin);
    if (ni != nj) {
      throw py::value_error("The halo galaxy auto-spectrum requires ni == nj");
    }
    const PositiveInput input = positive_input(k, "k");
    if (std::holds_alternative<double>(input)) {
      return py::object(py::float_(
          p_gg_cpp(std::get<double>(input), a, ni, nj)));
    }
    return py::object(array_result(
        p_gg_cpp(std::get<arma::Col<double>>(input), a, ni, nj)));
  }, py::kw_only(),
      py::arg("k"), py::arg("a"), py::arg("ni").noconvert(),
      py::arg("nj").noconvert(),
     "Halo galaxy auto-power. k in (c/H0)^-1 and P in (c/H0)^3.");

  m.mutate("set_nuisance_ia_halo", [](
      py::handle halo, py::handle red, py::handle hod) {
    arma::Col<double> h = owned_column(halo,"ia_halo");
    arma::Col<double> r = owned_column(red,"ia_red");
    arma::Col<double> o = owned_column(hod,"ia_hod");
    set_nuisance_ia_halo_cpp(h,r,o);
  }, py::arg("ia_halo"), py::arg("ia_red"), py::arg("ia_hod"));
  m.def("ia_f_red_central", [](double a) {
    check_ia_halo();
    standalone::scale(a);
    return ia_f_red_central_cpp(a);
  }, py::arg("a"), "Red-central fraction of the source IA sample.");
  m.def("ia_window_2h", [](py::handle k) {
    const PositiveInput input = positive_input(k, "k");
    if (std::holds_alternative<double>(input)) {
      return py::object(py::float_(ia_window_2h_cpp(std::get<double>(input))));
    }
    return py::object(array_result(
        ia_window_2h_cpp(std::get<arma::Col<double>>(input))));
  }, py::arg("k"), "Two-halo IA NLA window at k in (c/H0)^-1.");
  m.def("ia_p1h_dI", [](py::handle k, double a) {
    check_ia_halo();
    standalone::scale(a);
    const PositiveInput input = positive_input(k, "k");
    if (std::holds_alternative<double>(input)) {
      return py::object(py::float_(ia_p1h_dI_cpp(std::get<double>(input), a)));
    }
    return py::object(array_result(
        ia_p1h_dI_cpp(std::get<arma::Col<double>>(input), a)));
  }, py::arg("k"), py::arg("a"),
      "One-halo matter-intrinsic power signed with a_1h.");
  m.def("ia_p1h_II", [](py::handle k, double a) {
    check_ia_halo();
    standalone::scale(a);
    const PositiveInput input = positive_input(k, "k");
    if (std::holds_alternative<double>(input)) {
      return py::object(py::float_(ia_p1h_II_cpp(std::get<double>(input), a)));
    }
    return py::object(array_result(
        ia_p1h_II_cpp(std::get<arma::Col<double>>(input), a)));
  }, py::arg("k"), py::arg("a"), "One-halo intrinsic-intrinsic power.");

  m.def("rept_spectra", [](py::handle redshifts, py::handle k_velocity,
       py::handle p_velocity, py::handle k_observed, double ns, double rdrag) {
    auto result = rept_spectra_wrapper(
      owned_column(redshifts,"redshifts"),
      owned_column(k_velocity,"k_velocity_h"),
      owned_matrix(p_velocity,"p_velocity"),
      owned_column(k_observed,"k_observed_h"),
      ns,rdrag);
    py::dict output;
    for (auto& [name, values] : result) {
      output[py::str(name)] = carma::mat_to_arr(values);
    }
    return output;
  }, py::kw_only(),
      py::arg("redshifts"), py::arg("k_velocity_h"), py::arg("p_velocity"),
     py::arg("k_observed_h"), py::arg("spectral_index"), py::arg("rdrag_mpc"),
     "Prepare named REPT notebook spectra and loop moments. k in h/Mpc, power in (Mpc/h)^3.");
}

// ---------------------------------------------------------------------------
// Register CMB lensing:
//   - mutators: reset_cmb, the CMB accuracy factors, the CMB probes, the
//     kk redshift limit and init_cmb_cross_correlation (set_cmb_filters);
//   - C_gk, C_ks and C_kk: a scalar form (one l >= 0, plus a bin index
//     for C_gk and C_ks) and an array form (many l); C_kk_limber_table
//     uses the likelihood's interpolation;
//   - w_gk_tomo and w_ks_tomo at the init_binning angles, with the
//     filters of init_cmb_cross_correlation;
//   - the CMB-shear scale-cut responses, with k in h/Mpc.
// Array results follow the axis order of each docstring.
//
// Parameters:
//   target - the pip module
// ---------------------------------------------------------------------------
void bind_standalone_cmb(py::module_& target)
{
  standalone::guarded_scope m{target};
  m.mutate("reset_cmb", &reset_cmb_struct,
      "Reset CMB settings and their cached filters.");
  m.mutate("init_accuracy_boost_cmb", &init_accuracy_boost_cmb,
     py::arg("integration_accuracy_gk")=1.0,
     py::arg("integration_accuracy_ks")=1.0,
     py::arg("integration_accuracy_kk")=1.0);
  m.mutate("init_probes_cmb", &init_probes_cmb,
           py::arg("possible_probes"));
  m.mutate("init_cmb_kk_zmax", &init_cmb_kk_zmax, py::arg("zmax"));
  m.def("get_cmb_kk_zmax", &get_cmb_kk_zmax);
  m.mutate("init_cmb_cross_correlation", &set_cmb_filters,
    py::kw_only(),
    py::arg("lmin"), py::arg("lmax"), py::arg("fwhm")=0.0,
    py::arg("pixel_window")=py::none(),
    "Set cross-correlation multipole cuts, beam FWHM [arcmin] and optional "
    "pixel window indexed by integer multipole. None uses no pixel smoothing.");

  m.def("C_gk_tomo_limber", [](double l, int ni) {
    cmb_galaxy();
    standalone::bin(ni, redshift.clustering_nbin);
    cmb_multipole(l);
    return C_gk_tomo_limber_cpp(l, ni);
  }, py::arg("l"), py::arg("ni"), "Galaxy-CMB convergence angular power.");
  m.def("C_gk_tomo_limber", [](py::object l) {
    cmb_galaxy();
    return C_gk_tomo_limber_cpp(cmb_multipoles(l));
  }, py::arg("l"), "Galaxy-CMB convergence angular power [ell, lens bin].");
  m.def("C_ks_tomo_limber", [](double l, int ni) {
    cmb_shear();
    standalone::bin(ni, redshift.shear_nbin);
    cmb_multipole(l);
    return C_ks_tomo_limber_cpp(l, ni);
  }, py::arg("l"), py::arg("ni"), "CMB convergence-shear angular power.");
  m.def("C_ks_tomo_limber", [](py::object l) {
    cmb_shear();
    return C_ks_tomo_limber_cpp(cmb_multipoles(l));
  }, py::arg("l"), "CMB convergence-shear angular power [ell, source bin].");
  m.def("C_kk_limber", [](py::handle l) -> py::object {
    cmb_projection();
    standalone::active_power_redshift(cmb.kk_zmax);
    if (is_scalar(l)) {
      const double ell = scalar(l, "l");
      cmb_multipole(ell);
      return py::float_(C_kk_limber_cpp(ell));
    }
    return py::cast(C_kk_limber_cpp(cmb_multipoles(l)));
  }, py::arg("l"), "CMB convergence angular auto-power.");
  // Keep the same direct-to-interpolated transition as the measured
  // convergence bandpowers. C_kk_limber remains the direct quadrature.
  m.def("C_kk_limber_table", [](py::object l) {
    cmb_projection();
    standalone::active_power_redshift(cmb.kk_zmax);
    const arma::Col<double> ell = cmb_multipoles(l);
    if (ell.max() > Ntable.LMAX) {
      throw py::value_error("Requested multipole exceeds the configured table");
    }
    py::array_t<double> result(ell.n_elem);
    double* power = result.mutable_data();
    for (arma::uword i = 0; i < ell.n_elem; ++i) {
      const double x = ell(i);
      power[i] = x <= Ntable.LMIN_tab
          ? C_kk_limber_nointerp(x, 0) : C_kk_limber(x);
    }
    return result;
  }, py::arg("l"),
      "CMB convergence auto-power using the likelihood interpolation.");
  m.def("w_gk_tomo", []() {
    cmb_galaxy();
    check_cmb_filter();
    arma::mat result(Ntable.Ntheta, redshift.clustering_nbin);
    for (int lens = 0; lens < redshift.clustering_nbin; ++lens) {
      for (int bin = 0; bin < Ntable.Ntheta; ++bin) {
        result(bin, lens) = w_gk_tomo(bin, lens, 1);
      }
    }
    return result;
  }, "Binned galaxy-CMB convergence correlation [theta, lens bin].");
  m.def("w_ks_tomo", []() {
    cmb_shear(true);
    return w_ks_tomo_cpp();
  }, "Binned CMB convergence-shear correlation [theta, source bin].");
  m.def("dlnC_ks_dlnk_tomo_limber", [](double k, double l, int ni) {
    cmb_shear();
    standalone::positive(k, "k [h/Mpc]");
    cmb_multipole(l);
    standalone::bin(ni, redshift.shear_nbin);
    return dlnC_ks_dlnk_tomo_limber_cpp(k, l, ni);
  }, py::arg("k"), py::arg("l"), py::arg("ni"));
  m.def("dlnC_ks_dlnk_tomo_limber", [](py::object k, py::object l) {
    cmb_shear();
    return dlnC_ks_dlnk_tomo_limber_cpp(
        positive_column(k, "k [h/Mpc]"), cmb_multipoles(l));
  }, py::arg("k"), py::arg("l"));
  m.def("rf_C_ks_tomo_limber", [](double k, double l, int ni) {
    cmb_shear();
    standalone::positive(k, "k [h/Mpc]");
    cmb_multipole(l);
    standalone::bin(ni, redshift.shear_nbin);
    return RF_C_ks_tomo_limber_cpp(k, l, ni);
  }, py::arg("k"), py::arg("l"), py::arg("ni"));
  m.def("rf_C_ks_tomo_limber", [](py::object k, py::object l) {
    cmb_shear();
    return RF_C_ks_tomo_limber_cpp(
        positive_column(k, "k [h/Mpc]"), cmb_multipoles(l));
  }, py::arg("k"), py::arg("l"));
  m.def("dlnw_ks_dlnk_tomo", [](py::handle k) -> py::object {
    cmb_shear(true);
    if (is_scalar(k)) {
      const double value = scalar(k, "k [h/Mpc]");
      standalone::positive(value, "k [h/Mpc]");
      return py::cast(dlnw_ks_dlnk_tomo_cpp(value));
    }
    return dlnw_ks_dlnk_tomo_cpp(positive_column(k, "k [h/Mpc]"));
  }, py::arg("k"));
  m.def("rf_w_ks_tomo", [](double k, int nt, int ni) {
    cmb_shear(true);
    standalone::positive(k, "k [h/Mpc]");
    standalone::bin(nt, Ntable.Ntheta);
    standalone::bin(ni, redshift.shear_nbin);
    return RF_w_ks_tomo_cpp(k, nt, ni);
  }, py::arg("k"), py::arg("nt"), py::arg("ni"));
  m.def("rf_w_ks_tomo", [](py::object k) {
    cmb_shear(true);
    return RF_w_ks_tomo_cpp(positive_column(k, "k [h/Mpc]"));
  }, py::arg("k"));

}
}
