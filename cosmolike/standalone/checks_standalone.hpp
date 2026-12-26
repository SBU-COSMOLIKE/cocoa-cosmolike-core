#ifndef COSMOLIKE_STANDALONE_CHECKS_STANDALONE_HPP
#define COSMOLIKE_STANDALONE_CHECKS_STANDALONE_HPP

// ---------------------------------------------------------------------------
// Input checks and per-call guards of the C++ Python bindings.
//
// Two kinds of modules compile this header:
//   - every survey project module, through the shared wrappers (for
//     example cosmo3D_wrapper.cpp, pt_cfastpt_wrapper.cpp and the
//     covariance and 3PCF bindings);
//   - the pip module _cosmolike_core, through the same wrappers and the
//     three .cpp files of cosmolike/standalone/.
//
// The checks in namespace standalone throw a C++ exception when an input
// or an installed table is missing or invalid. pybind11 turns
// std::invalid_argument into a Python ValueError and std::runtime_error
// into a RuntimeError, so a notebook session continues.
//
// CMake defines COSMOLIKE_STANDALONE_EXCEPTIONS for _cosmolike_core only.
// The code inside those blocks (covariance and redshift-coverage checks,
// the thread request and the call guards) exists only in the pip build.
// A project build compiles the other checks, and the COSMOLIKE_PIP_*
// macros at the end of the file expand to nothing there.
// ---------------------------------------------------------------------------
#include "cosmolike/structs.h"
#include "cosmolike/IA.h"
#include "cosmolike/bias.h"
#include "cosmolike/pt_cfastpt.h"
#include <armadillo>
#include <algorithm>
#include <cmath>
#include <functional>
#include <climits>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
#include "cosmolike/cosmo3D.h"
#include "cosmolike/covariances/spectra_cov.h"
#include "cosmolike/redshift_spline.h"
#include <spdlog/fmt/ostr.h>
#include <spdlog/spdlog.h>
#endif

namespace cosmolike_interface::standalone
{
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
// ---------------------------------------------------------------------------
// Refuse a lens or source n(z) that is nonzero at z = 0 after its photo-z
// shift (and, for lenses, its stretch). The covariance lensing efficiency
// requires n(0) = 0. The message names the first such bin, with its shift
// and stretch. Throws std::invalid_argument.
// ---------------------------------------------------------------------------
inline void covariance_zero_redshift()
{
  for (int i = 0; i < redshift.clustering_nbin; ++i) {
    const double density = nz_lens_photoz(0.0, i);
    if (0.0 != density) {
      throw std::invalid_argument(spdlog::fmt_lib::format(
          "Covariance lensing efficiency requires n(z=0)=0, but lens bin "
          "{} has n(0)={} (shift={}, stretch={})",
          i, spdlog::fmt_lib::streamed(density),
          spdlog::fmt_lib::streamed(
              nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][i]),
          spdlog::fmt_lib::streamed(
              nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][i])));
    }
  }
  for (int i = 0; i < redshift.shear_nbin; ++i) {
    const double density = nz_source_photoz(0.0, i);
    if (0.0 != density) {
      throw std::invalid_argument(spdlog::fmt_lib::format(
          "Covariance lensing efficiency requires n(z=0)=0, but source bin "
          "{} has n(0)={} (shift={})",
          i, spdlog::fmt_lib::streamed(density),
          spdlog::fmt_lib::streamed(
              nuisance.photoz[PHOTOZ_SOURCE][PHOTOZ_SHIFT][i])));
    }
  }
}

// ---------------------------------------------------------------------------
// Refuse a covariance radial grid whose far edge cuts off part of an n(z).
// covariance_far_edge_cov (spectra_cov.c) returns -1 for an invalid amin,
// 1 when a bin drops part of its n(z) beyond z_far = 1/amin - 1, and 0
// when the tail is acceptable. Throws std::invalid_argument.
//
// Parameters:
//   amin - scale factor of the far edge of the radial integration
// ---------------------------------------------------------------------------
inline void covariance_far_edge(double amin)
{
  covariance_tail_error tail;
  const int status = covariance_far_edge_cov(amin, &tail);
  if (0 > status) {
    throw std::invalid_argument(
        "Covariance far scale factor amin must be finite and inside (0,1)");
  }
  if (0 < status) {
    throw std::invalid_argument(spdlog::fmt_lib::format(
        "Covariance far edge: {} bin {} drops fraction {} beyond "
        "z_far={}; extend the radial integration to zmax={}",
        tail.sample, tail.bin, spdlog::fmt_lib::streamed(tail.dropped),
        spdlog::fmt_lib::streamed(1.0/amin-1.0),
        spdlog::fmt_lib::streamed(tail.zmax)));
  }
}
#endif

// ---------------------------------------------------------------------------
// Refuse NaN and infinity. Throws std::invalid_argument.
// ---------------------------------------------------------------------------
inline void finite(
    double x,               // value to check
    std::string_view name)  // name of the value in the error message
{
  if (!std::isfinite(x)) {
    throw std::invalid_argument(std::string(name) + " must be finite");
  }
}

// ---------------------------------------------------------------------------
// Refuse a value that is not finite or not above zero. Throws
// std::invalid_argument.
// ---------------------------------------------------------------------------
inline void positive(
    double x,               // value to check
    std::string_view name)  // name of the value in the error message
{
  finite(x, name);
  if (!(0.0 < x)) {
    throw std::invalid_argument(std::string(name) + " must be positive");
  }
}

// ---------------------------------------------------------------------------
// Refuse a scale factor outside 0 < a <= 1. A tiny a whose reciprocal 1/a
// overflows is refused too. Throws std::invalid_argument.
//
// Parameters:
//   a - scale factor
// ---------------------------------------------------------------------------
inline void scale(double a)
{
  if (!(0.0 < a && 1.0 >= a) || !std::isfinite(1.0/a)) {
    throw std::invalid_argument("a must satisfy 0 < a <= 1");
  }
}

// ---------------------------------------------------------------------------
// Refuse a wavenumber that is not finite and positive, in code units and
// after conversion to h/Mpc (k/coverH0, with coverH0 = c/H0 in Mpc/h).
// Throws std::invalid_argument.
//
// Parameters:
//   k - wavenumber in units of H0/c, that is (c/H0)^-1
// ---------------------------------------------------------------------------
inline void wavenumber(double k)
{
  positive(k, "k");
  positive(k/cosmology.coverH0, "k in h/Mpc");
}

// ---------------------------------------------------------------------------
// Require a model setup: at least two scale-factor nodes (Ntable.N_a) and
// 0 < limits.a_min < 1. N_a stays 0 until initial_setup, which
// cosmolike_core.initialize() calls. Throws std::runtime_error.
// ---------------------------------------------------------------------------
inline void accuracy()
{
  if (2 > Ntable.N_a || !(0.0 < limits.a_min && 1.0 > limits.a_min)) {
    throw std::runtime_error("Call cosmolike_core.initialize() first");
  }
}

// ---------------------------------------------------------------------------
// Require the distance table chi(z) and the bucket index that the inverse
// lookup a_chi uses; set_distances writes both. Throws std::runtime_error.
// ---------------------------------------------------------------------------
inline void distance()
{
  if (!cosmology.chi || 3 > Ntable.chi_nz ||
      !cosmology.chi_bucket || 0 >= Ntable.chi_nbucket) {
    throw std::runtime_error("Install the distance table first");
  }
}

// ---------------------------------------------------------------------------
// Require the growth table G(z) of set_growth. Throws std::runtime_error.
// ---------------------------------------------------------------------------
inline void growth()
{
  if (!cosmology.G || 2 > Ntable.G_nz) {
    throw std::runtime_error("Install the growth table first");
  }
}

// ---------------------------------------------------------------------------
// Require the linear power table ln P_lin(k, z), with at least two nodes
// on each axis. Throws std::runtime_error.
// ---------------------------------------------------------------------------
inline void linear_power()
{
  if (!cosmology.lnPL || 2 > Ntable.lnPL_nk || 2 > Ntable.lnPL_nz) {
    throw std::runtime_error("Install the linear matter power table first");
  }
}

// ---------------------------------------------------------------------------
// Require the power table that Pdelta reads: the linear table in the
// "linear" run mode, else the nonlinear table ln P(k, z). Throws
// std::runtime_error.
// ---------------------------------------------------------------------------
inline void power()
{
  if (0 == std::strcmp(cosmology.pdelta_runmode, "linear")) {
    linear_power();
  } else if (!cosmology.lnP || 2 > Ntable.lnP_nk || 2 > Ntable.lnP_nz) {
    throw std::runtime_error("Install the nonlinear matter power table first");
  }
}

// ---------------------------------------------------------------------------
// Require a cosmology with a finite Omega_m > 0. Throws
// std::runtime_error.
// ---------------------------------------------------------------------------
inline void matter_density()
{
  if (!(0.0 < cosmology.Omega_m) || !std::isfinite(cosmology.Omega_m)) {
    throw std::runtime_error(
        "Install a cosmology with positive matter density first");
  }
}

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
// ---------------------------------------------------------------------------
// Require the linear power table to reach redshift required: the last node
// of its z axis (z_2D) must be at or above it. Throws
// std::invalid_argument.
//
// Parameters:
//   required - highest redshift the calculation reads
// ---------------------------------------------------------------------------
inline void power_redshift(double required)
{
  linear_power();
  const double last = cosmology.lnPL[Ntable.lnPL_nk][Ntable.lnPL_nz-1];
  if (!(last >= required)) {
    throw std::invalid_argument(spdlog::fmt_lib::format(
        "The power grid z_2D ends at {}. Extend it through "
        "z={} for this calculation.",
        spdlog::fmt_lib::streamed(last),
        spdlog::fmt_lib::streamed(required)));
  }
}

// ---------------------------------------------------------------------------
// Require the power table that Pdelta reads to reach redshift required.
// CMB lensing follows the Pdelta mode: the linear table in the "linear"
// mode, else the nonlinear one. Halo variance always uses linear power
// (power_redshift). Throws std::invalid_argument or std::runtime_error.
//
// Parameters:
//   required - highest redshift the calculation reads
// ---------------------------------------------------------------------------
inline void active_power_redshift(double required)
{
  if (pdelta_is_linear()) {
    power_redshift(required);
    return;
  }
  power();
  const double last = cosmology.lnP[Ntable.lnP_nk][Ntable.lnP_nz - 1];
  if (!std::isfinite(last) || last < required) {
    throw std::invalid_argument(spdlog::fmt_lib::format(
        "The nonlinear power grid z_2D ends at {}. Extend it "
        "through z={} for CMB lensing.",
        spdlog::fmt_lib::streamed(last),
        spdlog::fmt_lib::streamed(required)));
  }
}

// ---------------------------------------------------------------------------
// Require the linear power, distance and growth tables to reach redshift
// required. Call after projection() has checked all three table pointers.
// Throws std::invalid_argument.
//
// Parameters:
//   required - highest redshift of the projection kernels
// ---------------------------------------------------------------------------
inline void projection_redshift(double required)
{
  power_redshift(required);
  const double last_chi = cosmology.chi[0][Ntable.chi_nz-1];
  const double last_growth = cosmology.G[0][Ntable.G_nz-1];
  if (!(last_chi >= required && last_growth >= required)) {
    throw std::invalid_argument(spdlog::fmt_lib::format(
        "Distance z_1D ends at {} and growth z_G at {}. "
        "Extend both through z={} for this projection.",
        spdlog::fmt_lib::streamed(last_chi),
        spdlog::fmt_lib::streamed(last_growth),
        spdlog::fmt_lib::streamed(required)));
  }
}

// The FKEM radial mesh must cover the shifted sample as well as the
// cosmology tables. Limber projections do not read that mesh.
inline void nonlimber_support(double upper, const char* sample)
{
  if (!std::isfinite(upper) || !std::isfinite(Ntable.NL_zmax) ||
      upper > Ntable.NL_zmax) {
    throw std::invalid_argument(std::string(sample) +
        " support exceeds nonlimber_zmax; raise it with init_nonlimber_zmax");
  }
}

// ---------------------------------------------------------------------------
// Check the radial range of a non-Limber covariance, in c/H0 units:
//   - 0 < near_chi < chi(first_a), with finite ratios chi(first_a)/near_chi
//     and (lmax + 1)/near_chi;
//   - near_chi maps to a scale factor strictly inside (0, 1);
//   - f_K and dchi/da are positive and finite there.
// Throws std::invalid_argument.
// ---------------------------------------------------------------------------
inline void nonlimber_distance(
    double first_a,   // smallest scale factor of the radial edges (far end)
    double near_chi,  // nonlimber_chi_min, nearest comoving distance
    int lmax)         // highest non-Limber multipole
{
  distance();
  const double far_chi = chi(first_a);
  if (!(0.0 < near_chi && near_chi < far_chi)
      || !std::isfinite(far_chi / near_chi)
      || !std::isfinite((lmax + 1.0) / near_chi)) {
    throw std::invalid_argument(
        "Choose nonlimber_chi_min strictly between zero and chi(a_edges[0]) "
        "in c/H0 units, with finite distance and wavenumber ratios.");
  }
  // A tiny positive distance can still round to a = 1 in the inverse table.
  const double a = a_chi(near_chi);
  if (!(0.0 < a && 1.0 > a)) {
    throw std::invalid_argument(
        "nonlimber_chi_min maps outside 0 < a < 1. "
        "Choose a resolved distance.");
  }
  const chis point = chi_all(a);
  if (!(0.0 < f_K(point.chi) && 0.0 < point.dchida)
      || !std::isfinite(point.chi) || !std::isfinite(point.dchida)) {
    throw std::invalid_argument(
        "nonlimber_chi_min needs a positive radial distance and slope. "
        "Check the distance table and its lower endpoint.");
  }
}
#endif

// ---------------------------------------------------------------------------
// Check a request for the mass variance sigma^2(M, a) of one field. It
// needs a model setup, limits.a_min <= a <= 1, the linear power table (in
// the pip build also covering a) and a positive Omega_m. Field 1 needs the
// cold-matter table lnPL_cb, and an installed lnPL_cb needs
// Omega_m > Omega_nu. Throws std::invalid_argument or std::runtime_error.
// ---------------------------------------------------------------------------
inline void variance(
    double a,   // scale factor
    int field)  // 0 = total matter, 1 = cold dark matter + baryons (cb)
{
  accuracy();
  scale(a);
  if (a < limits.a_min) {
    throw std::invalid_argument(
        "a is below the variance table's minimum scale factor");
  }
  if (0 != field && 1 != field) {
    throw std::invalid_argument(
        "field must be 0 (total matter) or 1 (cold matter)");
  }
  linear_power();
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  // Compare in scale factor. The inverse conversion can round a request
  // at the last available redshift to a point just outside the table.
  const double last = cosmology.lnPL[Ntable.lnPL_nk][Ntable.lnPL_nz - 1];
  if (!std::isfinite(last) || 0.0 >= last || a < 1.0 / (1.0 + last)) {
    throw std::invalid_argument(
        "The power grid z_2D does not cover this scale factor");
  }
#endif
  matter_density();
  if (1 == field && !cosmology.lnPL_cb) {
    throw std::runtime_error(
        "Install the linear cold-matter (cb) power table first");
  }
  if (cosmology.lnPL_cb &&
      !(cosmology.Omega_m > cosmology.Omega_nu)) {
    throw std::runtime_error("Cold-matter density must be positive");
  }
}

// ---------------------------------------------------------------------------
// Require the source n(z) sample: a positive bin count, its redshift
// table with the same bin count, and the fine sampling factor of the
// redshift grid. Throws std::runtime_error.
// ---------------------------------------------------------------------------
inline void source()
{
  if (1 > Ntable.nz_fine_sampling_factor ||
      !redshift.shear_zdist_table || 0 >= redshift.shear_nbin ||
      redshift.shear_zdist_table_nbin != redshift.shear_nbin) {
    throw std::runtime_error("Install the source redshift sample first");
  }
}

// ---------------------------------------------------------------------------
// Require the lens n(z) sample, as source() does for sources, and a
// positive photo-z stretch in every lens bin. Throws std::runtime_error,
// or std::invalid_argument for a stretch.
// ---------------------------------------------------------------------------
inline void lens()
{
  if (1 > Ntable.nz_fine_sampling_factor ||
      !redshift.clustering_zdist_table || 0 >= redshift.clustering_nbin ||
      redshift.clustering_zdist_table_nbin != redshift.clustering_nbin) {
    throw std::runtime_error("Install the lens redshift sample first");
  }
  for (int i = 0; i < redshift.clustering_nbin; ++i) {
    positive(nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][i],
             "lens photo-z stretch");
  }
  // The lens kernels also read the support of a loaded source sample.
  if (redshift.shear_zdist_table) {
    source();
  }
}

// ---------------------------------------------------------------------------
// Refuse a bin index outside [0, nbin). Throws std::invalid_argument.
// ---------------------------------------------------------------------------
inline void bin(
    int ni,    // bin index from the caller
    int nbin)  // number of bins
{
  if (0 > ni || ni >= nbin) {
    throw std::invalid_argument("Tomographic bin index is out of range");
  }
}

// ---------------------------------------------------------------------------
// With TATT intrinsic alignments and IA_code = 1 (FAST-PT tables from
// Python), require the IA table of set_IA_PS. Throws std::runtime_error.
// ---------------------------------------------------------------------------
inline void ia_tables()
{
  if (IA_MODEL_TATT == nuisance.IA_MODEL && nuisance.IA_code &&
      !is_FPT_IA_from_python()) {
    throw std::runtime_error("Install the Python IA FAST-PT table first");
  }
}

// ---------------------------------------------------------------------------
// With IA_code = 1, require the galaxy-bias FAST-PT table of set_bias_PS.
// Throws std::runtime_error.
// ---------------------------------------------------------------------------
inline void bias_table()
{
  if (nuisance.IA_code && !is_FPT_bias_from_python()) {
    throw std::runtime_error("Install the Python bias FAST-PT table first");
  }
}

// ---------------------------------------------------------------------------
// Check the one-loop terms of the perturbative galaxy bias (no HOD).
//   - b2 is active when it is derived from b1 or nonzero in a lens bin;
//   - a nonzero bK, per-bin b3nl or free per-bin bs2 needs an active b2;
//   - with b2 active, the tidal bias must pass oneloop_tidal_bias_error,
//     and IA_code = 1 needs the bias table of set_bias_PS.
// Throws std::invalid_argument or std::runtime_error.
// ---------------------------------------------------------------------------
inline void bias_terms()
{
  bool has_b2 = B2_FROM_B1 == like.galaxy_bias_model[GB_B2];
  bool needs_b2 = false;
  for (int i = 0; i < redshift.clustering_nbin; ++i) {
    has_b2 = has_b2 || 0.0 != nuisance.gb[GB_B2][i];
    needs_b2 = needs_b2 || 0.0 != nuisance.gb[GB_BK][i] ||
        (nuisance.bs2_is_free &&
         BS2_PER_BIN == like.galaxy_bias_model[GB_BS2] &&
         0.0 != nuisance.gb[GB_BS2][i]) ||
        (B3_PER_BIN == like.galaxy_bias_model[GB_B3NL] &&
         0.0 != nuisance.gb[GB_B3NL][i]);
  }
  if (!include_HOD_GX && needs_b2 && !has_b2) {
    throw std::invalid_argument(
        "bK, b3 or free bs2 needs nonzero b2 in some bin");
  }
  if (!include_HOD_GX && has_b2) {
    if (const char* reason = oneloop_tidal_bias_error(nuisance.bs2_is_free)) {
      throw std::invalid_argument(reason);
    }
    bias_table();
  }
}

// ---------------------------------------------------------------------------
// Require an HOD for every lens bin: the lens sample, the inputs of the
// cold-matter variance at a = 1, and per bin lgMmin in [10, 16] and
// sigma_lgM > 0 (set_HOD or set_nuisance_hod). In the pip build the power
// table must also reach the lens support. Throws std::runtime_error or
// std::invalid_argument.
// ---------------------------------------------------------------------------
inline void hod()
{
  lens();
  variance(1.0, 1);
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  power_redshift(std::max(redshift.clustering_zdist_zall[RANGE_MAX],
                          zmax_lens_photoz()));
#endif
  for (int i = 0; i < redshift.clustering_nbin; ++i) {
    if (!(10.0 <= nuisance.hod[i][0] && 16.0 >= nuisance.hod[i][0]) ||
        !(0.0 < nuisance.hod[i][1])) {
      throw std::runtime_error(
          "Install HOD parameters for every lens bin first");
    }
  }
}

// ---------------------------------------------------------------------------
// Check the inputs of a cosmic-shear projection; limber = false adds the
// non-Limber (FKEM) requirements. Only projections_standalone.cpp, a
// pip-only file, defines it: shared files call it inside
// COSMOLIKE_STANDALONE_EXCEPTIONS blocks.
// ---------------------------------------------------------------------------
void shear_projection(bool limber = true);

// ---------------------------------------------------------------------------
// Require the background tables of every projection: a model setup,
// Omega_m, distances, growth, linear power and the power table of the run
// mode. Throws std::runtime_error.
// ---------------------------------------------------------------------------
inline void projection()
{
  accuracy();
  matter_density();
  distance();
  growth();
  linear_power();
  power();
}

// ---------------------------------------------------------------------------
// Refuse a multipole column that is empty, longer than INT_MAX, not
// finite or not positive. Throws std::invalid_argument.
//
// Parameters:
//   l - multipoles requested from a projection
// ---------------------------------------------------------------------------
inline void multipoles(const arma::Col<double>& l)
{
  if (l.is_empty() || INT_MAX < l.n_elem || !l.is_finite() || 0.0 >= l.min()) {
    throw std::invalid_argument(
        "Multipoles must be nonempty, finite and positive");
  }
}

// ---------------------------------------------------------------------------
// Apply a scalar calculation to every entry of a column, in index order on
// one thread. The vector readers of the wrappers pass a lambda that checks
// one value and calls the scalar reader (for example growfac_vec_cpp).
//
// function is a const reference to std::function<double(double)>, which
// holds any callable that takes and returns one double. A lambda argument
// becomes a temporary std::function that lives until evaluate returns. An
// exception thrown by function ends evaluate, and no result is returned.
//
// Returns:
//   a new column of the same length, result(i) = function(values(i))
// ---------------------------------------------------------------------------
inline arma::Col<double> evaluate(
    const arma::Col<double>& values,               // input values
    const std::function<double(double)>& function  // calculation for one value
  )
{
  arma::Col<double> result(values.n_elem, arma::fill::none);
  // Evaluate serially: the first call to a C kernel can initialize a cache.
  for (arma::uword i = 0; i < values.n_elem; ++i) {
    result(i) = function(values(i));
  }
  return result;
}
}

// ---------------------------------------------------------------------------
// Pip thread request and per-call guards.
//
// Only the pip build compiles the rest of this file. A project module runs
// with the OpenMP settings of its process. The pip module keeps its own
// thread request (set_omp_threads), applies it during each native call
// and then restores the caller's settings.
//
// A pip function that changes the model also invalidates the cached tables
// after it returns without an exception (guarded_scope::mutate).
// ---------------------------------------------------------------------------
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
#include <atomic>
#include <charconv>
#include <cctype>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <pybind11/pybind11.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "cosmolike/basics.h"
#include "cosmolike/structs.h"
#include "cosmolike/cluster_data_vector/structs_cluster.h"

namespace cosmolike_interface {
void set_blas_single_threaded();

namespace standalone {
// The thread request of the pip module; 0 means none, so each call keeps
// the caller's OpenMP settings. As an inline variable (C++17) it is one
// object shared by every file of the module.
inline std::atomic<int> requested_threads{0};

// ---------------------------------------------------------------------------
// Read the thread request from OMP_NUM_THREADS. PYBIND11_MODULE calls it
// once, at import.
//
// OpenMP allows one thread count per nesting level, as a comma-separated
// list such as "8,2". Use the first only after checking the entire list,
// including its separators and last field. Spaces around entries are
// allowed.
//
// Returns:
//   the first count; 0 when the variable is unset, or when an entry is
//   empty, not a positive int, or followed by text other than a comma
// ---------------------------------------------------------------------------
inline int environment_threads()
{
  const char* value = std::getenv("OMP_NUM_THREADS");
  if (!value) {
    return 0;
  }
  std::string_view list(value);
  int first = 0;
  for (;;) {
    while (!list.empty() &&
           std::isspace(static_cast<unsigned char>(list.front()))) {
      list.remove_prefix(1);
    }
    int count = 0;
    const char* end = list.data() + list.size();
    const std::from_chars_result parsed =
        std::from_chars(list.data(), end, count);
    if (std::errc{} != parsed.ec || 0 >= count) {
      return 0;
    }
    if (0 == first) {
      first = count;
    }
    list.remove_prefix(parsed.ptr - list.data());
    while (!list.empty() &&
           std::isspace(static_cast<unsigned char>(list.front()))) {
      list.remove_prefix(1);
    }
    if (list.empty()) {
      return first;
    }
    if (',' != list.front()) {
      return 0;
    }
    list.remove_prefix(1);
  }
}

// ---------------------------------------------------------------------------
// Return the stored thread request (0 = none).
// ---------------------------------------------------------------------------
inline int thread_request()
{
  return requested_threads.load(std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Store the thread request of the following native calls (Python
// set_omp_threads). A count below 1 is refused, and a build without
// OpenMP accepts only 1. It also caps OpenBLAS at one thread
// (set_blas_single_threaded). Throws std::invalid_argument.
//
// Parameters:
//   count - OpenMP threads for each later native call
// ---------------------------------------------------------------------------
inline void request_threads(int count)
{
  if (0 >= count) {
    throw std::invalid_argument("OpenMP thread count must be positive");
  }
#ifndef _OPENMP
  if (1 != count) {
    throw std::invalid_argument("This build supports only one thread");
  }
#endif
  requested_threads.store(count, std::memory_order_relaxed);
  set_blas_single_threaded();
}

// ---------------------------------------------------------------------------
// Apply the thread request during one native call.
//
// pybind11 constructs a call guard after it converts the Python arguments,
// right before the C++ function runs, and destroys it when the function
// returns or throws. With a request, the constructor saves the caller's
// thread count and dynamic adjustment (which lets OpenMP use fewer
// threads), then sets the count and turns dynamic adjustment off; the
// destructor restores both. With no explicit
// request, leave the OpenMP runtime completely untouched. Without OpenMP
// the struct is empty.
// ---------------------------------------------------------------------------
struct team_guard {
#ifdef _OPENMP
  int previous = 0;  // caller's omp_get_max_threads(); 0 = nothing changed
  int dynamic = 0;   // caller's omp_get_dynamic()

  team_guard()
  {
    const int target = thread_request();
    if (0 < target) {
      previous = omp_get_max_threads();
      dynamic = omp_get_dynamic();
      omp_set_dynamic(0);
      omp_set_num_threads(target);
    }
  }

  ~team_guard()
  {
    if (0 < previous) {
      omp_set_num_threads(previous);
      omp_set_dynamic(dynamic);
    }
  }
#endif
};

// ---------------------------------------------------------------------------
// Give new values to three cache keys, so every table that recorded them
// is rebuilt at its next use:
//   - Ntable.random, the key of the sampling grids and their tables;
//   - tomo.random_ggl, the key of the lens-source pair map;
//   - cluster.random_pairs, the key of the cluster pair lists.
// The other keys (cosmology.random, the nuisance keys) do not change.
// Python reset_cache calls it, and so does reset_after.
// ---------------------------------------------------------------------------
inline void invalidate_tables()
{
  Ntable.random = cosmolike_next_tag();
  tomo.random_ggl = cosmolike_next_tag();
  cluster.random_pairs = cosmolike_next_tag();
}

// ---------------------------------------------------------------------------
// Invalidate the cached tables after a native call that succeeded.
//
// The guard records how many exceptions are in flight when the call
// starts. Its destructor counts again: an equal count means the call
// returned normally, and invalidate_tables runs. When an exception ends
// the call, the cache keys keep their values.
// ---------------------------------------------------------------------------
struct reset_after {
  const int exceptions_on_entry = std::uncaught_exceptions();

  ~reset_after()
  {
    if (std::uncaught_exceptions() == exceptions_on_entry) {
      invalidate_tables();
    }
  }
};

// ---------------------------------------------------------------------------
// Register pip functions together with their call guards:
//   - def adds a function with team_guard (the thread request);
//   - mutate adds a function that changes the model, with team_guard and
//     reset_after: the cached tables are invalidated after a successful
//     call.
// Both forward their arguments unchanged to pybind11::module_::def (name,
// callable, then docstring, py::arg and py::kw_only entries) and append
// the guard.
//
// def and mutate are the only templates in this file. The bound functions
// differ in argument and return types, so neither one signature nor
// std::function can take them all. The template keeps the guard rule in
// one place; without it a forgotten guard would be a hidden bug.
//
// The struct holds a reference to the module instead of deriving from it
// (composition). This keeps helper functions from silently converting
// this scope to a plain pybind11 module and losing the guards.
// ---------------------------------------------------------------------------
struct guarded_scope {
  pybind11::module_& target;  // module that receives the functions

  template<class... Args>
  void def(Args&&... args)
  {
    target.def(std::forward<Args>(args)..., pybind11::call_guard<team_guard>());
  }

  template<class... Args>
  void mutate(Args&&... args)
  {
    target.def(std::forward<Args>(args)...,
               pybind11::call_guard<team_guard, reset_after>());
  }
};
} // namespace standalone
} // namespace cosmolike_interface

// ---------------------------------------------------------------------------
// Macros for registration code that both builds compile, such as the
// FAST-PT, covariance and 3PCF bindings, which call module.def directly:
//   - COSMOLIKE_PIP_KW_ONLY is pybind11::kw_only() and its comma. Write it
//     before the keyword-only py::arg entries, with no comma after it;
//   - COSMOLIKE_PIP_TEAM_GUARD adds the call guard of guarded_scope::def;
//   - COSMOLIKE_PIP_MUTATOR adds the call guards of guarded_scope::mutate.
// Write the two guard macros after the last argument, with no comma before
// them: each supplies its own. In a project build all three are empty:
// the arguments can also be passed by position, and no guard runs.
// ---------------------------------------------------------------------------
#define COSMOLIKE_PIP_KW_ONLY ::pybind11::kw_only(),
#define COSMOLIKE_PIP_TEAM_GUARD \
  , ::pybind11::call_guard<::cosmolike_interface::standalone::team_guard>()
#define COSMOLIKE_PIP_MUTATOR \
  , ::pybind11::call_guard<::cosmolike_interface::standalone::team_guard, \
                           ::cosmolike_interface::standalone::reset_after>()
#else
#define COSMOLIKE_PIP_KW_ONLY
#define COSMOLIKE_PIP_TEAM_GUARD
#define COSMOLIKE_PIP_MUTATOR
#endif

#endif // COSMOLIKE_STANDALONE_CHECKS_STANDALONE_HPP
