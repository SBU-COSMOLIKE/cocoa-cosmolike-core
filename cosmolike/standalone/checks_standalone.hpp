#ifndef COSMOLIKE_STANDALONE_CHECKS_STANDALONE_HPP
#define COSMOLIKE_STANDALONE_CHECKS_STANDALONE_HPP

// Shared preflight checks for the standalone Python bindings. The module
// fills the role that project interfaces fill for survey likelihoods.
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

inline void finite(
    double x,
    std::string_view name)
{
  if (!std::isfinite(x)) {
    throw std::invalid_argument(std::string(name) + " must be finite");
  }
}

inline void positive(
    double x,
    std::string_view name)
{
  finite(x, name);
  if (!(0.0 < x)) {
    throw std::invalid_argument(std::string(name) + " must be positive");
  }
}

inline void scale(double a)
{
  if (!(0.0 < a && 1.0 >= a) || !std::isfinite(1.0/a)) {
    throw std::invalid_argument("a must satisfy 0 < a <= 1");
  }
}

inline void wavenumber(double k)
{
  positive(k, "k");
  positive(k/cosmology.coverH0, "k in h/Mpc");
}

inline void accuracy()
{
  if (2 > Ntable.N_a || !(0.0 < limits.a_min && 1.0 > limits.a_min)) {
    throw std::runtime_error("Call cosmolike_core.initialize() first");
  }
}

inline void distance()
{
  if (!cosmology.chi || 3 > Ntable.chi_nz ||
      !cosmology.chi_bucket || 0 >= Ntable.chi_nbucket) {
    throw std::runtime_error("Install the distance table first");
  }
}

inline void growth()
{
  if (!cosmology.G || 2 > Ntable.G_nz) {
    throw std::runtime_error("Install the growth table first");
  }
}

inline void linear_power()
{
  if (!cosmology.lnPL || 2 > Ntable.lnPL_nk || 2 > Ntable.lnPL_nz) {
    throw std::runtime_error("Install the linear matter power table first");
  }
}

inline void power()
{
  if (0 == std::strcmp(cosmology.pdelta_runmode, "linear")) {
    linear_power();
  } else if (!cosmology.lnP || 2 > Ntable.lnP_nk || 2 > Ntable.lnP_nz) {
    throw std::runtime_error("Install the nonlinear matter power table first");
  }
}

inline void matter_density()
{
  if (!(0.0 < cosmology.Omega_m) || !std::isfinite(cosmology.Omega_m)) {
    throw std::runtime_error(
        "Install a cosmology with positive matter density first");
  }
}

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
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

// CMB lensing follows the Pdelta mode. Halo variance always uses linear power.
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

// Call after projection() has checked all three table pointers.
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

inline void nonlimber_distance(
    double first_a,
    double near_chi,
    int lmax)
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

inline void variance(
    double a,
    int field)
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

inline void source()
{
  if (1 > Ntable.nz_fine_sampling_factor ||
      !redshift.shear_zdist_table || 0 >= redshift.shear_nbin ||
      redshift.shear_zdist_table_nbin != redshift.shear_nbin) {
    throw std::runtime_error("Install the source redshift sample first");
  }
}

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

inline void bin(
    int ni,
    int nbin)
{
  if (0 > ni || ni >= nbin) {
    throw std::invalid_argument("Tomographic bin index is out of range");
  }
}

inline void ia_tables()
{
  if (IA_MODEL_TATT == nuisance.IA_MODEL && nuisance.IA_code &&
      !is_FPT_IA_from_python()) {
    throw std::runtime_error("Install the Python IA FAST-PT table first");
  }
}

inline void bias_table()
{
  if (nuisance.IA_code && !is_FPT_bias_from_python()) {
    throw std::runtime_error("Install the Python bias FAST-PT table first");
  }
}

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

void shear_projection(bool limber = true);

inline void projection()
{
  accuracy();
  matter_density();
  distance();
  growth();
  linear_power();
  power();
}

inline void multipoles(const arma::Col<double>& l)
{
  if (l.is_empty() || INT_MAX < l.n_elem || !l.is_finite() || 0.0 >= l.min()) {
    throw std::invalid_argument(
        "Multipoles must be nonempty, finite and positive");
  }
}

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

// These annotations disappear from the Cocoa bindings. Only the standalone
// module owns a thread request separate from its caller's OpenMP settings.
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
inline std::atomic<int> requested_threads{0};

// OpenMP allows one thread count per nesting level. Use the first only
// after checking the entire list, including its separators and last field.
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

inline int thread_request()
{
  return requested_threads.load(std::memory_order_relaxed);
}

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

// A call guard lives for one native call, including exception unwinding.
// With no explicit request, leave the OpenMP runtime completely untouched.
struct team_guard {
#ifdef _OPENMP
  int previous = 0;
  int dynamic = 0;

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

inline void invalidate_tables()
{
  Ntable.random = cosmolike_next_tag();
  tomo.random_ggl = cosmolike_next_tag();
  cluster.random_pairs = cosmolike_next_tag();
}

struct reset_after {
  const int exceptions_on_entry = std::uncaught_exceptions();

  ~reset_after()
  {
    if (std::uncaught_exceptions() == exceptions_on_entry) {
      invalidate_tables();
    }
  }
};

// Composition keeps helper functions from silently converting this scope
// to a plain pybind11 module and losing the guards.
struct guarded_scope {
  pybind11::module_& target;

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
