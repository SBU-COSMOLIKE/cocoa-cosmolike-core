#ifndef COSMOLIKE_STANDALONE_CHECKS_HPP
#define COSMOLIKE_STANDALONE_CHECKS_HPP

#include "cosmolike/structs.h"
#include "cosmolike/IA.h"
#include "cosmolike/bias.h"
#include "cosmolike/pt_cfastpt.h"
#include <armadillo>
#include <algorithm>
#include <cmath>
#include <climits>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
#include "cosmolike/cosmo3D.h"
#include "cosmolike/covariances/spectra_cov.h"
#include "cosmolike/redshift_spline.h"
#include <sstream>
#endif

namespace cosmolike_interface::standalone
{
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
inline void covariance_zero_redshift()
{
  for (int i = 0; i < redshift.clustering_nbin; ++i) {
    const double density = nz_lens_photoz(0.0, i);
    if (0.0 != density) {
      std::ostringstream out;
      out << "Covariance lensing efficiency requires n(z=0)=0, but lens bin "
          << i << " has n(0)=" << density
          << " (shift=" << nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][i]
          << ", stretch=" << nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][i]
          << ")";
      throw std::invalid_argument(out.str());
    }
  }
  for (int i = 0; i < redshift.shear_nbin; ++i) {
    const double density = nz_source_photoz(0.0, i);
    if (0.0 != density) {
      std::ostringstream out;
      out << "Covariance lensing efficiency requires n(z=0)=0, but source bin "
          << i << " has n(0)=" << density
          << " (shift=" << nuisance.photoz[PHOTOZ_SOURCE][PHOTOZ_SHIFT][i]
          << ")";
      throw std::invalid_argument(out.str());
    }
  }
}

inline void covariance_far_edge(double amin)
{
  covariance_tail_error tail;
  const int status = covariance_far_edge_cov(amin, &tail);
  if (status < 0) {
    throw std::invalid_argument("Covariance far scale factor amin must be finite and inside (0,1)");
  }
  if (status > 0) {
    std::ostringstream out;
    out << "Covariance far edge: " << tail.sample << " bin " << tail.bin
        << " drops fraction " << tail.dropped << " beyond z_far=" << 1.0/amin-1.0
        << "; extend the radial integration to zmax=" << tail.zmax;
    throw std::invalid_argument(out.str());
  }
}
#endif

inline void finite(double x, const char* name)
{
  if (!std::isfinite(x)) {
    throw std::invalid_argument(std::string(name) + " must be finite");
  }
}

inline void positive(double x, const char* name)
{
  finite(x, name);
  if (!(x > 0.0)) {
    throw std::invalid_argument(std::string(name) + " must be positive");
  }
}

inline void scale(double a)
{
  if (!(a > 0.0 && a <= 1.0) || !std::isfinite(1.0/a)) {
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
  if (Ntable.N_a < 2 || !(limits.a_min > 0.0 && limits.a_min < 1.0)) {
    throw std::runtime_error("Call cosmolike_core.initialize() first");
  }
}

inline void distance()
{
  if (!cosmology.chi || Ntable.chi_nz < 3 ||
      !cosmology.chi_bucket || Ntable.chi_nbucket <= 0) {
    throw std::runtime_error("Install the distance table first");
  }
}

inline void growth()
{
  if (!cosmology.G || Ntable.G_nz < 2) {
    throw std::runtime_error("Install the growth table first");
  }
}

inline void linear_power()
{
  if (!cosmology.lnPL || Ntable.lnPL_nk < 2 || Ntable.lnPL_nz < 2) {
    throw std::runtime_error("Install the linear matter power table first");
  }
}

inline void power()
{
  if (std::strcmp(cosmology.pdelta_runmode, "linear") == 0) {
    linear_power();
  } else if (!cosmology.lnP || Ntable.lnP_nk < 2 || Ntable.lnP_nz < 2) {
    throw std::runtime_error("Install the nonlinear matter power table first");
  }
}

inline void matter_density()
{
  if (!(cosmology.Omega_m > 0.0) || !std::isfinite(cosmology.Omega_m)) {
    throw std::runtime_error("Install a cosmology with positive matter density first");
  }
}

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
inline void power_redshift(double required)
{
  linear_power();
  const double last = cosmology.lnPL[Ntable.lnPL_nk][Ntable.lnPL_nz-1];
  if (!(last >= required)) {
    std::ostringstream message;
    message << "The power grid z_2D ends at " << last
            << ". Extend it through z=" << required << " for this calculation.";
    throw std::invalid_argument(message.str());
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
    std::ostringstream message;
    message << "The nonlinear power grid z_2D ends at " << last
            << ". Extend it through z=" << required << " for CMB lensing.";
    throw std::invalid_argument(message.str());
  }
}

// Call after projection() has checked all three table pointers.
inline void projection_redshift(double required)
{
  power_redshift(required);
  const double last_chi = cosmology.chi[0][Ntable.chi_nz-1];
  const double last_growth = cosmology.G[0][Ntable.G_nz-1];
  if (!(last_chi >= required && last_growth >= required)) {
    std::ostringstream message;
    message << "Distance z_1D ends at " << last_chi
            << " and growth z_G at " << last_growth
            << ". Extend both through z=" << required << " for this projection.";
    throw std::invalid_argument(message.str());
  }
}

inline void nonlimber_distance(double first_a, double near_chi, int lmax)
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
  if (!(a > 0.0 && a < 1.0)) {
    throw std::invalid_argument(
        "nonlimber_chi_min maps outside 0 < a < 1. Choose a resolved distance.");
  }
  const auto point = chi_all(a);
  if (!(f_K(point.chi) > 0.0 && point.dchida > 0.0)
      || !std::isfinite(point.chi) || !std::isfinite(point.dchida)) {
    throw std::invalid_argument(
        "nonlimber_chi_min needs a positive radial distance and slope. "
        "Check the distance table and its lower endpoint.");
  }
}
#endif

inline void variance(double a, int field)
{
  accuracy();
  scale(a);
  if (a < limits.a_min) {
    throw std::invalid_argument("a is below the variance table's minimum scale factor");
  }
  if (field != 0 && field != 1) {
    throw std::invalid_argument("field must be 0 (total matter) or 1 (cold matter)");
  }
  linear_power();
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  // Compare in scale factor. The inverse conversion can round a request
  // at the last available redshift to a point just outside the table.
  const double last = cosmology.lnPL[Ntable.lnPL_nk][Ntable.lnPL_nz - 1];
  if (!std::isfinite(last) || last <= 0.0 || a < 1.0 / (1.0 + last)) {
    throw std::invalid_argument("The power grid z_2D does not cover this scale factor");
  }
#endif
  matter_density();
  if (field == 1 && !cosmology.lnPL_cb) {
    throw std::runtime_error("Install the linear cold-matter (cb) power table first");
  }
  if (cosmology.lnPL_cb &&
      !(cosmology.Omega_m > cosmology.Omega_nu)) {
    throw std::runtime_error("Cold-matter density must be positive");
  }
}

inline void source()
{
  if (Ntable.nz_fine_sampling_factor < 1 ||
      !redshift.shear_zdist_table || redshift.shear_nbin <= 0 ||
      redshift.shear_zdist_table_nbin != redshift.shear_nbin) {
    throw std::runtime_error("Install the source redshift sample first");
  }
}

inline void lens()
{
  if (Ntable.nz_fine_sampling_factor < 1 ||
      !redshift.clustering_zdist_table || redshift.clustering_nbin <= 0 ||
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

inline void bin(int ni, int nbin)
{
  if (ni < 0 || ni >= nbin) {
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
        (nuisance.bs2_is_free && BS2_PER_BIN == like.galaxy_bias_model[GB_BS2] &&
         0.0 != nuisance.gb[GB_BS2][i]) ||
        (B3_PER_BIN == like.galaxy_bias_model[GB_B3NL] &&
         0.0 != nuisance.gb[GB_B3NL][i]);
  }
  if (!include_HOD_GX && needs_b2 && !has_b2) {
    throw std::invalid_argument("bK, b3 or free bs2 needs nonzero b2 in some bin");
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
    if (!(nuisance.hod[i][0] >= 10.0 && nuisance.hod[i][0] <= 16.0) ||
        !(nuisance.hod[i][1] > 0.0)) {
      throw std::runtime_error("Install HOD parameters for every lens bin first");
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
  if (l.is_empty() || l.n_elem > INT_MAX || !l.is_finite() || l.min() <= 0.0) {
    throw std::invalid_argument("Multipoles must be nonempty, finite and positive");
  }
}

template<class Function>
arma::Col<double> evaluate(const arma::Col<double>& values, Function function)
{
  arma::Col<double> result(values.n_elem, arma::fill::none);
  // Evaluate serially: the first call to a C kernel can initialize a cache.
  for (arma::uword i = 0; i < values.n_elem; ++i) {
    result(i) = function(values(i));
  }
  return result;
}
}
#endif
