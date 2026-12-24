#include "cosmolike/cosmo3D_wrapper.hpp"
#include "cosmolike/interactive_failure.hpp"
#include "cosmolike/standalone/checks_standalone.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include "cosmolike/structs.h"
#include <spdlog/spdlog.h>
#include "cosmolike/cosmo3D.h"

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// HALO-MODEL INPUTS FROM cosmo3D.c
//
// The halo model is built on top of these; the unit tests compare the
// halo-model spectra against them on large scales, where the 2-halo
// term must reduce to them.
//
// Each reader checks its input and the table it reads before calling
// cosmo3D.c; a failed check gives spdlog::critical + exit(1). The project
// interface.cpp binds the variance sigma2_field of cosmo3D.c directly,
// without a wrapper.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Linear growth factor D(a), normalized to D(1) = 1.
//
// Calls cosmo3D.c growfac (interpolated from the growth table the
// likelihood hands over through set_growth in cosmo3D_interface.cpp).
//
// Validation: a growth table installed, and 0 < a <= 1 with 1/a finite;
// else spdlog::critical + exit(1).
//
// Parameters:
//   a - scale factor
//
// Returns:
//   D(a), dimensionless
// ---------------------------------------------------------------------------
double growfac_cpp(
    const double a   // scale factor
  )
{
  static constexpr std::string_view fname = "growfac_cpp";
  if (!cosmology.G || !(0.0 < a && 1.0 >= a) ||
      !std::isfinite(1.0/a)) {
    fail_interactive("{} requires a growth table and 0 < a <= 1", fname);
  }
  return growfac(a);
}

// ---------------------------------------------------------------------------
// Linear matter power spectrum at one (k, a).
//
// Calls cosmo3D.c p_lin (interpolated from the likelihood's linear P(k, z)).
//
// Validation, each failure spdlog::critical + exit(1): k finite and > 0;
// a finite, 0 < a <= 1 and 1/a finite; a linear P(k) table installed
// (set_linear_power_spectrum).
//
// Parameters:
//   k - wavenumber in (c/H0)^-1 units (k[h/Mpc]*coverH0)
//   a - scale factor
//
// Returns:
//   P_lin(k, a) in (c/H0)^3 units
// ---------------------------------------------------------------------------
double p_lin_cpp(
    const double k,   // wavenumber in (c/H0)^-1
    const double a    // scale factor
  )
{
  static constexpr std::string_view fname = "p_lin_cpp";
  if (!std::isfinite(k) || !(k/cosmology.coverH0 > 0.0) ||
      !std::isfinite(a) || !(0.0 < a && 1.0 >= a) || !std::isfinite(1.0/a)) {
    fail_interactive("{}: invalid k = {} or a = {}", fname, k, a);
  }
  if (!cosmology.lnPL) {
    fail_interactive("{} requires a linear power table", fname);
  }
  return p_lin(k, a);
}

// ---------------------------------------------------------------------------
// Matter power spectrum of the run mode at one (k, a): nonlinear
// (Halofit or emulator table) unless the run mode is linear.
//
// Calls cosmo3D.c Pdelta.
//
// Validation, each failure spdlog::critical + exit(1): the k and a
// checks of p_lin_cpp, and the table of the run mode installed: the
// linear P(k) when cosmology.pdelta_runmode is "linear", else the nonlinear
// one (set_non_linear_power_spectrum).
//
// Parameters:
//   k - wavenumber in (c/H0)^-1 units (k[h/Mpc]*coverH0)
//   a - scale factor
//
// Returns:
//   P(k, a) in (c/H0)^3 units
// ---------------------------------------------------------------------------
double Pdelta_cpp(
    const double k,   // wavenumber in (c/H0)^-1
    const double a    // scale factor
  )
{
  static constexpr std::string_view fname = "Pdelta_cpp";
  if (!std::isfinite(k) || !(k/cosmology.coverH0 > 0.0) ||
      !std::isfinite(a) || !(0.0 < a && 1.0 >= a) || !std::isfinite(1.0/a)) {
    fail_interactive("{}: invalid k = {} or a = {}", fname, k, a);
  }
  const bool linear = 0 == std::strcmp(cosmology.pdelta_runmode, "linear");
  if (linear ? !cosmology.lnPL : !cosmology.lnP) {
    fail_interactive("{} requires a power table for the run mode", fname);
  }
  return Pdelta(k, a);
}


arma::Col<double> growfac_vec_cpp(const arma::Col<double>& a)
{
  standalone::growth();
  return standalone::evaluate(a, [](double value) {
    standalone::scale(value);
    return growfac_cpp(value);
  });
}

arma::Col<double> p_lin_vec_cpp(const arma::Col<double>& k, double a)
{
  standalone::linear_power();
  standalone::scale(a);
  return standalone::evaluate(k, [a](double value) {
    standalone::wavenumber(value);
    return p_lin_cpp(value, a);
  });
}

arma::Col<double> Pdelta_vec_cpp(const arma::Col<double>& k, double a)
{
  standalone::power();
  standalone::scale(a);
  return standalone::evaluate(k, [a](double value) {
    standalone::wavenumber(value);
    return Pdelta_cpp(value, a);
  });
}

// Range checks of the distance readers chi_cpp, a_chi_cpp and
// hoverh0_cpp. Only pip builds (COSMOLIKE_STANDALONE_EXCEPTIONS) run
// them; the C readers of cosmo3D.c are unchanged.
//
// The distance table is piecewise uniform in z. A gap is an interior
// piece of two nodes whose spacing exceeds ten times that of both
// neighbors, such as the jump from z of about 50 to the CMB block at
// z = 1070 of the default table. Linear interpolation across a gap
// misses the curvature of chi(z), so the readers raise
// std::invalid_argument there and outside the table:
//   - chi and a_chi refuse the open interval between the two gap nodes;
//   - hoverh0 differentiates on the nodes k-1 .. k+2 around the first
//     gap node k, so it refuses that wider interval.
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
namespace
{
bool distance_gap(int segment)
{
  if (2 != Ntable.chi_z_seg_len[segment]) {
    return false;
  }
  const double *inv_dx = cosmology.chi_z_seg_inv_dx;
  const double dx = 1.0 / inv_dx[segment];
  return dx > 10.0 * std::max(1.0 / inv_dx[segment-1],
                              1.0 / inv_dx[segment+1]);
}

double scale_at_distance_node(int node)
{
  return 1.0 / (1.0 + cosmology.chi[0][node]);
}

void validate_distance_scale(double a, bool derivative)
{
  // Compare in scale-factor units to keep tabulated endpoints valid
  // when converting from redshift and back rounds by a few bits.
  if (a > scale_at_distance_node(0) ||
      a < scale_at_distance_node(Ntable.chi_nz-1)) {
    throw std::invalid_argument(
        "Scale factor is outside the distance z_1D table");
  }
  for (int segment=1; segment<Ntable.chi_z_nseg-1; ++segment) {
    if (!distance_gap(segment)) {
      continue;
    }
    const int k = Ntable.chi_z_seg_start[segment];
    const int lower = derivative ? std::max(0, k-1) : k;
    const int upper = derivative ? std::min(Ntable.chi_nz-1, k+2) : k+1;
    if (a < scale_at_distance_node(lower) &&
        a > scale_at_distance_node(upper)) {
      throw std::invalid_argument(derivative
          ? "hoverh0 derivative stencil crosses a gap in the "
            "distance z_1D table"
          : "chi cannot interpolate across a gap in the distance z_1D table");
    }
  }
}

void validate_inverse_distance(double distance)
{
  const double* chi = cosmology.chi[1];
  if (distance < chi[0]/cosmology.coverH0 ||
      distance > chi[Ntable.chi_nz-1]/cosmology.coverH0) {
    throw std::invalid_argument("chi is outside the distance z_1D table");
  }
  for (int segment=1; segment<Ntable.chi_z_nseg-1; ++segment) {
    if (!distance_gap(segment)) {
      continue;
    }
    const int k = Ntable.chi_z_seg_start[segment];
    if (distance > chi[k]/cosmology.coverH0 &&
        distance < chi[k+1]/cosmology.coverH0) {
      throw std::invalid_argument(
          "a_chi cannot interpolate across a gap in the "
          "distance z_1D table");
    }
  }
}
}
#endif

double chi_cpp(double a)
{
  standalone::scale(a);
  standalone::distance();
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  validate_distance_scale(a, false);
#endif
  return chi(a);
}

double a_chi_cpp(double distance)
{
  standalone::distance();
  standalone::finite(distance, "chi");
  if (0.0 > distance || !std::isfinite(distance*cosmology.coverH0)) {
    throw std::invalid_argument("chi must be a nonnegative finite distance");
  }
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  validate_inverse_distance(distance);
#endif
  return a_chi(distance);
}

double f_K_cpp(double distance)
{
  standalone::finite(distance, "chi");
  standalone::matter_density();
  return f_K(distance);
}

double hoverh0_cpp(double a)
{
  standalone::scale(a);
  standalone::distance();
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  validate_distance_scale(a, true);
#endif
  return hoverh0(a);
}

double sigma2_field_cpp(double M, double a, int field)
{
  standalone::positive(M, "M");
  standalone::variance(a, field);
  return sigma2_field(M, a, field);
}

double sigma2_gauss_cpp(double R, double a)
{
  standalone::positive(R, "R");
  standalone::variance(a, 0);
  return sigma2_gauss(R, a);
}

std::tuple<double, double, double> bihalofit_background_cpp(double a)
{
  // Warm the Gaussian table using its public reader. Check both rows
  // consulted by rnl_gauss before asking the core for the unit crossing.
  (void) sigma2_gauss_cpp(1.0, a);
  if (!std::isfinite(a) || a < cosmology.sigma_gauss_data_a_min_pk ||
      1.0 < a) {
    throw std::invalid_argument(
        "BiHalofit scale factor is outside the power table");
  }
  const int first = cosmology.sigma_gauss_data_first_row;
  const double first_a = limits.a_min
      + first*cosmology.sigma_gauss_data_da;
  const double position = (a-limits.a_min)/cosmology.sigma_gauss_data_da;
  int lower = cosmology.sigma_gauss_data_has_partial_row && a < first_a ?
      cosmology.sigma_gauss_data_start_row : static_cast<int>(position);
  lower = std::max(lower, cosmology.sigma_gauss_data_start_row);
  lower = std::min(lower, Ntable.sigma_gauss_na-2);
  for (int row = lower; row <= lower + 1; ++row) {
    const double ymin = cosmology.sigma_gauss_data_inverse_y[row][0];
    const double dy = cosmology.sigma_gauss_data_inverse_y[row][1];
    const double ymax = ymin+(Ntable.sigma_gauss_ninv-1)*dy;
    if (!(0.0 >= ymin && 0.0 <= ymax)) {
      throw std::runtime_error(
          "Gaussian variance does not reach unity at a bracketing "
          "scale factor");
    }
  }
  return {rnl_gauss(a), neff_gauss(a), sigma8_matter(a)};
}

arma::Col<double> chi_cpp(const arma::Col<double>& a)
{
  return standalone::evaluate(a, [](double value) {
    return chi_cpp(value);
  });
}

arma::Col<double> a_chi_cpp(const arma::Col<double>& distance)
{
  return standalone::evaluate(distance, [](double value) {
    return a_chi_cpp(value);
  });
}

arma::Col<double> f_K_cpp(const arma::Col<double>& distance)
{
  return standalone::evaluate(distance, [](double value) {
    return f_K_cpp(value);
  });
}

arma::Col<double> hoverh0_cpp(const arma::Col<double>& a)
{
  return standalone::evaluate(a, [](double value) {
    return hoverh0_cpp(value);
  });
}

arma::Col<double> sigma2_field_cpp(
    const arma::Col<double>& M, double a, int field)
{
  return standalone::evaluate(M, [a, field](double value) {
    return sigma2_field_cpp(value, a, field);
  });
}

arma::Col<double> sigma2_gauss_cpp(const arma::Col<double>& R, double a)
{
  return standalone::evaluate(R, [a](double value) {
    return sigma2_gauss_cpp(value, a);
  });
}

}  // namespace cosmolike_interface
