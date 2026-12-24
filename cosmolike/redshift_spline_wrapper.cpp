#include "cosmolike/redshift_spline_wrapper.hpp"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/cmb_data_vector/redshift_spline_cmb.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/standalone/checks_standalone.hpp"

// ---------------------------------------------------------------------------
// Redshift distributions, lensing efficiencies and mean redshifts for the
// pip module _cosmolike_core (only that module compiles this file).
//
// Each scalar function checks its input and the installed sample or
// tables (checks_standalone.hpp), then calls one C reader:
//   - a bad value throws std::invalid_argument (Python ValueError);
//   - a missing sample or table throws std::runtime_error (RuntimeError).
// The C readers keep their own checks, which end the process.
//
// Each array overload repeats the scalar call in a serial loop
// (standalone::evaluate) and returns one value per input, in input order.
// The first bad entry throws.
//
// Cache effects: no function here changes a cache key. The C readers
// build their tables (n(z) splines, the g_tomo table, the mean
// redshifts) on first use and reuse them until the tags of the sample,
// the photo-z parameters, the cosmology or Ntable change.
// ---------------------------------------------------------------------------
namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// Source n(z) of bin ni at redshift z after the photo-z shift
// (nz_source_photoz): the interpolated normalized histogram, 0 outside
// the tabulated range.
//
// Parameters:
//   z  - redshift; must be finite
//   ni - source bin in [0, shear_nbin); needs an installed source sample
//
// Returns:
//   n_ni(z), per unit redshift
// ---------------------------------------------------------------------------
double zdistr_photoz_cpp(double z, int ni)
{
  standalone::finite(z, "z");
  standalone::source();
  standalone::bin(ni, redshift.shear_nbin);
  return nz_source_photoz(z, ni);
}

// ---------------------------------------------------------------------------
// Lens n(z) of bin ni at redshift z after the photo-z shift and stretch
// (nz_lens_photoz), 0 outside the bin's support.
//
// Parameters:
//   z  - redshift; must be finite
//   ni - lens bin in [0, clustering_nbin); needs an installed lens sample
//        with a finite stretch > 0 in every bin
//
// Returns:
//   n_ni(z), per unit redshift
// ---------------------------------------------------------------------------
double pf_photoz_cpp(double z, int ni)
{
  standalone::finite(z, "z");
  standalone::lens();
  standalone::bin(ni, redshift.clustering_nbin);
  return nz_lens_photoz(z, ni);
}

// ---------------------------------------------------------------------------
// Lensing efficiency g(a) of source bin ni (g_tomo): the geometric weight
// of all sources of the bin behind scale factor a. It is 0 outside the
// tabulated a range.
//
// Parameters:
//   a  - scale factor; 0 < a <= 1 with 1/a finite
//   ni - source bin in [0, shear_nbin)
//
// Needs initialize(), the distance table and a source sample.
//
// Returns:
//   g(a), dimensionless
// ---------------------------------------------------------------------------
double g_tomo_cpp(double a, int ni)
{
  standalone::scale(a);
  standalone::accuracy();
  standalone::distance();
  standalone::source();
  standalone::bin(ni, redshift.shear_nbin);
  return g_tomo(a, ni);
}

// ---------------------------------------------------------------------------
// Lensing efficiency of the CMB source plane (g_cmb):
//
//   g_cmb(a) = f_K(chi_* - chi(a)) / f_K(chi_*),
//
// with chi_* = chi(1/1091), the distance to z = 1090. It is 0 at and
// behind the source plane, a <= 1/1091.
//
// Above 1/1091 the wrapper first checks f_K(chi_*), the denominator: a
// value that is not finite and > 0 throws std::runtime_error
// (RuntimeError), where g_cmb would end the process.
//
// Parameters:
//   a - scale factor; 0 < a <= 1 with 1/a finite. Needs the distance
//       table and a finite Omega_m > 0 (f_K reads the curvature).
//
// Returns:
//   g_cmb(a), dimensionless
// ---------------------------------------------------------------------------
double g_cmb_cpp(double a)
{
  standalone::scale(a);
  standalone::distance();
  standalone::matter_density();
  if (a > 1.0/1091.0) {
    const double source_distance = f_K(chi(1.0/1091.0));
    if (!(source_distance > 0.0) || !std::isfinite(source_distance)) {
      throw std::runtime_error("Invalid CMB source-plane distance");
    }
  }
  return g_cmb(a);
}

// Array overload of zdistr_photoz_cpp: n_ni(z(i)) for every z(i).
arma::Col<double> zdistr_photoz_cpp(const arma::Col<double>& z, int ni)
{
  return standalone::evaluate(z, [ni](double value) {
    return zdistr_photoz_cpp(value, ni);
  });
}

// Array overload of pf_photoz_cpp: n_ni(z(i)) for every z(i).
arma::Col<double> pf_photoz_cpp(const arma::Col<double>& z, int ni)
{
  return standalone::evaluate(z, [ni](double value) {
    return pf_photoz_cpp(value, ni);
  });
}

// Array overload of g_tomo_cpp: g(a(i)) of bin ni for every a(i).
arma::Col<double> g_tomo_cpp(const arma::Col<double>& a, int ni)
{
  return standalone::evaluate(a, [ni](double value) {
    return g_tomo_cpp(value, ni);
  });
}

// Array overload of g_cmb_cpp: g_cmb(a(i)) for every a(i).
arma::Col<double> g_cmb_cpp(const arma::Col<double>& a)
{
  return standalone::evaluate(a, [](double value) {
    return g_cmb_cpp(value);
  });
}

// ---------------------------------------------------------------------------
// Mean redshift of every source bin with the current photo-z shifts
// (zmean_source): the shifted first moment over the shifted
// normalization, on z >= 0.
//
// Needs an installed source sample. A bin with no finite mean throws
// std::invalid_argument (ValueError).
//
// Returns:
//   column of length shear_nbin, in bin order
// ---------------------------------------------------------------------------
arma::Col<double> zmean_source_cpp()
{
  standalone::source();
  arma::Col<double> means(redshift.shear_nbin, arma::fill::none);
  for (int i = 0; i < redshift.shear_nbin; ++i) {
    means(i) = zmean_source(i);
  }
  if (!means.is_finite()) {
    throw std::invalid_argument("Source bin has no finite mean at z >= 0");
  }
  return means;
}

// ---------------------------------------------------------------------------
// Mean redshift of every lens bin with the current shift dz and stretch
// (zmean_all). The stretch acts about the fiducial mean m, so the mean
// is m + dz while the moved bin stays at z >= 0. A bin moved partly
// below z = 0 is renormalized on z >= 0. The fiducial means, the stretch
// pivots, do not change.
//
// Needs an installed lens sample with a finite stretch > 0 in every bin.
// A bin with no support left at z >= 0 gives NaN, which throws
// std::invalid_argument (ValueError).
//
// Returns:
//   column of length clustering_nbin, in bin order
// ---------------------------------------------------------------------------
arma::Col<double> zmean_lens_cpp()
{
  standalone::lens();
  arma::Col<double> means(redshift.clustering_nbin, arma::fill::none);
  zmean_all(means.memptr());
  if (!means.is_finite()) {
    throw std::invalid_argument("Lens bin has no finite mean at z >= 0");
  }
  return means;
}
}
