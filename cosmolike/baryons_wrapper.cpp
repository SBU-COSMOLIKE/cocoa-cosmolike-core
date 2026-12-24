#include "cosmolike/baryons_wrapper.hpp"
#include "cosmolike/standalone/checks_standalone.hpp"
#include "cosmolike/cosmo3D.h"

// ---------------------------------------------------------------------------
// Baryonic suppression of the matter power for the pip module
// _cosmolike_core (only that module compiles this file):
//
//   S(k, a) = P_hydro(k, a) / P_DMO(k, a),
//
// the power of a hydrodynamical simulation over that of its
// dark-matter-only twin. PkRatio_baryons (cosmo3D.c) interpolates
// log10 S bilinearly on the loaded scenario's (log10 k, a) grid. With no
// scenario loaded it returns 1.
//
// A bad k or a throws std::invalid_argument (checks_standalone.hpp), and
// pybind11 raises it as a Python ValueError. The functions keep no state
// and change no cache key.
// ---------------------------------------------------------------------------
namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// S(k, a) at one wavenumber and one scale factor.
//
// Parameters:
//   k - wavenumber in (c/H0)^-1 (k[h/Mpc]*coverH0); k and k/coverH0 must
//       be finite and > 0
//   a - scale factor; 0 < a <= 1 with 1/a finite
//
// Returns:
//   S(k, a), dimensionless
// ---------------------------------------------------------------------------
double baryon_ratio_cpp(double k, double a)
{
  standalone::wavenumber(k);
  standalone::scale(a);
  return PkRatio_baryons(k, a);
}

// S at many k and one a: entry i is baryon_ratio_cpp(k(i), a). The loop
// is serial (standalone::evaluate), and the first bad entry throws. The
// result has the length and order of k.
arma::Col<double> baryon_ratio_cpp(const arma::Col<double>& k, double a)
{
  return standalone::evaluate(k, [a](double value) {
    return baryon_ratio_cpp(value, a);
  });
}

// S at one k and many a: entry i is baryon_ratio_cpp(k, a(i)), as above.
arma::Col<double> baryon_ratio_cpp(double k, const arma::Col<double>& a)
{
  return standalone::evaluate(a, [k](double value) {
    return baryon_ratio_cpp(k, value);
  });
}

// S on the grid of every k and every a: a matrix of shape (n_k, n_a)
// whose column i is the k-array overload at a(i). Rows follow k, columns
// follow a.
arma::Mat<double> baryon_ratio_cpp(const arma::Col<double>& k, const arma::Col<double>& a)
{
  arma::Mat<double> ratio(k.n_elem, a.n_elem, arma::fill::none);
  for (arma::uword i = 0; i < a.n_elem; ++i) {
    ratio.col(i) = baryon_ratio_cpp(k, a(i));
  }
  return ratio;
}
}
