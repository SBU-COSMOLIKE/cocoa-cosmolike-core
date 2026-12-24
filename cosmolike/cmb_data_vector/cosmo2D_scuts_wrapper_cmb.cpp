#include "cosmolike/cmb_data_vector/cosmo2D_scuts_wrapper_cmb.hpp"
#include "cosmolike/interactive_failure.hpp"

#include "cosmolike/basics.h"
#include "cosmolike/structs.h"
#include "cosmolike/cmb_data_vector/structs_cmb.h"
#include "cosmolike/cmb_data_vector/cosmo2D_cmb.h"
#include "cosmolike/cmb_data_vector/cosmo2D_scuts_cmb.h"

#include <climits>
#include <cmath>
#include <cstdlib>
#include <string_view>

namespace py = pybind11;
using namespace std::string_view_literals;

// ---------------------------------------------------------------------------
// Pybind-facing scale-cut responses of CMB lensing x cosmic shear (ks).
//
//   Python -> *_cpp overload (one point, or arrays)
//     -> *_cube helper (one batched C call, copied into an arma::Cube)
//     -> numpy array, carma-converted
//
// Layout of every array result: (wavenumber, multipole or angular bin,
// source bin). CMB lensing has one source plane, the last-scattering
// surface, so kappa carries no bin index.
//
// The C engines write into double*** tables. Only the *_cube helpers see
// them: each allocates one, calls the engine, copies the values and frees
// it before it returns.
//
// Side effects: the wrappers keep no state. The C engines build static
// tables on first use.
//
// Thread safety: call from one thread at a time. The engines share their
// static tables and run their own OpenMP loops.
// ---------------------------------------------------------------------------
namespace cosmolike_interface
{

// ---------------------------------------------------------------------------
// Stop unless the grid has a valid C dimension and every logarithm exists.
// This check can also be used when the caller needs k, not ln k.
//
// Validation, each failure through fail_interactive: at least one entry,
// at most INT_MAX entries, each finite and > 0.
//
// Parameters:
//   k     - wavenumbers in (Mpc/h)^-1
//   fname - name of the calling function, for the error message
//
// Returns:
//   nothing
// ---------------------------------------------------------------------------
static void check_wavenumbers(
    const arma::Col<double>& k,  // [nk], wavenumbers in (Mpc/h)^-1
    const std::string_view fname // calling function shown in an error
  )
{
  if (0 == k.n_elem || k.n_elem > INT_MAX) [[unlikely]] {
    fail_interactive("{}: k has {} entries, expected 1 to {}",
                     fname, k.n_elem, INT_MAX);
  }

  for (arma::uword i=0; i<k.n_elem; i++) {
    if (!std::isfinite(k(i)) || k(i) <= 0.0) [[unlikely]] {
      fail_interactive("{}: k({}) = {} must be finite and > 0", fname, i, k(i));
    }
  }
}

// ln k, computed only after validating the complete input grid.
static arma::Col<double> log_wavenumbers(
    const arma::Col<double>& k,
    const std::string_view fname
  )
{
  check_wavenumbers(k, fname);
  arma::Col<double> lnk(k.n_elem, arma::fill::none);
  for (arma::uword i=0; i<k.n_elem; i++) {
    lnk(i) = std::log(k(i));
  }
  return lnk;
}

// ---------------------------------------------------------------------------
// Stop unless every multipole is finite and >= 0.
//
// Parameters:
//   l     - multipoles
//   fname - name of the calling function, for the error message
// ---------------------------------------------------------------------------
static void check_multipoles(
    const arma::Col<double>& l,  // [nl], multipoles
    const std::string_view fname // calling function shown in an error
  )
{
  if (0 == l.n_elem || l.n_elem > INT_MAX) [[unlikely]] {
    fail_interactive("{}: l has {} entries, expected 1 to {}",
                     fname, l.n_elem, INT_MAX);
  }
  for (arma::uword i=0; i<l.n_elem; i++) {
    if (!std::isfinite(l(i)) || l(i) < 0.0) [[unlikely]] {
      fail_interactive("{}: l({}) = {} must be finite and >= 0",
                       fname, i, l(i));
    }
  }
}

// ---------------------------------------------------------------------------
// Stop unless the source sample has at least one bin.
static void check_source_sample(const std::string_view fname)
{
  if (redshift.shear_nbin <= 0) [[unlikely]] {
    fail_interactive("{}: set a source sample with at least one bin first",
                     fname);
  }
}

// Stop unless the source sample is loaded and ni is one of its bins.
//
// Parameters:
//   ni    - source redshift bin
//   fname - name of the calling function, for the error message
// ---------------------------------------------------------------------------
static void check_source_bin(
    const int ni,                // source redshift bin
    const std::string_view fname // calling function shown in an error
  )
{
  check_source_sample(fname);
  if (ni < 0 || ni >= redshift.shear_nbin) [[unlikely]] {
    fail_interactive("{}: source bin ni = {} must be in [0,{})",
                     fname, ni, redshift.shear_nbin);
  }
}

// ---------------------------------------------------------------------------
// Stop unless the angular bins and the filters of w_ks(theta) are set.
//
// Parameters:
//   fname - name of the calling function, for the error message
// ---------------------------------------------------------------------------
static void check_real_space(
    const std::string_view fname // calling function shown in an error
  )
{
  if (Ntable.Ntheta <= 0) [[unlikely]] {
    fail_interactive("{}: set the angular bins first", fname);
  }
  check_source_sample(fname);
  if (redshift.shear_nbin > INT_MAX / Ntable.Ntheta) [[unlikely]] {
    fail_interactive("{}: source bins {} by angular bins {} exceed INT_MAX",
                     fname, redshift.shear_nbin, Ntable.Ntheta);
  }
  if (cmb.lk_wxk[RANGE_MAX] <= 0) [[unlikely]] {
    fail_interactive("{}: call init_cmb_cross_correlation first", fname);
  }
}

// ---------------------------------------------------------------------------
// d ln C_ks / d ln k on a (k, l) grid, for every source bin.
//
// Engine: one dC_ks_dlnk_tomo_limber_work call. The argument 1 selects
// its normalized mode, dC/C.
//
// Parameters:
//   lnk  - ln k, with k in (Mpc/h)^-1
//   l    - multipoles
//   dlnC - output cube (nk, nl, shear_nbin)
//
// Returns:
//   nothing; the result is written into dlnC
// ---------------------------------------------------------------------------
static void dlnC_ks_dlnk_cube(
    const arma::Col<double>& lnk, // [nk], ln k, k in (Mpc/h)^-1
    const arma::Col<double>& l,   // [nl], multipoles
    arma::Cube<double>& dlnC      // output (nk, nl, shear_nbin)
  )
{
  const int nk = (int) lnk.n_elem;
  const int nl = (int) l.n_elem;
  const int nsource = redshift.shear_nbin;

  double*** tmp = (double***) malloc3d(nsource, nk, nl);
  dC_ks_dlnk_tomo_limber_work(lnk.memptr(), nk, l.memptr(), nl, nsource, 1,
                              tmp);

  for (int ni=0; ni<nsource; ni++) {
    for (int m=0; m<nk; m++) {
      for (int i=0; i<nl; i++) {
        dlnC(m, i, ni) = tmp[ni][m][i];
      }
    }
  }

  free(tmp);
}

// ---------------------------------------------------------------------------
// Response function RF(kmax, l) of C_ks (arXiv:2011.06469, eq 17) on a
// (kmax, l) grid, for every source bin.
//
// Engine: one RF_C_ks_tomo_limber_work call.
//
// Parameters:
//   lnkmax - ln kmax, with kmax in (Mpc/h)^-1
//   l      - multipoles
//   RF     - output cube (nk, nl, shear_nbin)
//
// Returns:
//   nothing; the result is written into RF
// ---------------------------------------------------------------------------
static void RF_C_ks_cube(
    const arma::Col<double>& lnkmax, // [nk], ln kmax, kmax in (Mpc/h)^-1
    const arma::Col<double>& l,      // [nl], multipoles
    arma::Cube<double>& RF           // output (nk, nl, shear_nbin)
  )
{
  const int nk = (int) lnkmax.n_elem;
  const int nl = (int) l.n_elem;
  const int nsource = redshift.shear_nbin;

  double*** tmp = (double***) malloc3d(nsource, nk, nl);
  RF_C_ks_tomo_limber_work(lnkmax.memptr(), nk, l.memptr(), nl, nsource, tmp);

  for (int ni=0; ni<nsource; ni++) {
    for (int m=0; m<nk; m++) {
      for (int i=0; i<nl; i++) {
        RF(m, i, ni) = tmp[ni][m][i];
      }
    }
  }

  free(tmp);
}

// ---------------------------------------------------------------------------
// Response function RF(kmax, theta) of w_ks (arXiv:2011.06469, eq 17) at
// every kmax, angular bin and source bin.
//
// Engine: one RF_w_ks_tomo_limber_work call.
//
// Parameters:
//   lnkmax - ln kmax, with kmax in (Mpc/h)^-1
//   RF     - output cube (nk, Ntheta, shear_nbin)
//
// Returns:
//   nothing; the result is written into RF
// ---------------------------------------------------------------------------
static void RF_w_ks_cube(
    const arma::Col<double>& lnkmax, // [nk], ln kmax, kmax in (Mpc/h)^-1
    arma::Cube<double>& RF           // output (nk, Ntheta, shear_nbin)
  )
{
  const int nk = (int) lnkmax.n_elem;
  const int nsource = redshift.shear_nbin;

  double*** tmp = (double***) malloc3d(nsource, nk, Ntable.Ntheta);
  RF_w_ks_tomo_limber_work(lnkmax.memptr(), nk, nsource, tmp);

  for (int ni=0; ni<nsource; ni++) {
    for (int m=0; m<nk; m++) {
      for (int i=0; i<Ntable.Ntheta; i++) {
        RF(m, i, ni) = tmp[ni][m][i];
      }
    }
  }

  free(tmp);
}

// ---------------------------------------------------------------------------
// d ln w_ks / d ln k at one wavenumber, for every angular and source bin.
// One wavenumber is already a full batch of the C engine.
//
// Parameters:
//   k - wavenumber in (Mpc/h)^-1; must be finite and > 0
//
// Returns:
//   arma::Mat (Ntheta, shear_nbin): rows = angular bin, columns = source
//   bin
// ---------------------------------------------------------------------------
arma::Mat<double> dlnw_ks_dlnk_tomo_cpp(
    const double k // wavenumber in (Mpc/h)^-1
  )
{
  static constexpr std::string_view fname = "dlnw_ks_dlnk_tomo_cpp"sv;
  check_real_space(fname);
  if (!std::isfinite(k) || k <= 0.0) [[unlikely]] {
    fail_interactive("{}: k = {} must be finite and > 0", fname, k);
  }

  arma::Mat<double> result(Ntable.Ntheta,
                           redshift.shear_nbin,
                           arma::fill::none);

  double* tmp = dlnw_ks_dlnk_tomo_nointerp(k); // [shear_nbin*Ntheta]
  for (int ni=0; ni<redshift.shear_nbin; ni++) {
    for (int i=0; i<Ntable.Ntheta; i++) {
      result(i, ni) = tmp[ni*Ntable.Ntheta + i];
    }
  }

  free(tmp);
  return result;
}

// ---------------------------------------------------------------------------
// d ln w_ks / d ln k at many wavenumbers. Serial loop: each call of the
// one-wavenumber overload is already a full batch over the bins.
//
// Parameters:
//   k - wavenumbers in (Mpc/h)^-1; each finite and > 0
//
// Returns:
//   numpy array (nk, Ntheta, shear_nbin)
// ---------------------------------------------------------------------------
py::array_t<double,py::array::f_style> dlnw_ks_dlnk_tomo_cpp(
    const arma::Col<double> k // [nk], wavenumbers in (Mpc/h)^-1
  )
{
  static constexpr std::string_view fname = "dlnw_ks_dlnk_tomo_cpp"sv;
  check_real_space(fname);
  check_wavenumbers(k, fname); // no unused ln k allocation

  arma::Cube<double> result(k.n_elem,
                            Ntable.Ntheta,
                            redshift.shear_nbin,
                            arma::fill::none);
  for (arma::uword m=0; m<k.n_elem; m++) {
    const arma::Mat<double> response = dlnw_ks_dlnk_tomo_cpp(k(m));

    for (arma::uword ni=0; ni<response.n_cols; ni++) {
      for (arma::uword i=0; i<response.n_rows; i++) {
        result(m, i, ni) = response(i, ni);
      }
    }
  }
  return carma::cube_to_arr(result);
}

// ---------------------------------------------------------------------------
// d ln C_ks / d ln k at one (k, l) and source bin; 0 when the Limber
// distance (l + 1/2)/k lies outside the redshift range of the bin.
//
// Point diagnostic: computes every source bin and returns one. A loop
// over (k, l, ni) should call the array overload once instead.
//
// Parameters:
//   k  - wavenumber in (Mpc/h)^-1; finite and > 0
//   l  - multipole; finite and >= 0
//   ni - source redshift bin, in [0, shear_nbin)
//
// Returns:
//   d ln C_ks / d ln k
// ---------------------------------------------------------------------------
double dlnC_ks_dlnk_tomo_limber_cpp(
    const double k, // wavenumber in (Mpc/h)^-1
    const double l, // multipole
    const int ni    // source redshift bin
  )
{
  static constexpr std::string_view fname = "dlnC_ks_dlnk_tomo_limber_cpp"sv;
  const arma::Col<double> ell = {l};
  const arma::Col<double> lnk = log_wavenumbers({k}, fname);
  check_multipoles(ell, fname);
  check_source_bin(ni, fname);

  arma::Cube<double> dlnC(1, 1, redshift.shear_nbin, arma::fill::none);
  dlnC_ks_dlnk_cube(lnk, ell, dlnC);
  return dlnC(0, 0, ni);
}

// ---------------------------------------------------------------------------
// d ln C_ks / d ln k on a (k, l) grid, for every source bin.
//
// Parameters:
//   k - wavenumbers in (Mpc/h)^-1; each finite and > 0
//   l - multipoles; each finite and >= 0
//
// Returns:
//   numpy array (nk, nl, shear_nbin)
// ---------------------------------------------------------------------------
py::array_t<double,py::array::f_style> dlnC_ks_dlnk_tomo_limber_cpp(
    const arma::Col<double> k, // [nk], wavenumbers in (Mpc/h)^-1
    const arma::Col<double> l  // [nl], multipoles
  )
{
  static constexpr std::string_view fname = "dlnC_ks_dlnk_tomo_limber_cpp"sv;
  const arma::Col<double> lnk = log_wavenumbers(k, fname);
  check_multipoles(l, fname);
  check_source_sample(fname);
  if (k.n_elem > static_cast<arma::uword>(INT_MAX) / l.n_elem) [[unlikely]] {
    fail_interactive("{}: k by l grid size {} by {} exceeds INT_MAX",
                     fname, k.n_elem, l.n_elem);
  }

  arma::Cube<double> dlnC(k.n_elem,
                          l.n_elem,
                          redshift.shear_nbin,
                          arma::fill::none);
  dlnC_ks_dlnk_cube(lnk, l, dlnC);
  return carma::cube_to_arr(dlnC);
}

// ---------------------------------------------------------------------------
// Response function RF(kmax, theta) of w_ks at one kmax, angular bin and
// source bin (arXiv:2011.06469, eq 17).
//
// Point diagnostic: computes every bin and returns one. A loop over
// (kmax, nt, ni) should call the array overload once instead.
//
// Parameters:
//   k  - cutoff wavenumber kmax in (Mpc/h)^-1; finite and > 0
//   nt - angular bin, in [0, Ntheta)
//   ni - source redshift bin, in [0, shear_nbin)
//
// Returns:
//   RF, dimensionless
// ---------------------------------------------------------------------------
double RF_w_ks_tomo_cpp(
    const double k, // cutoff wavenumber kmax in (Mpc/h)^-1
    const int nt,   // angular bin
    const int ni    // source redshift bin
  )
{
  static constexpr std::string_view fname = "RF_w_ks_tomo_cpp"sv;
  const arma::Col<double> lnkmax = log_wavenumbers({k}, fname);
  check_real_space(fname);
  check_source_bin(ni, fname);
  if (nt < 0 || nt >= Ntable.Ntheta) [[unlikely]] {
    fail_interactive("{}: angular bin nt = {} must be in [0,{})",
                     fname, nt, Ntable.Ntheta);
  }

  arma::Cube<double> RF(1,
                        Ntable.Ntheta,
                        redshift.shear_nbin,
                        arma::fill::none);
  RF_w_ks_cube(lnkmax, RF);
  return RF(0, nt, ni);
}

// ---------------------------------------------------------------------------
// Response function RF(kmax, theta) of w_ks on a kmax grid, for every
// angular and source bin (arXiv:2011.06469, eq 17).
//
// Parameters:
//   k - cutoff wavenumbers kmax in (Mpc/h)^-1; each finite and > 0
//
// Returns:
//   numpy array (nk, Ntheta, shear_nbin)
// ---------------------------------------------------------------------------
py::array_t<double,py::array::f_style> RF_w_ks_tomo_cpp(
    const arma::Col<double> k // [nk], cutoff wavenumbers in (Mpc/h)^-1
  )
{
  static constexpr std::string_view fname = "RF_w_ks_tomo_cpp"sv;
  const arma::Col<double> lnkmax = log_wavenumbers(k, fname);
  check_real_space(fname);

  arma::Cube<double> RF(k.n_elem,
                        Ntable.Ntheta,
                        redshift.shear_nbin,
                        arma::fill::none);
  RF_w_ks_cube(lnkmax, RF);
  return carma::cube_to_arr(RF);
}

// ---------------------------------------------------------------------------
// Response function RF(kmax, l) of C_ks at one kmax, multipole and source
// bin (arXiv:2011.06469, eq 17).
//
// Point diagnostic: computes every source bin and returns one. A loop
// over (kmax, l, ni) should call the array overload once instead.
//
// Parameters:
//   k  - cutoff wavenumber kmax in (Mpc/h)^-1; finite and > 0
//   l  - multipole; finite and >= 0
//   ni - source redshift bin, in [0, shear_nbin)
//
// Returns:
//   RF, dimensionless
// ---------------------------------------------------------------------------
double RF_C_ks_tomo_limber_cpp(
    const double k, // cutoff wavenumber kmax in (Mpc/h)^-1
    const double l, // multipole
    const int ni    // source redshift bin
  )
{
  static constexpr std::string_view fname = "RF_C_ks_tomo_limber_cpp"sv;
  const arma::Col<double> ell = {l};
  const arma::Col<double> lnkmax = log_wavenumbers({k}, fname);
  check_multipoles(ell, fname);
  check_source_bin(ni, fname);

  arma::Cube<double> RF(1, 1, redshift.shear_nbin, arma::fill::none);
  RF_C_ks_cube(lnkmax, ell, RF);
  return RF(0, 0, ni);
}

// ---------------------------------------------------------------------------
// Response function RF(kmax, l) of C_ks on a (kmax, l) grid, for every
// source bin (arXiv:2011.06469, eq 17).
//
// Parameters:
//   k - cutoff wavenumbers kmax in (Mpc/h)^-1; each finite and > 0
//   l - multipoles; each finite and >= 0
//
// Returns:
//   numpy array (nk, nl, shear_nbin)
// ---------------------------------------------------------------------------
py::array_t<double,py::array::f_style> RF_C_ks_tomo_limber_cpp(
    const arma::Col<double> k, // [nk], cutoff wavenumbers in (Mpc/h)^-1
    const arma::Col<double> l  // [nl], multipoles
  )
{
  static constexpr std::string_view fname = "RF_C_ks_tomo_limber_cpp"sv;
  const arma::Col<double> lnkmax = log_wavenumbers(k, fname);
  check_multipoles(l, fname);
  check_source_sample(fname);

  arma::Cube<double> RF(k.n_elem,
                        l.n_elem,
                        redshift.shear_nbin,
                        arma::fill::none);
  RF_C_ks_cube(lnkmax, l, RF);
  return carma::cube_to_arr(RF);
}

} // namespace cosmolike_interface
