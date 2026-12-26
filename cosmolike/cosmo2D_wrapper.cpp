#include "cosmolike/cosmo2D_wrapper.hpp"
#include "cosmolike/interactive_failure.hpp"
#include "cosmolike/standalone/checks_standalone.hpp"
#include "cosmolike/nonlimber/cosmo2D_nonlimber.h"
#include "cosmolike/generic_interface.hpp"

#include "cosmolike/basics.h"
#include "cosmolike/cosmo2D.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber_fkem.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"

#include <cmath>
#include <climits>
#include <string_view>

namespace py = pybind11;

// ---------------------------------------------------------------------------
// Pybind-facing batch evaluators of the 2D projections: the Python
// side asks for whole data products, not per-point C calls.
//
//   Python -> *_cpp overload (scalar diagnostic or array batch)
//     -> *_nointerp_ells / xi_pm_tomo, w_*_tomo engines (cosmo2D.c)
//     -> numpy arrays (ell-or-theta, bin_i, bin_j), carma-converted
//
// Layout conventions:
//   - rows = angular bin or multipole; the trailing axes are
//     tomographic bins;
//   - only the enumerated pairs are filled (Z1 <= Z2 for C_ss, (ZL, ZS)
//     for gs, the diagonal for gg); all other entries stay zero;
//   - two functions fill both orderings of a pair, because the result is
//     symmetric in ni <-> nj: xi_pm_tomo_cpp (shear pairs) and
//     C_gg_cross_tomo_cpp (lens cross pairs);
//   - the scalar overloads are point diagnostics and pay the full batch
//     cost per call (see each header).
//
// Side effects: the wrappers keep no state. The C engines they call
// build static tables on first use and rebuild them when the cache keys
// they list (cosmology.random, nuisance and redshift tags, Ntable.random)
// change.
//
// Thread safety: call from one thread at a time. The engines share their
// static tables and run their own OpenMP loops.
//
// Invalid input. A wrapper that checks its input passes a bad value to
// fail_interactive (interactive_failure.hpp). "Rejected" below means:
//   - the pip module _cosmolike_core raises a Python ValueError;
//   - a survey project module logs the message and exits with status 1.
// C_ss_tomo_cpp, C_gs_tomo_cpp and C_gg_cross_tomo_cpp instead throw in
// every build (standalone/checks_standalone.hpp): std::invalid_argument
// becomes a Python ValueError, std::runtime_error a RuntimeError. The C
// engines keep their own checks, which can still end the process.
// ---------------------------------------------------------------------------
namespace cosmolike_interface
{

// ---------------------------------------------------------------------------
// Area-weighted bin-center angles (arcmin) of the Ntheta angular bins.
// Bin edges are log-spaced between Ntable.vt[RANGE_MIN] and
// Ntable.vt[RANGE_MAX] (radians); each center is the area-weighted
// mean angle over its annulus (flat-sky area element 2 pi theta
// dtheta),
//
//   theta_i = (2/3) (tmax^3 - tmin^3) / (tmax^2 - tmin^2),
//
// divided by ARCMIN_TO_RAD = pi/10800 (one arcmin in radians)
// to convert radians -> arcmin. Same edges as the bin-averaged
// real-space kernels in cosmo2D.c.
//
// Parameters:
//   none (reads Ntable.Ntheta, Ntable.vt[RANGE_MIN], Ntable.vt[RANGE_MAX])
//
// Returns:
//   arma::Col of length Ntable.Ntheta: the bin-center angles in arcmin
// ---------------------------------------------------------------------------
arma::Col<double> get_binning_real_space()
{
  return compute_binning_real_space() / ARCMIN_TO_RAD;
}

// ---------------------------------------------------------------------------
// The band-center multipoles of the Ncl Fourier-space bins, like.ell: the
// log-space midpoints of init_binning_fourier, or the explicit centers of
// init_binning_fourier_ells - the multipoles the data vectors use.
//
// Parameters:
//   none (reads like.Ncl, like.ell)
//
// Returns:
//   arma::Col of length like.Ncl: the bin-center multipoles
// ---------------------------------------------------------------------------
arma::Col<double> get_binning_fourier_space()
{
  static constexpr std::string_view fname = "get_binning_fourier_space";
  if (NULL == like.ell ||
      0 >= like.Ncl) {
    fail_interactive("{}: no Fourier binning; call "
                     "init_binning_fourier or init_binning_fourier_ells",
                     fname);
  }

  // fill::none skips the zero fill: the loop below writes every entry
  arma::Col<double> result(like.Ncl, arma::fill::none);
  for (int i = 0; i < like.Ncl; i++) {
    result(i) = like.ell[i];
  }
  return result;
}

// ---------------------------------------------------------------------------
// Cosmic shear xi+ and xi- at every angular and tomographic bin, with
// both bin orderings filled (xi is symmetric in ni <-> nj).
//
// Engine: xi_pm_tomo with like.adopt_limber[2] over the enumerated pairs
// (Z1(nz), Z2(nz)). The engine tests pm > 0, so the -1 below selects xi-.
// Serial loop: the first engine call caches the whole (pair, theta) table.
//
// Parameters:
//   none (reads Ntable.Ntheta, redshift.shear_nbin,
//   tomo.shear_Npowerspectra)
//
// Returns:
//   (xi+, xi-) tuple of numpy arrays of shape
//   (Ntheta, shear_nbin, shear_nbin): rows = angular bin, the two
//   trailing axes = source bin pair
// ---------------------------------------------------------------------------
py::tuple xi_pm_tomo_cpp()
{ 
  arma::Cube<double> xp(Ntable.Ntheta,
                        redshift.shear_nbin,
                        redshift.shear_nbin,
                        arma::fill::zeros);
  arma::Cube<double> xm(Ntable.Ntheta,
                        redshift.shear_nbin,
                        redshift.shear_nbin,
                        arma::fill::zeros);

  // xi is symmetric in (ni, nj): the mirror entry (z2, z1) copies the
  // enumerated one (z1, z2), so both orderings are filled
  for (int nz=0; nz<tomo.shear_Npowerspectra; nz++) {    
    for (int i=0; i<Ntable.Ntheta; i++) {
      const int z1 = Z1(nz);
      const int z2 = Z2(nz);
      xp(i,z1,z2) = xi_pm_tomo(1, i, z1, z2, like.adopt_limber[2]);
      xm(i,z1,z2) = xi_pm_tomo(-1, i, z1, z2, like.adopt_limber[2]);
      xp(i,z2,z1) = xp(i,z1,z2);
      xm(i,z2,z1) = xm(i,z1,z2);
    }
  }

  // cube_to_arr on a non-const local cube moves its buffer (cubes of up to
  // 64 entries are copied) into a heap Cube the numpy array owns and frees
  return py::make_tuple(carma::cube_to_arr(xp), carma::cube_to_arr(xm));
}

// ---------------------------------------------------------------------------
// Galaxy-galaxy lensing gamma_t at every angular bin and ggl pair.
//
// Engine: w_gammat_tomo with the limber flag = like.adopt_limber[1]
// (1 = full Limber; 0 = non-Limber FFTLog + Limber hybrid below
// Ntable.LMAX_NOLIMBER), so the wrapper follows the likelihood's gs
// Limber choice. Serial loop: the first engine call computes and caches
// the whole (pair, theta) table.
//
// Parameters:
//   none (reads Ntable.Ntheta, tomo.ggl_Npowerspectra, redshift bin
//   counts, like.adopt_limber[1])
//
// Returns:
//   arma::Cube (Ntheta, clustering_nbin, shear_nbin): rows = angular
//   bin, entry (i, ZL(nz), ZS(nz)) filled for the enumerated ggl pairs
//   only, everything else stays zero
// ---------------------------------------------------------------------------
arma::Cube<double> w_gammat_tomo_cpp()
{  
  arma::Cube<double> result(Ntable.Ntheta,
                            redshift.clustering_nbin, 
                            redshift.shear_nbin,
                            arma::fill::zeros);

  // (lens, source) is an ordered pair: there is no mirror entry to fill
  for (int nz=0; nz<tomo.ggl_Npowerspectra; nz++) {
    for (int i=0; i<Ntable.Ntheta; i++) {
      result(i,ZL(nz),ZS(nz)) = w_gammat_tomo(i, ZL(nz), ZS(nz), 
                                               like.adopt_limber[1]);
    }
  }
  return result;
}

// ---------------------------------------------------------------------------
// Galaxy clustering w(theta) at every angular bin (auto pairs only).
//
// Engine: w_gg_tomo with the limber flag = like.adopt_limber[0]
// (1 = full Limber; 0 = non-Limber FFTLog + Limber hybrid below
// Ntable.LMAX_NOLIMBER), so the wrapper follows the likelihood's gg
// Limber choice. Serial loop over the auto enumeration
// (clustering_Npowerspectra = clustering_nbin).
//
// Parameters:
//   none (reads Ntable.Ntheta, tomo.clustering_Npowerspectra,
//   redshift.clustering_nbin, like.adopt_limber[0])
//
// Returns:
//   arma::Cube (Ntheta, clustering_nbin, clustering_nbin): rows =
//   angular bin, only the diagonal (nz, nz) entries filled, cross
//   entries stay zero
// ---------------------------------------------------------------------------
arma::Cube<double> w_gg_tomo_cpp()
{
  arma::Cube<double> result(Ntable.Ntheta,
                            redshift.clustering_nbin,
                            redshift.clustering_nbin,
                            arma::fill::zeros);

  // auto pairs only: the diagonal; cross entries stay zero
  for (int nz=0; nz<tomo.clustering_Npowerspectra; nz++) {
    for (int i=0; i<Ntable.Ntheta; i++) {
      result(i, nz, nz) = w_gg_tomo(i, nz, nz, like.adopt_limber[0]);
    }
  }
  return result;
}

// ---------------------------------------------------------------------------
// Shared batch engine of the two C_ss_tomo_limber_cpp overloads: a single
// C_ss_tomo_limber_nointerp_ells call fills every enumerated tomographic
// pair at every multipole (row nz of the work arrays is the pair
// (Z1(nz), Z2(nz)) with Z1 <= Z2), and the values are scattered into the
// (ell, ni, nj) cubes; the reversed (nj, ni) entries stay zero.
//
// Parameters:
//   l  - multipole values
//   EE - output EE cube (nell, shear_nbin, shear_nbin)
//   BB - output BB cube (nell, shear_nbin, shear_nbin)
//
// Returns:
//   nothing; the result is written into EE and BB
// ---------------------------------------------------------------------------
static void C_ss_tomo_limber_cubes(
    const arma::Col<double>& l, // multipole values
    arma::Cube<double>& EE,     // output (nell, shear_nbin, shear_nbin)
    arma::Cube<double>& BB      // output (nell, shear_nbin, shear_nbin)
  )
{
  const int nell = (int) l.n_elem;
  const int n_spectra = tomo.shear_Npowerspectra;
  double** tmp_EE = (double**) malloc2d(n_spectra, nell);
  double** tmp_BB = (double**) malloc2d(n_spectra, nell);
  C_ss_tomo_limber_nointerp_ells(l.memptr(), nell, n_spectra, tmp_EE, tmp_BB);

  // scatter row nz to (Z1(nz), Z2(nz)); the mirror entry of the symmetric
  // C_ss stays zero, since the data vector holds only this ordering
  for (int nz=0; nz<n_spectra; nz++) {
    for (int i=0; i<nell; i++) {
      EE(i, Z1(nz), Z2(nz)) = tmp_EE[nz][i];
      BB(i, Z1(nz), Z2(nz)) = tmp_BB[nz][i];
    }
  }

  free(tmp_EE);
  free(tmp_BB);
}

// ---------------------------------------------------------------------------
// Shear-shear Limber C_l at many multipoles, filled by
// C_ss_tomo_limber_cubes (one batched C_ss_tomo_limber_nointerp_ells
// call); only the enumerated Z1 <= Z2 ordering is filled, the reversed
// entries stay zero.
//
// Parameters:
//   l - multipole values (need not be integers); an empty array, or an
//       l(i) that is NaN, infinite or <= 0, is rejected
//
// Returns:
//   (EE, BB) tuple of numpy arrays of shape
//   (nell, shear_nbin, shear_nbin): rows = multipole, the two trailing
//   axes = source bin pair
// ---------------------------------------------------------------------------
py::tuple C_ss_tomo_limber_cpp(
    const arma::Col<double> l    // multipoles
  )
{
  static constexpr std::string_view fname = "C_ss_tomo_limber_cpp";
  for (arma::uword i = 0; i < l.n_elem; i++) {
    if (!std::isfinite(l(i)) || 0.0 >= l(i)) {
      fail_interactive(
          "{}: l[{}] = {} (must be finite and > 0)", fname,
          i, l(i));
    }
  }

  if (!(0 < l.n_elem)) {
    fail_interactive("{}: l array size = {}", fname, l.n_elem);
  }

  // zero fill: entries outside the enumerated pairs stay zero
  arma::Cube<double> EE(l.n_elem,
                        redshift.shear_nbin,
                        redshift.shear_nbin,
                        arma::fill::zeros);
  arma::Cube<double> BB(l.n_elem,
                        redshift.shear_nbin,
                        redshift.shear_nbin,
                        arma::fill::zeros);

  C_ss_tomo_limber_cubes(l, EE, BB);
  return py::make_tuple(carma::cube_to_arr(EE), carma::cube_to_arr(BB));
}

// ---------------------------------------------------------------------------
// Shear-shear Limber C_l at one multipole for the (ni, nj) source pair
// in either ordering.
//
// Point diagnostic: runs the full batch of C_ss_tomo_limber_cubes at a
// single multipole and reads one entry, so it pays the whole-tomography
// batch cost per call. Loops over (l, ni, nj) should call the array
// overload once and index the returned cubes instead.
//
// Parameters:
//   l  - multipole; an l that is NaN, infinite or <= 0 is rejected
//   ni - first source redshift bin; outside [0, shear_nbin) is rejected
//   nj - second source redshift bin; same validation as ni
//
// Returns:
//   (EE, BB) tuple of doubles
// ---------------------------------------------------------------------------
py::tuple C_ss_tomo_limber_cpp(
    const double l,   // multipole
    const int ni,     // first source redshift bin
    const int nj      // second source redshift bin
  )
{
  static constexpr std::string_view fname = "C_ss_tomo_limber_cpp";
  if (!std::isfinite(l) || 0.0 >= l) {
    fail_interactive(
        "{}: l = {} must be finite and > 0", fname,
                     l);
  }
  if (0 > ni || ni > redshift.shear_nbin - 1 ||
      0 > nj || nj > redshift.shear_nbin - 1) {
    fail_interactive("{}: invalid bin input (ni, nj) = ({}, {})",
                     fname, ni, nj);
  }

  // a one-multipole batch: every enumerated pair at l
  arma::Col<double> ell(1);
  ell(0) = l;
  arma::Cube<double> EE(1,
                        redshift.shear_nbin,
                        redshift.shear_nbin,
                        arma::fill::zeros);
  arma::Cube<double> BB(1,
                        redshift.shear_nbin,
                        redshift.shear_nbin,
                        arma::fill::zeros);
  C_ss_tomo_limber_cubes(ell, EE, BB);

  // C_ss is symmetric in (ni, nj) and the cubes fill only the
  // enumerated Z1 <= Z2 ordering, so read the ordered entry
  const int zmin = (ni < nj) ? ni : nj;
  const int zmax = (ni < nj) ? nj : ni;
  return py::make_tuple(EE(0, zmin, zmax), BB(0, zmin, zmax));
}

// ---------------------------------------------------------------------------
// Cosmic shear C_l with the FKEM non-Limber correction, at any multipoles:
// one C_ss_tomo_ells call (nonlimber/cosmo2D_nonlimber_fkem.c).
//
// For 2 <= l < Ntable.LMAX_NOLIMBER - 1, EE is the Limber value at l plus
// the non-Limber correction interpolated linearly between the integers
// around l. Elsewhere EE is Limber. BB is always Limber. There is no
// early exit, so every pair gets its correction.
//
// Checks, each a throw in every build:
//   - l nonempty, finite and > 0 (ValueError);
//   - initialize(), the cosmology, distance, growth and power tables, a
//     source sample, and for TATT with IA_code = 1 the Python IA table
//     (RuntimeError);
//   - nbin (nbin + 1)/2 shear spectra and at least two source n(z)
//     samples (RuntimeError);
//   - no halo-model IA, no active k window, and
//     2 <= LMAX_NOLIMBER <= INT_MAX/2 (ValueError);
//   - a finite source support zmax_ss_limber that reaches the FKEM grid
//     (1/(1 + zmax) < ss_fkem_amax) and stays at or below
//     Ntable.NL_zmax (ValueError).
// The pip build also needs tables that reach zmax_ss_limber and NL_zmax,
// and a finite mean redshift >= 0 in every source bin. These checks
// mirror require_ss_fkem, which would end the process instead.
//
// Side effect: nz_source_photoz(0, 0) builds or reuses the source n(z)
// splines on this thread before the support is read.
//
// Parameters:
//   l - multipoles (need not be integers or sorted)
//
// Returns:
//   (EE, BB) tuple of numpy arrays of shape (nell, shear_nbin,
//   shear_nbin), dimensionless: rows = multipole, entry (i, Z1, Z2)
//   filled for the enumerated pairs Z1 <= Z2 only, the rest zero
// ---------------------------------------------------------------------------
py::tuple C_ss_tomo_cpp(const arma::Col<double>& l)
{
  standalone::multipoles(l);
  standalone::projection();
  standalone::source();
  standalone::ia_tables();

  const int nbin = redshift.shear_nbin;
  const long long expected_spectra =
      static_cast<long long>(nbin) * (static_cast<long long>(nbin) + 1) / 2;
  if (2 > Ntable.shear_nzbins || INT_MAX < expected_spectra ||
      tomo.shear_Npowerspectra != expected_spectra) {
    throw std::runtime_error(
        "Initialize tomographic shear power spectra first");
  }
  if (include_halo_IA) {
    throw std::invalid_argument("Halo IA requires C_ss_tomo_limber_cpp");
  }
  if (0 != gg_kwin.active) {
    throw std::invalid_argument(
        "Non-Limber cosmic shear requires the k window to be off");
  }
  if (2 > Ntable.LMAX_NOLIMBER || INT_MAX / 2 < Ntable.LMAX_NOLIMBER) {
    throw std::invalid_argument("Invalid non-Limber multipole cap");
  }

  (void) nz_source_photoz(0., 0);
  const double zmax = zmax_ss_limber();
  if (!std::isfinite(zmax) || 1./(1. + zmax) >= ss_fkem_amax() ||
      !std::isfinite(Ntable.NL_zmax) || zmax > Ntable.NL_zmax) {
    throw std::invalid_argument(
        "Shear support exceeds nonlimber_zmax; raise it with "
        "init_nonlimber_zmax");
  }
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  standalone::projection_redshift(zmax);
  standalone::projection_redshift(Ntable.NL_zmax);
  for (int b = 0; b < nbin; ++b) {
    const double mean = zmean_source(b);
    if (!std::isfinite(mean) || mean < 0.) {
      throw std::invalid_argument("Invalid mean source redshift");
    }
  }
#endif

  const int n_spectra = tomo.shear_Npowerspectra;
  arma::Cube<double> EE(l.n_elem, nbin, nbin, arma::fill::zeros);
  arma::Cube<double> BB(l.n_elem, nbin, nbin, arma::fill::zeros);
  arma::Mat<double> spectra_EE(l.n_elem, n_spectra, arma::fill::none);
  arma::Mat<double> spectra_BB(l.n_elem, n_spectra, arma::fill::none);
  // C_ss_tomo_ells writes pair nz through rows_EE[nz] and rows_BB[nz]:
  // column nz of spectra_EE and spectra_BB, which own the memory.
  std::vector<double*> rows_EE(n_spectra);
  std::vector<double*> rows_BB(n_spectra);
  for (int nz = 0; nz < n_spectra; ++nz) {
    rows_EE[nz] = spectra_EE.colptr(nz);
    rows_BB[nz] = spectra_BB.colptr(nz);
  }
  C_ss_tomo_ells(l.memptr(), static_cast<int>(l.n_elem), n_spectra,
                 rows_EE.data(), rows_BB.data());
  for (int nz = 0; nz < n_spectra; ++nz) {
    EE.slice(Z2(nz)).col(Z1(nz)) = spectra_EE.col(nz);
    BB.slice(Z2(nz)).col(Z1(nz)) = spectra_BB.col(nz);
  }
  return py::make_tuple(carma::cube_to_arr(EE), carma::cube_to_arr(BB));
}

// ---------------------------------------------------------------------------
// The (lens, source) bin indices of every enumerated ggl pair, stored
// as doubles.
//
// Parameters:
//   none (reads tomo.ggl_Npowerspectra and the ZL/ZS enumeration)
//
// Returns:
//   arma::Mat (ggl_Npowerspectra, 2) with row nz = (ZL(nz), ZS(nz))
// ---------------------------------------------------------------------------
arma::Mat<double> gs_bins()
{
  arma::Mat<double> result(tomo.ggl_Npowerspectra, 2);
  for (int nz=0; nz<tomo.ggl_Npowerspectra; nz++) {
    result(nz,0) = ZL(nz);
    result(nz,1) = ZS(nz);
  }
  return result;
}

// ---------------------------------------------------------------------------
// Galaxy-galaxy lensing Limber C_l at many multipoles: a single batched
// C_gs_tomo_limber_nointerp_ells call fills every enumerated ggl pair
// at every multipole (row nz of the work array is the pair
// (ZL(nz), ZS(nz))); pairs outside the enumeration stay zero, matching
// the data-vector convention.
//
// Parameters:
//   l - multipole values (need not be integers); an empty array, or an
//       l(i) that is NaN, infinite or <= 0, is rejected
//
// Returns:
//   arma::Cube (nell, clustering_nbin, shear_nbin): rows = multipole,
//   entry (i, ZL(nz), ZS(nz)) filled for the enumerated ggl pairs only
// ---------------------------------------------------------------------------
arma::Cube<double> C_gs_tomo_limber_cpp(
    const arma::Col<double> l    // multipoles
  )
{
  static constexpr std::string_view fname = "C_gs_tomo_limber_cpp";
  for (arma::uword i = 0; i < l.n_elem; i++) {
    if (!std::isfinite(l(i)) || 0.0 >= l(i)) {
      fail_interactive(
          "{}: l[{}] = {} (must be finite and > 0)", fname,
          i, l(i));
    }
  }

  if (!(0 < l.n_elem)) {
    fail_interactive("{}: l array size = {}",
                     fname,
                     l.n_elem);
  }

  // zero fill: pairs outside the ggl list stay zero
  arma::Cube<double> result(l.n_elem,
                            redshift.clustering_nbin,
                            redshift.shear_nbin,
                            arma::fill::zeros);

  // one batch call: row nz of tmp is the pair (ZL(nz), ZS(nz))
  const int nell = (int) l.n_elem;
  const int n_spectra = tomo.ggl_Npowerspectra;
  double** tmp = (double**) malloc2d(n_spectra, nell);
  C_gs_tomo_limber_nointerp_ells(l.memptr(), nell, n_spectra, tmp);

  // (lens, source) is an ordered pair: there is no mirror entry to fill
  for (int nz=0; nz<n_spectra; nz++) {
    for (int i=0; i<nell; i++) {
      result(i, ZL(nz), ZS(nz)) = tmp[nz][i];
    }
  }

  free(tmp);
  return result;
}

// ---------------------------------------------------------------------------
// Galaxy-galaxy lensing Limber C_l at one multipole for the (lens ni,
// source nj) pair.
//
// Point diagnostic: runs the full batch of the array overload above at
// a single multipole and reads one entry, so it pays the
// whole-tomography batch cost per call. Loops over (l, ni, nj) should
// call the array overload once and index the returned cube instead.
//
// Parameters:
//   l  - multipole; checked by the array overload
//   ni - lens redshift bin; outside [0, clustering_nbin) is rejected
//   nj - source redshift bin; outside [0, shear_nbin) is rejected
//
// Returns:
//   C_l^gs of the (ni, nj) pair; 0 for a pair outside the enumerated
//   ggl list
// ---------------------------------------------------------------------------
double C_gs_tomo_limber_cpp(
    const double l,   // multipole
    const int ni,     // lens redshift bin
    const int nj      // source redshift bin
  )
{
  static constexpr std::string_view fname = "C_gs_tomo_limber_cpp";
  if (0 > ni || ni > redshift.clustering_nbin - 1 ||
      0 > nj || nj > redshift.shear_nbin - 1) {
    fail_interactive("{}: invalid bin input (ni, nj) = ({}, {})",
                     fname, ni, nj);
  }

  arma::Col<double> ell(1);
  ell(0) = l;
  const arma::Cube<double> res = C_gs_tomo_limber_cpp(ell);
  return res(0, ni, nj);
}

// ---------------------------------------------------------------------------
// Galaxy-clustering Limber C_l at every auto pair and many multipoles:
// a single batched C_gg_tomo_limber_nointerp_ells call fills every lens
// bin at every multipole (the likelihood's auto-only gg enumeration).
//
// Parameters:
//   l - multipole values (need not be integers); an empty array, or an
//       l(i) that is NaN, infinite or <= 0, is rejected
//
// Returns:
//   arma::Cube (nell, clustering_nbin, clustering_nbin): rows =
//   multipole, only the diagonal (nz, nz) entries filled, cross entries
//   stay zero
// ---------------------------------------------------------------------------
arma::Cube<double> C_gg_tomo_limber_cpp(
    const arma::Col<double> l    // multipoles
  )
{
  static constexpr std::string_view fname = "C_gg_tomo_limber_cpp";
  for (arma::uword i = 0; i < l.n_elem; i++) {
    if (!std::isfinite(l(i)) || 0.0 >= l(i)) {
      fail_interactive(
          "{}: l[{}] = {} (must be finite and > 0)", fname,
          i, l(i));
    }
  }

  if (0 == l.n_elem) {
    fail_interactive("{}: l array size = {}",
                     fname,
                     l.n_elem);
  }

  // zero fill: the cross entries stay zero
  arma::Cube<double> result(l.n_elem, 
                            redshift.clustering_nbin,
                            redshift.clustering_nbin,
                            arma::fill::zeros);

  // one batch call: row nz of tmp is the auto pair (nz, nz)
  const int nell = static_cast<int>(l.n_elem);
  const int n_spectra = redshift.clustering_nbin;
  double** tmp = (double**) malloc2d(n_spectra, nell);
  C_gg_tomo_limber_nointerp_ells(l.memptr(), nell, n_spectra, tmp);

  // auto pairs only: the diagonal
  for (int nz=0; nz<n_spectra; nz++) {
    for (int i=0; i<nell; i++) {
      result(i, nz, nz) = tmp[nz][i];
    }
  }

  free(tmp);
  return result;
}

// ---------------------------------------------------------------------------
// Galaxy-clustering Limber C_l at one multipole and one auto pair (nz, nz).
//
// Point diagnostic: runs the batch of the array overload above at a
// single multipole (every lens bin) and reads one entry, so it pays
// the whole-tomography batch cost per call. Loops over (l, nz) should
// call the array overload once and index the returned cube instead.
//
// Parameters:
//   l  - multipole; checked by the array overload
//   nz - lens redshift bin (auto pair nz-nz); outside
//        [0, clustering_nbin) is rejected
//
// Returns:
//   C_l^gg of the (nz, nz) auto pair
// ---------------------------------------------------------------------------
double C_gg_tomo_limber_cpp(
    const double l,   // multipole
    const int nz      // lens redshift bin (auto pair nz-nz)
  )
{
  static constexpr std::string_view fname = "C_gg_tomo_limber_cpp";
  if (0 > nz || nz > redshift.clustering_nbin - 1) {
    fail_interactive("{}: invalid bin input nz = {}",
                     fname, nz);
  }

  arma::Col<double> ell(1);
  ell(0) = l;
  const arma::Cube<double> res = C_gg_tomo_limber_cpp(ell);
  return res(0, nz, nz);
}

// ---------------------------------------------------------------------------
// Galaxy-clustering C_l with the non-Limber correction, at any
// multipoles: one C_gg_tomo_ells call. fill_3x2pt_blocks
// (generic_interface.cpp) makes the same call for the Fourier gg block
// when like.adopt_limber[0] = 0, so at the band centers the
// values then equal that block (before the mask) bit for bit.
//
// At a multipole l, integer or not, the result is the exact Limber value
// at l plus the non-Limber correction interpolated linearly between the
// two integers around l.
//
// Below the active engine's cap every requested multipole gets its
// correction, with no early exit (tolerance 0); from cap - 1 on, and
// below l = 1, the value is Limber. C_gg_tomo_ells picks the engine:
//   - FKEM, with the cap Ntable.LMAX_NOLIMBER;
//   - the low-rank engine (use_lowrank_DD_GG), with its own cap
//     lowrank_DD_GG_lmax;
//   - the FKEM twin that also computes the cross pairs, when those are
//     installed.
//
// The multipoles need not be sorted. The values are C_l point values:
// the wrapper does not average over a band.
//
// Parameters:
//   l - multipole values (need not be integers); an empty array, or an
//       l(i) that is NaN, infinite or <= 0, is rejected
//
// Also rejected: no lens bins, or a gg list other than one auto spectrum
// per lens bin (tomo.clustering_Npowerspectra = clustering_nbin).
//
// Returns:
//   arma::Cube (nell, clustering_nbin, clustering_nbin): rows =
//   multipole, only the diagonal (nz, nz) entries filled
// ---------------------------------------------------------------------------
arma::Cube<double> C_gg_tomo_cpp(
    const arma::Col<double> l    // multipoles
  )
{
  static constexpr std::string_view fname = "C_gg_tomo_cpp";
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  standalone::lens();
  standalone::nonlimber_support(zmax_lens_photoz(), "Lens");
#endif
  for (arma::uword i = 0; i < l.n_elem; i++) {
    if (!std::isfinite(l(i)) || 0.0 >= l(i)) {
      fail_interactive(
          "{}: l[{}] = {} (must be finite and > 0)", fname,
                     i, l(i));
    }
  }

  if (0 >= redshift.clustering_nbin ||
      tomo.clustering_Npowerspectra != redshift.clustering_nbin) {
    fail_interactive("{} needs one auto spectrum per lens bin", fname);
  }
  if (0 == l.n_elem || INT_MAX < l.n_elem) {
    fail_interactive("{}: l array size = {}",
                     fname,
                     l.n_elem);
  }

  // zero fill: the cross entries stay zero
  arma::Cube<double> result(l.n_elem,
                            redshift.clustering_nbin,
                            redshift.clustering_nbin,
                            arma::fill::zeros);

  const int nell = static_cast<int>(l.n_elem);
  // one spectrum per lens bin (the gg autos): clustering_Npowerspectra
  // = clustering_nbin, so row nz of tmp is the auto pair (nz, nz)
  const int n_spectra = tomo.clustering_Npowerspectra;
  double** tmp = (double**) malloc2d(n_spectra, nell);
  C_gg_tomo_ells(l.memptr(), nell, n_spectra, tmp);

  // auto pairs only: the diagonal
  for (int nz=0; nz<n_spectra; nz++) {
    for (int i=0; i<nell; i++) {
      result(i, nz, nz) = tmp[nz][i];
    }
  }

  free(tmp);
  return result;
}


// ---------------------------------------------------------------------------
// Galaxy-galaxy lensing C_l with the non-Limber correction, at any
// multipoles: one C_gs_tomo_ells call. For 2 <= l < LMAX_NOLIMBER - 1
// the result is the Limber value at l plus the non-Limber correction
// interpolated linearly between the integers around l; elsewhere it is
// Limber (C_gs_tomo_ells header). There is no early exit.
//
// Checks, each a throw in every build:
//   - l nonempty, finite and > 0 (ValueError);
//   - initialize(), the cosmology, distance, growth and power tables,
//     source and lens samples, and for TATT with IA_code = 1 the Python
//     IA table (RuntimeError);
//   - the one-loop bias terms (standalone::bias_terms): bK, b3 or a free
//     bs2 needs a nonzero b2, and a nonzero b2 needs a bs2 model that
//     fits the b1 model and, with IA_code = 1, the Python bias table;
//   - one gg spectrum per lens bin, nbin (nbin + 1)/2 shear spectra, and
//     0 <= ggl_Npowerspectra <= lens bins x source bins (RuntimeError);
//   - no HOD galaxies and no halo-model IA (ValueError);
//   - when a ggl pair exists, 2 <= LMAX_NOLIMBER <= INT_MAX/2
//     (ValueError).
// The pip build also needs tables that reach the source and lens
// photo-z support and Ntable.NL_zmax.
//
// Parameters:
//   l - multipoles (need not be integers or sorted)
//
// Returns:
//   arma::Cube (nell, clustering_nbin, shear_nbin), dimensionless:
//   rows = multipole, entry (i, ZL(nz), ZS(nz)) filled for the
//   enumerated ggl pairs only, the rest zero; all zero without pairs
// ---------------------------------------------------------------------------
arma::Cube<double> C_gs_tomo_cpp(const arma::Col<double>& l)
{
  standalone::multipoles(l);
  standalone::projection();
  standalone::source();
  standalone::lens();
  standalone::ia_tables();
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  standalone::nonlimber_support(zmax_source_photoz(), "Source");
  standalone::nonlimber_support(zmax_lens_photoz(), "Lens");
  standalone::projection_redshift(zmax_source_photoz());
  standalone::projection_redshift(zmax_lens_photoz());
  standalone::projection_redshift(Ntable.NL_zmax);
#endif
  standalone::bias_terms();
  if (tomo.clustering_Npowerspectra != redshift.clustering_nbin ||
      tomo.shear_Npowerspectra !=
          redshift.shear_nbin*(redshift.shear_nbin+1)/2 ||
      0 > tomo.ggl_Npowerspectra ||
      tomo.ggl_Npowerspectra > redshift.clustering_nbin*redshift.shear_nbin) {
    throw std::runtime_error("Initialize tomographic power spectra first");
  }
  if (include_HOD_GX || include_halo_IA) {
    throw std::invalid_argument(
        "HOD and halo IA galaxy-shear require C_gs_tomo_limber");
  }

  const int n_spectra = tomo.ggl_Npowerspectra;
  arma::Cube<double> result(l.n_elem, redshift.clustering_nbin,
                            redshift.shear_nbin, arma::fill::zeros);
  if (0 == n_spectra) {
    return result;
  }
  if (2 > Ntable.LMAX_NOLIMBER || INT_MAX/2 < Ntable.LMAX_NOLIMBER) {
    throw std::invalid_argument("Invalid non-Limber multipole cap");
  }

  // C_gs_tomo_ells writes pair nz through rows[nz], column nz of spectra.
  arma::Mat<double> spectra(l.n_elem, n_spectra, arma::fill::none);
  std::vector<double*> rows(n_spectra);
  for (int nz = 0; nz < n_spectra; ++nz) {
    rows[nz] = spectra.colptr(nz);
  }
  C_gs_tomo_ells(l.memptr(), static_cast<int>(l.n_elem), n_spectra,
                 rows.data());
  for (int nz = 0; nz < n_spectra; ++nz) {
    result.slice(ZS(nz)).col(ZL(nz)) = spectra.col(nz);
  }
  return result;
}

// ---------------------------------------------------------------------------
// Galaxy clustering C_l of every lens auto pair and of the installed
// cross pairs, at any multipoles. Pair p joins the lens bins
// i = gg_cross_i[p] and j = gg_cross_j[p].
//
// like.adopt_limber[0] selects the autos: C_gg_tomo_limber_cpp when 1,
// C_gg_tomo_cpp (with the non-Limber correction) when 0. Then
// C_gg_cross_tomo_ells computes the pairs: Limber plus the correction
// that the auto call stashed when non-Limber, Limber alone otherwise.
//
// Checks, each a throw in every build:
//   - l nonempty, finite and > 0 (ValueError);
//   - initialize(), the cosmology, distance, growth and power tables and
//     a lens sample (RuntimeError);
//   - the one-loop bias terms, as in C_gs_tomo_cpp;
//   - one gg spectrum per lens bin (RuntimeError);
//   - with HOD galaxies: Limber autos and no cross pairs (ValueError),
//     and the HOD of every lens bin (standalone::hod);
//   - non-Limber: 2 <= LMAX_NOLIMBER <= INT_MAX/2 (ValueError).
// The pip build also needs tables that reach the lens photo-z support
// and, for non-Limber, Ntable.NL_zmax. The auto wrappers keep their own
// checks, rejected through fail_interactive.
//
// Parameters:
//   l - multipoles (need not be integers or sorted)
//
// Returns:
//   arma::Cube (nell, clustering_nbin, clustering_nbin), dimensionless:
//   rows = multipole, the diagonal holds the autos, and pair p fills
//   both (i, j) and (j, i); other entries stay zero
// ---------------------------------------------------------------------------
arma::Cube<double> C_gg_cross_tomo_cpp(const arma::Col<double>& l)
{
  standalone::multipoles(l);
  standalone::projection();
  standalone::lens();
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  standalone::projection_redshift(zmax_lens_photoz());
  if (!like.adopt_limber[0]) {
    standalone::nonlimber_support(zmax_lens_photoz(), "Lens");
    standalone::projection_redshift(Ntable.NL_zmax);
  }
#endif
  standalone::bias_terms();
  if (tomo.clustering_Npowerspectra != redshift.clustering_nbin) {
    throw std::runtime_error("Initialize tomographic power spectra first");
  }
  if (include_HOD_GX && (!like.adopt_limber[0] || 0 < gg_cross_npairs)) {
    throw std::invalid_argument(
        "HOD clustering supports Limber auto pairs only");
  }
  if (include_HOD_GX) {
    standalone::hod();
  }
  if (!like.adopt_limber[0] &&
      (2 > Ntable.LMAX_NOLIMBER || INT_MAX/2 < Ntable.LMAX_NOLIMBER)) {
    throw std::invalid_argument("Invalid non-Limber multipole cap");
  }

  // The non-Limber core stashes the cross corrections during the auto
  // calculation. Recompute autos for this exact ell grid before consuming
  // the stash, even if the caller already evaluated autos independently.
  arma::Cube<double> result = like.adopt_limber[0]
      ? C_gg_tomo_limber_cpp(l) : C_gg_tomo_cpp(l);
  if (0 == gg_cross_npairs) {
    return result;
  }

  // C_gg_cross_tomo_ells writes pair p through rows[p], column p of
  // spectra; C_l^gg is symmetric, so both orderings receive it.
  arma::Mat<double> spectra(l.n_elem, gg_cross_npairs, arma::fill::none);
  std::vector<double*> rows(gg_cross_npairs);
  for (int pair = 0; pair < gg_cross_npairs; ++pair) {
    rows[pair] = spectra.colptr(pair);
  }
  C_gg_cross_tomo_ells(l.memptr(), static_cast<int>(l.n_elem), rows.data());
  for (int pair = 0; pair < gg_cross_npairs; ++pair) {
    const int i = gg_cross_i[pair];
    const int j = gg_cross_j[pair];
    result.slice(j).col(i) = spectra.col(pair);
    result.slice(i).col(j) = spectra.col(pair);
  }
  return result;
}

} // end namespace cosmolike_interface
