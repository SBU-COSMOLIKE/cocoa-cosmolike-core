#include <string>
#include <string_view>
#include <vector>
#include <algorithm>
#include <stdio.h>
#include <cmath>
#include <stdexcept>
#include <cstdlib>
#include <climits>

// SPDLOG
#define SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_DEBUG
#include <spdlog/spdlog.h>

// ARMADILLO LIB AND PYBIND WRAPPER (CARMA)
#include <carma.h>
#include <armadillo>

// Python Binding
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <pybind11/pytypes.h>
namespace py = pybind11;

// cosmolike
#include "cosmolike/basics.h"
#include "cosmolike/bias.h"
#include "cosmolike/IA.h"
#include "cosmolike/cosmo2D_wrapper.hpp"
#include "cosmolike/cosmo2D_scuts_wrapper.hpp"
#include "cosmolike/cosmo2D_scuts.h"
#include "cosmolike/cosmo2D.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber_svd.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"
#include "cosmolike/interactive_failure.hpp"

using vector = arma::Col<double>;
using matrix = arma::Mat<double>;
using cube = arma::Cube<double>;

namespace cosmolike_interface
{
using namespace std::literals;

// ---------------------------------------------------------------------------
// Input checks shared by the wrappers of this file. Each one passes an
// invalid value to fail_interactive ("Invalid inputs" in the preamble
// below). fname is the calling wrapper; every message starts with it.
// ---------------------------------------------------------------------------
//
// Return the length count of an input array as the int that the C
// routines take. A length of 0 or above INT_MAX is rejected; name labels
// the array in the message.
static int checked_count(const arma::uword count, const std::string_view name,
                         const std::string_view fname)
{
  if (0 == count || static_cast<arma::uword>(INT_MAX) < count) {
    fail_interactive("{}: {} size = {} (must be in 1..INT_MAX)",
                     fname, name, count);
  }
  return static_cast<int>(count);
}

// Reject any entry of values that is NaN, infinite or <= 0; the message
// gives name, the index and the value. Every caller checks the length
// with checked_count first.
static void check_positive(const vector& values, const std::string_view name,
                           const std::string_view fname)
{
  for (arma::uword i = 0; i < values.n_elem; ++i) {
    if (!std::isfinite(values(i)) || 0.0 >= values(i)) {
      fail_interactive("{}: {}[{}] = {} (must be finite and > 0)",
                       fname, name, i, values(i));
    }
  }
}

// Return ln k(m) for each wavenumber k(m) in (Mpc/h)^-1; the array
// overloads pass ln k to the C routines. An empty k, one longer than
// INT_MAX, or any k(m) that is NaN, infinite or <= 0 is rejected.
static vector log_wavenumbers(const vector& k, const std::string_view fname)
{
  const int nk = checked_count(k.n_elem, "k", fname);
  vector lnk(nk);
  for (int m = 0; m < nk; ++m) {
    if (!std::isfinite(k(m)) || 0.0 >= k(m)) {
      fail_interactive("{}: k({}) = {} not positive", fname, m, k(m));
    }
    lnk(m) = std::log(k(m));
  }
  return lnk;
}

// Reject a call when no shear spectra are installed:
// tomo.shear_Npowerspectra <= 0 or redshift.shear_nbin <= 0.
static void check_shear_sample(const std::string_view fname)
{
  if (0 >= tomo.shear_Npowerspectra || 0 >= redshift.shear_nbin) {
    fail_interactive("{}: no shear spectra", fname);
  }
}

// check_shear_sample, plus the angular binning of the real-space
// wrappers (dlnxi_pm and RF_xi): Ntable.Ntheta > 0, and
// shear_Npowerspectra * Ntheta at most INT_MAX, because the C routines
// index (pair, angular bin) with one int.
static void check_real_space_shape(const std::string_view fname)
{
  check_shear_sample(fname);
  if (0 >= Ntable.Ntheta ||
      INT_MAX / Ntable.Ntheta < tomo.shear_Npowerspectra) {
    fail_interactive("{}: invalid shear tomography or angular binning",
                     fname);
  }
}

// The arguments of the four scale-cut dictionaries (gg, ss, gs, w_gg):
//   - kmax: length in 1..INT_MAX, every entry finite and > 0, strictly
//     ascending;
//   - alpha: inside (0, 1); a NaN alpha is rejected too.
static void check_scale_grid(const vector& kmax, const double alpha,
                             const std::string_view fname)
{
  checked_count(kmax.n_elem, "kmax", fname);
  check_positive(kmax, "kmax", fname);
  for (arma::uword i = 1; i < kmax.n_elem; ++i) {
    if (!(kmax(i) > kmax(i - 1))) {
      fail_interactive("{}: kmax must increase strictly", fname);
    }
  }
  if (!(0.0 < alpha && 1.0 > alpha)) {
    fail_interactive("{}: alpha = {} not in (0, 1)", fname, alpha);
  }
}

// The data-vector band centers like.ell, which the Fourier wrappers pass
// to the C engines: like.Ncl > 0, like.ell set, and every center finite,
// > 0 and strictly ascending.
static void check_fourier_bands(const std::string_view fname)
{
  if (0 >= like.Ncl || nullptr == like.ell) {
    fail_interactive("{}: no Fourier band centers", fname);
  }
  for (int i = 0; i < like.Ncl; ++i) {
    if (!std::isfinite(like.ell[i]) || 0.0 >= like.ell[i] ||
        (0 < i && !(like.ell[i] > like.ell[i - 1]))) {
      fail_interactive("{}: band centers must be positive and strictly "
                       "ascending", fname);
    }
  }
}

// The arguments shared by the k-window spectra wrappers:
//   - kmax: the cut at z = 0 in h/Mpc; it must be finite, and kmax <= 0
//     means no window;
//   - keep_ir: 1 = IR part, 0 = UV part; other values are rejected.
static void check_kwindow_args(
    const double kmax,
    const int keep_ir,
    const std::string_view fname
  )
{
  if (!std::isfinite(kmax)) {
    fail_interactive("{}: kmax must be finite", fname);
  }
  if (0 != keep_ir && 1 != keep_ir) {
    fail_interactive("{}: keep_ir must be 0 or 1", fname);
  }
}


// The probe of pack_fourier_cuts: galaxy clustering (gg), cosmic shear
// (ss) or galaxy-galaxy lensing (gs).
enum class CutSpectrum { gg, ss, gs };

// ---------------------------------------------------------------------------
// The shared body of gg_scale_cuts_tomo_cpp, ss_scale_cuts_tomo_cpp and
// gs_scale_cuts_tomo_cpp, after they validate kmax, alpha, the band
// centers like.ell and nspec. The three probes use the same (spectrum,
// ell, kmax) output order. Only the C engine and the meaning of the
// spectrum row vary.
//
// Steps:
//   - allocate the Armadillo outputs;
//   - allocate the four C arrays (full, ir, uvfrac, nkeep) and run the
//     engine of the probe (*_scale_cuts_tomo_ells_work, cosmo2D_scuts.c);
//   - copy the results and free the C arrays;
//   - convert the outputs to the Python dict.
// The C arrays are local to this function and freed before the Python
// conversion, so a failure while allocating the outputs or converting
// them leaves no C array behind.
//
// Returns:
//   the dict of the scale-cut headers below. For gg it holds nautos (the
//   autos are rows 0 .. nautos - 1, the cross pairs follow); for ss and
//   gs it holds pairs, the two redshift bins of each row.
// ---------------------------------------------------------------------------
static py::dict pack_fourier_cuts(
    const vector& kmax,      // upper wavenumbers at z = 0 in h/Mpc
    const double alpha,      // allowed UV fraction
    const int nspec,         // number of spectra in this probe
    const CutSpectrum probe  // galaxy, shear or galaxy-shear spectra
  )
{
  const int nk = static_cast<int>(kmax.n_elem);
  const int nell = like.Ncl;
  vector ell(nell);
  for (int i = 0; i < nell; ++i) {
    ell(i) = like.ell[i];
  }
  arma::Mat<int> pairs;
  if (CutSpectrum::gg != probe) {
    pairs.set_size(nspec, 2);
  }
  matrix full_spectra(nspec, nell);
  matrix last_kept_ell(nspec, nk);
  cube ir_spectra(nspec, nell, nk);
  cube uv_fraction(nspec, nell, nk);
  cube keep_mask(nspec, nell, nk);
  vector cut_wavenumbers = kmax;

  double** full = (double**) malloc2d(nspec, nell);
  double*** ir = (double***) malloc3d(nk, nspec, nell);
  double*** uvfrac = (double***) malloc3d(nk, nspec, nell);
  int** nkeep = (int**) malloc2d_int(nk, nspec);

  if (CutSpectrum::gg == probe) {
    gg_scale_cuts_tomo_ells_work(kmax.memptr(), nk, alpha, like.ell, nell,
                                 full, ir, uvfrac, nkeep);
  }
  else if (CutSpectrum::ss == probe) {
    ss_scale_cuts_tomo_ells_work(kmax.memptr(), nk, alpha, like.ell, nell,
                                 full, ir, uvfrac, nkeep);
    for (int s = 0; s < nspec; ++s) {
      pairs(s, 0) = Z1(s);
      pairs(s, 1) = Z2(s);
    }
  }
  else {
    gs_scale_cuts_tomo_ells_work(kmax.memptr(), nk, alpha, like.ell, nell,
                                 full, ir, uvfrac, nkeep);
    for (int s = 0; s < nspec; ++s) {
      pairs(s, 0) = ZL(s);
      pairs(s, 1) = ZS(s);
    }
  }

  for (int s = 0; s < nspec; ++s) {
    for (int i = 0; i < nell; ++i) {
      full_spectra(s, i) = full[s][i];
    }
  }
  for (int m = 0; m < nk; ++m) {
    for (int s = 0; s < nspec; ++s) {
      last_kept_ell(s, m) = 0 < nkeep[m][s] ? like.ell[nkeep[m][s] - 1] : 0.0;
      for (int i = 0; i < nell; ++i) {
        ir_spectra(s, i, m) = ir[m][s][i];
        uv_fraction(s, i, m) = uvfrac[m][s][i];
        keep_mask(s, i, m) = i < nkeep[m][s] ? 1.0 : 0.0;
      }
    }
  }

  free(full);
  free(ir);
  free(uvfrac);
  free(nkeep);

  py::dict out;
  out["kmax"]        = carma::col_to_arr(cut_wavenumbers);
  out["alpha"]       = alpha;
  out["ell"]         = carma::col_to_arr(ell);
  if (CutSpectrum::gg == probe) {
    out["nautos"] = tomo.clustering_Npowerspectra;
  }
  else {
    out["pairs"] = carma::mat_to_arr(pairs);
  }
  out["lmax"]        = carma::mat_to_arr(last_kept_ell);
  out["mask"]        = carma::cube_to_arr(keep_mask);
  out["uv_fraction"] = carma::cube_to_arr(uv_fraction);
  out["full"]        = carma::mat_to_arr(full_spectra);
  out["ir"]          = carma::cube_to_arr(ir_spectra);
  return out;
}

// ---------------------------------------------------------------------------
// Pybind wrappers of the scale-cut ("scuts") diagnostics: two tool
// families over each observable X in {xi_pm (real space); C_ss
// (Fourier space)},
//
//   dlnX/dlnk  - where in wavenumber the signal comes from
//   RF_X(kmax) - what fraction of it comes from below kmax
//
// (definitions restated at the family banners below; engines in
// cosmo2D_scuts.c), plus the UV-fraction scale-cut family
// (arXiv:2603.13031): the k-window spectra and scale-cut dictionaries
// of C_gg, C_ss, C_gs and w_gg, from C_gg_kwindow_tomo_cpp on.
//
// Same batching and layout conventions as cosmo2D_wrapper.cpp: array
// overloads are the batch tools, scalar overloads are point
// diagnostics that pay the full batch cost. The CMB-lensing wrappers
// (w_ks, C_ks) are in cmb_data_vector/cosmo2D_scuts_wrapper_cmb.cpp.
//
// Invalid inputs. Each wrapper checks its inputs and the installed
// tomography and binning, and passes a bad value to fail_interactive
// (interactive_failure.hpp). "Rejected" in the headers below means:
//   - the pip module _cosmolike_core raises a Python ValueError;
//   - a survey project module logs the message and exits with status 1.
// The parameter lists below name the argument checks. Every wrapper also
// rejects an installed state it cannot use: no spectra of its probe,
// invalid pair counts, no angular bins, invalid band centers, or sizes
// above INT_MAX. The helpers at the top of this file hold the shared
// checks.
// The checks run before the wrapper allocates its outputs or a C array,
// so a ValueError leaves no C array behind. The C routines keep their
// own checks, which can still end the process in both builds.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// DERIVATIVE dlnX/dlnk (2011.06469 eq 17) - REAL SPACE
//
// The Limber projections are integrals over the matter power spectrum;
// rewritten per log-wavenumber, X = int dlnk (dX/dlnk). The quantity
//
//   dlnX/dlnk = (dX/dlnk) / X
//
// is the observable's log-response: the fractional contribution to X
// per unit ln k. It says which wavenumbers a given data point actually
// measures - the raw material of the scale cuts. The RESPONSE FUNCTION
// banners below integrate |dlnX/dlnk| in ln k to decide how much of a
// point rides on untrusted small-scale power.
//
// This family: X = xi_pm(theta), Legendre sums of the dC_ss/dlnk rows
// (engines in cosmo2D_scuts.c).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Shared engine of the two dlnxi_dlnk_pm_tomo_limber_cpp overloads: one
// dlnxi_dlnk_pm_tomo_nointerp call at wavenumber k (which computes every
// tomographic pair and angular bin at once), scattered into the
// (theta, ni, nj) cubes with both bin orderings filled (xi is symmetric).
//
// That call returns a new C array [2][NSIZE*Ntheta] ([0] = xi+,
// [1] = xi-; entry nz*Ntheta + i = pair nz at angular bin i), with
// NSIZE = tomo.shear_Npowerspectra. The helper copies it into XP and XM
// and frees it before it returns.
//
// The helper does not validate. Both overloads check k, the installed
// shear tomography and the angular binning before they allocate XP and
// XM.
//
// Parameters:
//   k  - wavenumber in (Mpc/h)^-1
//   XP - output xi+ cube (Ntheta, shear_nbin, shear_nbin)
//   XM - output xi- cube (Ntheta, shear_nbin, shear_nbin)
//
// Returns:
//   nothing; the result is written into XP and XM
// ---------------------------------------------------------------------------
static void dlnxi_dlnk_cubes(
    const double k,           // wavenumber in (Mpc/h)^-1
    arma::Cube<double>& XP,   // output xi+ (Ntheta, shear_nbin, shear_nbin)
    arma::Cube<double>& XM    // output xi- (Ntheta, shear_nbin, shear_nbin)
  )
{
  // one batch call; each (pair, angular bin) entry goes to both orderings
  const int NSIZE = tomo.shear_Npowerspectra;
  double** tmp = dlnxi_dlnk_pm_tomo_nointerp(k);
  for (int nz = 0; nz < NSIZE; ++nz) {
    const int z1 = Z1(nz);
    const int z2 = Z2(nz);
    for (int i = 0; i < Ntable.Ntheta; ++i) {
      const int q = nz * Ntable.Ntheta + i;
      XP(i, z1, z2) = tmp[0][q];
      XP(i, z2, z1) = tmp[0][q];
      XM(i, z1, z2) = tmp[1][q];
      XM(i, z2, z1) = tmp[1][q];
    }
  }
  free(tmp);
}

// ---------------------------------------------------------------------------
// dlnxi_pm/dlnk at one wavenumber, every tomographic pair and angular bin
// (one wavenumber is already a full batch: dlnxi_dlnk_cubes computes all
// pairs and bins in one call).
//
// Parameters:
//   k - wavenumber in (Mpc/h)^-1; a k that is NaN, infinite or <= 0 is
//       rejected
//
// Returns:
//   (xi+, xi-) tuple of numpy arrays of shape
//   (Ntheta, shear_nbin, shear_nbin): rows = angular bin, both bin
//   orderings filled (xi is symmetric)
// ---------------------------------------------------------------------------
py::tuple dlnxi_dlnk_pm_tomo_limber_cpp(
    const double k    // wavenumber in (Mpc/h)^-1
  )
{
  static constexpr std::string_view fname = "dlnxi_dlnk_pm_tomo_limber_cpp"sv;

  check_real_space_shape(fname);
  if (!std::isfinite(k) || 0.0 >= k) {
    fail_interactive("{}: k must be finite and positive", fname);
  }
  arma::Cube<double> dlnxp_dlnk(Ntable.Ntheta,
                                redshift.shear_nbin,
                                redshift.shear_nbin,
                                arma::fill::zeros);
  arma::Cube<double> dlnxm_dlnk(Ntable.Ntheta,
                                redshift.shear_nbin,
                                redshift.shear_nbin,
                                arma::fill::zeros);
  dlnxi_dlnk_cubes(k, dlnxp_dlnk, dlnxm_dlnk);

  // cube_to_arr on a non-const local cube moves its buffer (cubes of up to
  // 64 entries are copied) into a heap Cube the numpy array owns and frees
  return py::make_tuple(carma::cube_to_arr(dlnxp_dlnk),
                        carma::cube_to_arr(dlnxm_dlnk));
}

// ---------------------------------------------------------------------------
// dlnxi_pm/dlnk at many wavenumbers, stacked by to_np4d from one
// dlnxi_dlnk_cubes call per k (serial loop; each call is already a full
// batch over pairs and bins).
//
// Parameters:
//   k - wavenumbers in (Mpc/h)^-1; an empty array, or any k(m) that is
//       NaN, infinite or <= 0, is rejected
//
// Returns:
//   (xi+, xi-) tuple of numpy arrays of shape
//   (nk, Ntheta, shear_nbin, shear_nbin): leading axis = wavenumber,
//   both bin orderings filled (xi is symmetric)
// ---------------------------------------------------------------------------
py::tuple dlnxi_dlnk_pm_tomo_limber_cpp(
    const arma::Col<double> k    // wavenumbers in (Mpc/h)^-1
  )
{
  static constexpr std::string_view fname = "dlnxi_dlnk_pm_tomo_limber_cpp"sv;

  const int nk = checked_count(k.n_elem, "k", fname);
  check_real_space_shape(fname);
  check_positive(k, "k", fname);

  // one (Ntheta, nbin, nbin) cube per wavenumber, each from one full
  // batch over pairs and angular bins
  arma::field<arma::Cube<double>> dlnxp_dlnk(nk);
  arma::field<arma::Cube<double>> dlnxm_dlnk(nk);
  for (int m = 0; m < nk; ++m) {
    arma::Cube<double> tdlnxp_dlnk(Ntable.Ntheta,
                                   redshift.shear_nbin,
                                   redshift.shear_nbin,
                                   arma::fill::zeros);
    arma::Cube<double> tdlnxm_dlnk(Ntable.Ntheta,
                                   redshift.shear_nbin,
                                   redshift.shear_nbin,
                                   arma::fill::zeros);
    dlnxi_dlnk_cubes(k(m), tdlnxp_dlnk, tdlnxm_dlnk);
    dlnxp_dlnk(m) = tdlnxp_dlnk;
    dlnxm_dlnk(m) = tdlnxm_dlnk;
  }

  // conversion: the cubes stacked along a leading wavenumber axis
  return py::make_tuple(to_np4d(dlnxp_dlnk), to_np4d(dlnxm_dlnk));
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// DERIVATIVE dlnX/dlnk (2011.06469 eq 17) - FOURIER SPACE
//
// The same log-response dlnX/dlnk = (dX/dlnk)/X as the REAL SPACE
// banner above, for X = C_l^ss.
//
// In Limber each (k, l) pair maps onto one line-of-sight node
// chi = (l + 1/2)/k, so dC/dlnk is a single evaluation of the C_l
// integrand at that node (see dC_ss_dlnk_tomo_limber in
// cosmo2D_scuts.c); the value is 0 when the node falls outside the
// source support.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Shared batch engine of the two dlnC_ss_dlnk_tomo_limber_cpp overloads:
// dlnC = dC/C computed exactly on the (ln k, ell) grid by the normalized
// mode of dC_ss_dlnk_tomo_limber_work. That routine writes a temporary C
// array [2][NSIZE][nk][nl] ([0] = EE, [1] = BB), with NSIZE =
// tomo.shear_Npowerspectra and row nz the pair (Z1(nz), Z2(nz)). The
// helper copies it into EE and BB and frees it before it returns.
//
// Only the pairs with Z1 <= Z2 are filled (the upper triangle in the two
// bin indices). The reversed entries keep the zeros the caller wrote, so
// the scalar overload sorts its bin pair before it reads.
//
// Parameters:
//   lnk - ln k grid values (length nk), k in (Mpc/h)^-1
//   l   - multipole values (length nl)
//   EE  - E-mode output: field of nk cubes (nl, shear_nbin, shear_nbin),
//         allocated and zero-filled by the caller
//   BB  - B-mode output, same shape as EE
//
// Returns:
//   nothing; the result is written into EE and BB
// ---------------------------------------------------------------------------
static void dlnC_ss_dlnk_cubes(
    const vector& lnk, const vector& l,
    arma::field<cube>& EE, arma::field<cube>& BB)
{
  const int nk = static_cast<int>(lnk.n_elem);
  const int nl = static_cast<int>(l.n_elem);
  const int NSIZE = tomo.shear_Npowerspectra;
  double**** tmp = (double****) malloc4d(2, NSIZE, nk, nl);
  dC_ss_dlnk_tomo_limber_work(lnk.memptr(), nk, l.memptr(), nl, NSIZE, 1, tmp);
  for (int m = 0; m < nk; ++m) {
    for (int nz = 0; nz < NSIZE; ++nz) {
      for (int i = 0; i < nl; ++i) {
        EE(m)(i, Z1(nz), Z2(nz)) = tmp[0][nz][m][i];
        BB(m)(i, Z1(nz), Z2(nz)) = tmp[1][nz][m][i];
      }
    }
  }
  free(tmp);
}


// ---------------------------------------------------------------------------
// dlnC_ss/dlnk at one (k, l) for the (ni, nj) source pair in either
// ordering; 0 when the Limber node chi = (l + 1/2)/k falls outside the
// source support.
//
// Point diagnostic: runs the full batch of dlnC_ss_dlnk_cubes at a
// single (k, l) and reads one entry, so it pays the whole-tomography
// batch cost per call. Loops over (k, l, ni, nj) should call the array
// overload once and index the returned arrays instead.
//
// dlnC_ss_dlnk_cubes fills only the pairs with Z1 <= Z2, so the call
// sorts the bin pair and reads (min(ni, nj), max(ni, nj)).
//
// Parameters:
//   k  - wavenumber in (Mpc/h)^-1; a k that is NaN, infinite or <= 0 is
//        rejected
//   l  - multipole; an l that is NaN, infinite or <= 0 is rejected
//   ni - first source redshift bin; a bin outside [0, shear_nbin) is
//        rejected
//   nj - second source redshift bin; same validation as ni
//
// Returns:
//   (EE, BB) tuple of doubles
// ---------------------------------------------------------------------------
py::tuple dlnC_ss_dlnk_tomo_limber_cpp(
    const double k,   // wavenumber in (Mpc/h)^-1
    const double l,   // multipole
    const int ni,     // first source redshift bin
    const int nj      // second source redshift bin
  )
{
  static constexpr std::string_view fname = "dlnC_ss_dlnk_tomo_limber_cpp"sv;

  if (!std::isfinite(k) || 0.0 >= k ||
      !std::isfinite(l) || 0.0 >= l) {
    fail_interactive("{}: k and l must be finite and positive", fname);
  }
  if (0 > ni || ni >= redshift.shear_nbin ||
      0 > nj || nj >= redshift.shear_nbin) {
    fail_interactive("{}: invalid bin input (ni, nj) = ({}, {})",
                     fname, ni, nj);
  }
  check_shear_sample(fname);
  vector lnk(1), lx(1);
  lnk(0) = std::log(k);
  lx(0) = l;
  arma::field<cube> EE(1);
  arma::field<cube> BB(1);
  EE(0).zeros(1, redshift.shear_nbin, redshift.shear_nbin);
  BB(0).zeros(1, redshift.shear_nbin, redshift.shear_nbin);
  dlnC_ss_dlnk_cubes(lnk, lx, EE, BB);
  const int zmin = (ni < nj ? ni : nj);
  const int zmax = (ni < nj ? nj : ni);
  return py::make_tuple(EE(0)(0,zmin,zmax), BB(0)(0,zmin,zmax));
}

// ---------------------------------------------------------------------------
// dlnC_ss/dlnk on a (k, l) grid, scattered from one dlnC_ss_dlnk_cubes
// call; only the enumerated Z1 <= Z2 ordering is filled, the reversed
// entries stay zero.
//
// Parameters:
//   k - wavenumbers in (Mpc/h)^-1; an empty array, or any k(m) that is
//       NaN, infinite or <= 0, is rejected
//   l - multipoles; an empty array, or any l(i) that is NaN, infinite
//       or <= 0, is rejected
// A grid with nk * nl above INT_MAX is rejected too:
// dC_ss_dlnk_tomo_limber_work numbers the (k, l) nodes with one int.
//
// Returns:
//   (EE, BB) tuple of numpy arrays of shape
//   (nk, nl, shear_nbin, shear_nbin): leading axis = wavenumber, then
//   multipole, then the source bin pair
// ---------------------------------------------------------------------------
py::tuple dlnC_ss_dlnk_tomo_limber_cpp(
    const arma::Col<double> k,   // wavenumbers in (Mpc/h)^-1
    const arma::Col<double> l    // multipoles
  )
{
  static constexpr std::string_view fname = "dlnC_ss_dlnk_tomo_limber_cpp"sv;

  const int nk = checked_count(k.n_elem, "k", fname);
  const int nl = checked_count(l.n_elem, "l", fname);
  if (static_cast<arma::uword>(INT_MAX) / l.n_elem < k.n_elem) {
    fail_interactive("{}: k*l dimension exceeds int range", fname);
  }
  check_positive(l, "l", fname);
  check_shear_sample(fname);
  vector lnk = log_wavenumbers(k, fname);
  arma::field<cube> EE(nk);
  arma::field<cube> BB(nk);
  for (int m = 0; m < nk; ++m) {
    EE(m).zeros(nl, redshift.shear_nbin, redshift.shear_nbin);
    BB(m).zeros(nl, redshift.shear_nbin, redshift.shear_nbin);
  }
  dlnC_ss_dlnk_cubes(lnk, l, EE, BB);
  return py::make_tuple(to_np4d(EE), to_np4d(BB));
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// RESPONSE FUNCTION RF (2011.06469 eq 17) - REAL SPACE
//
// The scale-cut statistic. For a data point of observable X,
//
//   RF(kmax) = int_{-inf}^{ln kmax} dlnk |dlnX/dlnk|
//              / int_{-inf}^{+inf} dlnk |dlnX/dlnk|
//
// is the fraction of the point's total log-k response accumulated
// below kmax; 1 - RF(kmax) is the share riding on scales above kmax,
// where the power-spectrum modeling (nonlinearity, baryons) is not
// trusted.
//
// Per-point cuts come from solving RF(kk) = alpha downstream of these
// exports (neither this file nor cosmo2D_scuts.c root-finds; see the
// cosmo2D_scuts.c preamble). kk is the wavenumber below which the
// point has accumulated fraction alpha of its response, and 2011.06469
// keeps the point when kk <= kmax.
//
// This family: X = xi_pm(theta).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Shared batch engine of the two RF_xi_tomo_limber_cpp overloads:
// RF computed by RF_xi_tomo_limber_work on the ln kmax grid. That
// routine writes a temporary C array [2][NSIZE][nk][Ntheta]
// ([0] = xi+, [1] = xi-), with NSIZE = tomo.shear_Npowerspectra and row
// nz the pair (Z1(nz), Z2(nz)). The helper copies it into XP and XM and
// frees it before it returns.
//
// xi is symmetric in the two source bins, so the helper fills both
// orderings, (i, Z1, Z2) and (i, Z2, Z1).
//
// Parameters:
//   lnkmax - ln kmax values (length nk), kmax in (Mpc/h)^-1
//   XP     - xi+ output: field of nk cubes (Ntheta, shear_nbin,
//            shear_nbin), allocated and zero-filled by the caller
//   XM     - xi- output, same shape as XP
//
// Returns:
//   nothing; the result is written into XP and XM
// ---------------------------------------------------------------------------
static void RF_xi_cubes(
    const vector& lnkmax, arma::field<cube>& XP, arma::field<cube>& XM)
{
  const int nk = static_cast<int>(lnkmax.n_elem);
  const int NSIZE = tomo.shear_Npowerspectra;
  double**** tmp = (double****) malloc4d(2, NSIZE, nk, Ntable.Ntheta);
  RF_xi_tomo_limber_work(lnkmax.memptr(), nk, NSIZE, tmp);
  for (int m = 0; m < nk; ++m) {
    for (int nz = 0; nz < NSIZE; ++nz) {
      const int z1 = Z1(nz);
      const int z2 = Z2(nz);
      for (int i = 0; i < Ntable.Ntheta; ++i) {
        XP(m)(i,z1,z2) = tmp[0][nz][m][i];
        XP(m)(i,z2,z1) = XP(m)(i,z1,z2);
        XM(m)(i,z1,z2) = tmp[1][nz][m][i];
        XM(m)(i,z2,z1) = XM(m)(i,z1,z2);
      }
    }
  }
  free(tmp);
}


// ---------------------------------------------------------------------------
// Real-space response function RF(kmax, theta_nt) (2011.06469 eq 17)
// for the (ni, nj) source pair in either ordering.
//
// Point diagnostic: runs the full batch of RF_xi_cubes at a single kmax
// and reads one entry, so it pays the whole-tomography batch cost per
// call. Loops over (kmax, nt, ni, nj) should call the array overload
// once and index the returned arrays instead.
//
// RF_xi_cubes fills both bin orderings, so the call reads (nt, ni, nj)
// as given.
//
// Parameters:
//   k  - cutoff wavenumber kmax in (Mpc/h)^-1; a k that is NaN,
//        infinite or <= 0 is rejected
//   nt - angular bin index; an index outside [0, Ntheta) is rejected
//   ni - first source redshift bin; a bin outside [0, shear_nbin) is
//        rejected
//   nj - second source redshift bin; same validation as ni
//
// Returns:
//   (RF for xi+, RF for xi-) tuple of doubles
// ---------------------------------------------------------------------------
py::tuple RF_xi_tomo_limber_cpp(
    const double k,   // cutoff wavenumber kmax in (Mpc/h)^-1
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // first source redshift bin
    const int nj      // second source redshift bin
  )
{
  static constexpr std::string_view fname = "RF_xi_tomo_limber_cpp"sv;

  if (!std::isfinite(k) || 0.0 >= k) {
    fail_interactive("{}: k = {} not positive", fname, k);
  }
  if (0 > nt || nt >= Ntable.Ntheta ||
      0 > ni ||
      ni >= redshift.shear_nbin || 0 > nj ||
      nj >= redshift.shear_nbin) {
    fail_interactive("{}: invalid angular or source bin", fname);
  }
  check_real_space_shape(fname);
  vector lnkmax(1);
  lnkmax(0) = std::log(k);
  arma::field<cube> XP(1);
  arma::field<cube> XM(1);
  XP(0).zeros(Ntable.Ntheta, redshift.shear_nbin, redshift.shear_nbin);
  XM(0).zeros(Ntable.Ntheta, redshift.shear_nbin, redshift.shear_nbin);
  RF_xi_cubes(lnkmax, XP, XM);
  return py::make_tuple(XP(0)(nt,ni,nj), XM(0)(nt,ni,nj));
}

// ---------------------------------------------------------------------------
// Real-space response function RF(kmax, theta) (2011.06469 eq 17) on a
// kmax grid, scattered from one RF_xi_cubes call with both bin orderings
// filled (xi is symmetric).
//
// Parameters:
//   k - cutoff wavenumbers kmax in (Mpc/h)^-1; an empty array, or any
//       k(m) that is NaN, infinite or <= 0, is rejected
//
// Returns:
//   (xi+, xi-) tuple of numpy arrays of shape
//   (nk, Ntheta, shear_nbin, shear_nbin): leading axis = kmax, then
//   angular bin, then the source bin pair
// ---------------------------------------------------------------------------
py::tuple RF_xi_tomo_limber_cpp(
    const arma::Col<double> k    // cutoff wavenumbers kmax in (Mpc/h)^-1
  )
{
  static constexpr std::string_view fname = "RF_xi_tomo_limber_cpp"sv;

  const int nk = checked_count(k.n_elem, "k", fname);
  check_real_space_shape(fname);
  vector lnkmax = log_wavenumbers(k, fname);
  arma::field<cube> XP(nk);
  arma::field<cube> XM(nk);
  for (int m = 0; m < nk; ++m) {
    XP(m).zeros(Ntable.Ntheta, redshift.shear_nbin, redshift.shear_nbin);
    XM(m).zeros(Ntable.Ntheta, redshift.shear_nbin, redshift.shear_nbin);
  }
  RF_xi_cubes(lnkmax, XP, XM);
  return py::make_tuple(to_np4d(XP), to_np4d(XM));
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// RESPONSE FUNCTION RF (2011.06469 eq 17) - FOURIER SPACE
//
// The same statistic as the REAL SPACE banner above - RF(kmax) =
// (response below kmax) / (total response), from integrating
// |dlnX/dlnk| in ln k - for X = C_l^ss per multipole.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Shared batch engine of the two RF_C_ss_tomo_limber_cpp overloads:
// RF computed by RF_C_ss_tomo_limber_work on the (ln kmax, ell) grid.
// That routine writes a temporary C array [2][NSIZE][nk][nl]
// ([0] = EE, [1] = BB), with NSIZE = tomo.shear_Npowerspectra and row
// nz the pair (Z1(nz), Z2(nz)). The helper copies it into EE and BB and
// frees it before it returns.
//
// As in dlnC_ss_dlnk_cubes, only the pairs with Z1 <= Z2 are filled.
// The reversed entries keep the zeros the caller wrote, so the scalar
// overload sorts its bin pair before it reads.
//
// Parameters:
//   lnkmax - ln kmax values (length nk), kmax in (Mpc/h)^-1
//   l      - multipole values (length nl)
//   EE     - E-mode output: field of nk cubes (nl, shear_nbin,
//            shear_nbin), allocated and zero-filled by the caller
//   BB     - B-mode output, same shape as EE
//
// Returns:
//   nothing; the result is written into EE and BB
// ---------------------------------------------------------------------------
static void RF_C_ss_cubes(
    const vector& lnkmax, const vector& l,
    arma::field<cube>& EE, arma::field<cube>& BB)
{
  const int nk = static_cast<int>(lnkmax.n_elem);
  const int nl = static_cast<int>(l.n_elem);
  const int NSIZE = tomo.shear_Npowerspectra;
  double**** tmp = (double****) malloc4d(2, NSIZE, nk, nl);
  RF_C_ss_tomo_limber_work(lnkmax.memptr(), nk, l.memptr(), nl, NSIZE, tmp);
  for (int m = 0; m < nk; ++m) {
    for (int nz = 0; nz < NSIZE; ++nz) {
      for (int i = 0; i < nl; ++i) {
        EE(m)(i, Z1(nz), Z2(nz)) = tmp[0][nz][m][i];
        BB(m)(i, Z1(nz), Z2(nz)) = tmp[1][nz][m][i];
      }
    }
  }
  free(tmp);
}


// ---------------------------------------------------------------------------
// Fourier-space response function RF(kmax, l) (2011.06469 eq 17) for
// the (ni, nj) source pair in either ordering.
//
// Point diagnostic: runs the full batch of RF_C_ss_cubes at a single
// (kmax, l) and reads one entry, so it pays the whole-tomography batch
// cost per call. Loops over (kmax, l, ni, nj) should call the array
// overload once and index the returned arrays instead.
//
// RF_C_ss_cubes fills only the pairs with Z1 <= Z2, so the call sorts
// the bin pair and reads (min(ni, nj), max(ni, nj)).
//
// Parameters:
//   k  - cutoff wavenumber kmax in (Mpc/h)^-1; a k that is NaN,
//        infinite or <= 0 is rejected
//   l  - multipole; an l that is NaN, infinite or <= 0 is rejected
//   ni - first source redshift bin; a bin outside [0, shear_nbin) is
//        rejected
//   nj - second source redshift bin; same validation as ni
//
// Returns:
//   (RF for EE, RF for BB) tuple of doubles
// ---------------------------------------------------------------------------
py::tuple RF_C_ss_tomo_limber_cpp(
    const double k,   // cutoff wavenumber kmax in (Mpc/h)^-1
    const double l,   // multipole
    const int ni,     // first source redshift bin
    const int nj      // second source redshift bin
  )
{
  static constexpr std::string_view fname = "RF_C_ss_tomo_limber_cpp"sv;

  if (!std::isfinite(k) || 0.0 >= k ||
      !std::isfinite(l) || 0.0 >= l) {
    fail_interactive("{}: k and l must be finite and positive", fname);
  }
  if (0 > ni || ni >= redshift.shear_nbin ||
      0 > nj || nj >= redshift.shear_nbin) {
    fail_interactive("{}: invalid bin input (ni, nj) = ({}, {})",
                     fname, ni, nj);
  }
  check_shear_sample(fname);
  vector lnkmax(1), lx(1);
  lnkmax(0) = std::log(k);
  lx(0) = l;
  arma::field<cube> EE(1);
  arma::field<cube> BB(1);
  EE(0).zeros(1, redshift.shear_nbin, redshift.shear_nbin);
  BB(0).zeros(1, redshift.shear_nbin, redshift.shear_nbin);
  RF_C_ss_cubes(lnkmax, lx, EE, BB);
  const int zmin = (ni < nj ? ni : nj);
  const int zmax = (ni < nj ? nj : ni);
  return py::make_tuple(EE(0)(0,zmin,zmax), BB(0)(0,zmin,zmax));
}

// ---------------------------------------------------------------------------
// Fourier-space response function RF(kmax, l) (2011.06469 eq 17) on a
// (kmax, l) grid, scattered from one RF_C_ss_cubes call; only the
// enumerated Z1 <= Z2 ordering is filled, the reversed entries stay
// zero.
//
// Parameters:
//   k - cutoff wavenumbers kmax in (Mpc/h)^-1; an empty array, or any
//       k(m) that is NaN, infinite or <= 0, is rejected
//   l - multipoles; an empty array, or any l(i) that is NaN, infinite
//       or <= 0, is rejected
//
// Returns:
//   (EE, BB) tuple of numpy arrays of shape
//   (nk, nl, shear_nbin, shear_nbin): leading axis = kmax, then
//   multipole, then the source bin pair
// ---------------------------------------------------------------------------
py::tuple RF_C_ss_tomo_limber_cpp(
    const arma::Col<double> k,   // cutoff wavenumbers kmax in (Mpc/h)^-1
    const arma::Col<double> l    // multipoles
  )
{
  static constexpr std::string_view fname = "RF_C_ss_tomo_limber_cpp"sv;

  const int nk = checked_count(k.n_elem, "k", fname);
  const int nl = checked_count(l.n_elem, "l", fname);
  check_positive(l, "l", fname);
  check_shear_sample(fname);
  vector lnkmax = log_wavenumbers(k, fname);
  arma::field<cube> EE(nk);
  arma::field<cube> BB(nk);
  for (int m = 0; m < nk; ++m) {
    EE(m).zeros(nl, redshift.shear_nbin, redshift.shear_nbin);
    BB(m).zeros(nl, redshift.shear_nbin, redshift.shear_nbin);
  }
  RF_C_ss_cubes(lnkmax, l, EE, BB);
  return py::make_tuple(to_np4d(EE), to_np4d(BB));
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// UV-FRACTION SCALE CUT: FOURIER C_gg (arXiv:2603.13031)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The Fourier gg spectra at the data-vector band centers (like.ell)
// with the k window of the UV-fraction scale cuts (arXiv:2603.13031):
// the IR part (keep_ir = 1, modes k <= kmax/D(z)) or the UV part
// (keep_ir = 0), or the full spectra for kmax <= 0. Engine:
// C_gg_kwindow_tomo_ells (cosmo2D_scuts.c). The two parts add up to
// the full spectra; this is the diagnostic that checks it.
//
// Parameters:
//   kmax    - cut at z = 0 in h/Mpc; kmax <= 0 = no window; a NaN or
//             infinite kmax is rejected
//   keep_ir - 1 = IR part, 0 = UV part; any other value is rejected
//
// Returns:
//   (autos, pairs) tuple of numpy arrays, shapes
//   (clustering_Npowerspectra, nell) and (gg_cross_npairs, nell)
// ---------------------------------------------------------------------------
py::tuple C_gg_kwindow_tomo_cpp(
    const double kmax,   // cut at z = 0 in h/Mpc (<= 0: no window)
    const int keep_ir    // 1 = IR part, 0 = UV part
  )
{
  static constexpr std::string_view fname = "C_gg_kwindow_tomo_cpp"sv;

  check_kwindow_args(kmax, keep_ir, fname);
  const int nell = like.Ncl;
  check_fourier_bands(fname);
  const int nautos = tomo.clustering_Npowerspectra;
  if (0 >= nautos || nautos != redshift.clustering_nbin) {
    fail_interactive("{}: clustering pair count must match installed lens bins",
                     fname);
  }
  const int npairs = get_gg_cross_npairs();
  if (0 > npairs) {
    fail_interactive("{}: invalid cross pair count", fname);
  }
  matrix auto_spectra(nautos, nell);
  matrix cross_spectra(npairs, nell);
  double** ca = (double**) malloc2d(nautos, nell);
  double** cx = 0 < npairs ? (double**) malloc2d(npairs, nell) : nullptr;
  C_gg_kwindow_tomo_ells(kmax, keep_ir, like.ell, nell, ca, cx);
  for (int i = 0; i < nell; ++i) {
    for (int s = 0; s < nautos; ++s) {
      auto_spectra(s, i) = ca[s][i];
    }
    for (int n = 0; n < npairs; ++n) {
      cross_spectra(n, i) = cx[n][i];
    }
  }
  free(ca);
  if (nullptr != cx) {
    free(cx);
  }
  return py::make_tuple(carma::mat_to_arr(auto_spectra),
                        carma::mat_to_arr(cross_spectra));
}

// ---------------------------------------------------------------------------
// The white-noise correction alone, at the data-vector band centers:
// what C_gg_kwindow_white_noise_ells (nonlimber/cosmo2D_nonlimber_svd.c)
// adds to the low-rank IR spectra at this kmax - the one-loop constant's
// finite-k IR projection minus its Limber-step one.
//
// C_gg_kwindow_tomo_cpp already applies it; this export isolates it for
// notebooks and the scale-cut tests, which compare it against an
// independent quadrature. Zero unless the low-rank engine runs with
// one-loop galaxies. For the model of the last evaluation.
//
// Side effects: turns the global k window gg_kwin on around the call
// and off again before it returns.
//
// Parameters:
//   kmax - the cut at z = 0 in h/Mpc; must be finite and > 0
//
// Returns:
//   (autos, pairs) tuple of numpy arrays, shapes
//   (clustering_Npowerspectra, nell) and (gg_cross_npairs, nell)
// ---------------------------------------------------------------------------
py::tuple C_gg_kwindow_white_noise_cpp(
    const double kmax    // cut at z = 0 in h/Mpc
  )
{
  static constexpr std::string_view fname = "C_gg_kwindow_white_noise_cpp"sv;

  if (!std::isfinite(kmax) || 0.0 >= kmax) {
    fail_interactive("{}: kmax must be finite and positive", fname);
  }
  const int nell = like.Ncl;
  check_fourier_bands(fname);
  const int nautos = tomo.clustering_Npowerspectra;
  if (0 >= nautos || nautos != redshift.clustering_nbin) {
    fail_interactive("{}: clustering pair count must match installed lens bins",
                     fname);
  }
  const int npairs = get_gg_cross_npairs();
  if (0 > npairs) {
    fail_interactive("{}: invalid cross pair count", fname);
  }
  matrix auto_correction(nautos, nell);
  matrix cross_correction(npairs, nell);
  double** ca = (double**) malloc2d(nautos, nell);
  double** cx = 0 < npairs ? (double**) malloc2d(npairs, nell) : nullptr;
  zero2d(ca, nautos, nell);
  if (nullptr != cx) {
    zero2d(cx, npairs, nell);
  }
  set_gg_kwindow(kmax, 1);
  if (0 == like.adopt_limber[0]) {
    C_gg_kwindow_white_noise_ells(like.ell, nell, ca, cx);
  }
  unset_gg_kwindow();
  for (int i = 0; i < nell; ++i) {
    for (int s = 0; s < nautos; ++s) {
      auto_correction(s, i) = ca[s][i];
    }
    for (int n = 0; n < npairs; ++n) {
      cross_correction(n, i) = cx[n][i];
    }
  }
  free(ca);
  if (nullptr != cx) {
    free(cx);
  }
  return py::make_tuple(carma::mat_to_arr(auto_correction),
                        carma::mat_to_arr(cross_correction));
}

// ---------------------------------------------------------------------------
// The UV-fraction scale cuts (arXiv:2603.13031) of the Fourier gg
// spectra at the data-vector band centers (like.ell): per band power
// the fraction |C_l^UV|/(|C_l^UV| + |C_l^IR|) of signal above the cut
// kmax/D(z), and the bands kept below alpha, for the cosmology and
// nuisances of the model's last evaluation. The engine is
// gg_scale_cuts_tomo_ells_work (cosmo2D_scuts.c, where the criterion
// is explained); this wrapper validates, and pack_fourier_cuts
// allocates, runs the engine and converts.
//
// The cuts are a diagnostic of that evaluated model: downstream
// analysis fixes the selected data and covariance rows and evaluates
// the full theory on them. The k window is never applied to measured
// spectra, and ordinary data-vector evaluations run without it.
//
// Spectrum rows s: the autos 0 .. clustering_Npowerspectra - 1, then
// the cross pairs in the order of the gg-cross block. Row s, column i
// is therefore entry nell*s + i counted from the first entry of the gg
// block of the data vector (the gg-cross block follows the gg block).
//
// Parameters:
//   kmax  - cuts at z = 0 in h/Mpc, strictly ascending; an empty array,
//           any kmax that is NaN, infinite or <= 0, or an array that is
//           not strictly ascending is rejected
//   alpha - allowed UV fraction, in (0, 1); other values are rejected
//
// Returns:
//   dict of numpy arrays (nspec = autos + cross pairs, nell = band
//   centers, nk = number of cuts); kmax and ell come out of CARMA as
//   one-column arrays (np.ravel gives the 1d arrays):
//     kmax        (nk, 1)              the cuts, as passed
//     alpha       float
//     ell         (nell, 1)            the band centers
//     nautos      int                  rows 0 .. nautos - 1 are autos
//     lmax        (nspec, nk)          center of the last band kept
//                                      (0 when no band survives)
//     mask        (nspec, nell, nk)    1 = band kept, 0 = cut
//     uv_fraction (nspec, nell, nk)    |C^UV|/(|C^UV| + |C^IR|)
//     full        (nspec, nell)        the full spectra
//     ir          (nspec, nell, nk)    the IR parts
// ---------------------------------------------------------------------------
py::dict gg_scale_cuts_tomo_cpp(
    const arma::Col<double> kmax,   // cuts at z = 0 in h/Mpc
    const double alpha              // allowed UV fraction
  )
{
  static constexpr std::string_view fname = "gg_scale_cuts_tomo_cpp"sv;

  check_scale_grid(kmax, alpha, fname);
  check_fourier_bands(fname);
  const int nautos = tomo.clustering_Npowerspectra;
  const int npairs = get_gg_cross_npairs();
  if (0 >= nautos || 0 > npairs ||
      INT_MAX - npairs < nautos) {
    fail_interactive("{}: invalid clustering spectrum count", fname);
  }
  const int nspec = nautos + npairs;

  return pack_fourier_cuts(kmax, alpha, nspec, CutSpectrum::gg);
}

// ---------------------------------------------------------------------------
// The Fourier gg spectra with the k window at multipoles the caller
// chooses: C_gg_kwindow_tomo_cpp with ells in place of the data-vector
// band centers like.ell, which a real-space project never sets. Same
// engine (C_gg_kwindow_tomo_ells, cosmo2D_scuts.c), same outputs. The
// scale-cut tests of w(theta) use it at every integer l as an
// independent reference for the real-space driver.
//
// Parameters:
//   kmax    - cut at z = 0 in h/Mpc; kmax <= 0 = no window; a NaN or
//             infinite kmax is rejected
//   keep_ir - 1 = IR part, 0 = UV part; any other value is rejected
//   ells    - the multipoles (length nell >= 1; need not be integers);
//             an ells(i) that is NaN, infinite or <= 0 is rejected
//
// Returns:
//   (autos, pairs) tuple of numpy arrays, shapes
//   (clustering_Npowerspectra, nell) and (gg_cross_npairs, nell)
// ---------------------------------------------------------------------------
py::tuple C_gg_kwindow_tomo_ells_cpp(
    const double kmax,             // cut at z = 0 in h/Mpc (<= 0: no window)
    const int keep_ir,             // 1 = IR part, 0 = UV part
    const arma::Col<double> ells   // multipoles
  )
{
  static constexpr std::string_view fname = "C_gg_kwindow_tomo_ells_cpp"sv;

  check_kwindow_args(kmax, keep_ir, fname);
  const int nell = checked_count(ells.n_elem, "ells", fname);
  check_positive(ells, "ells", fname);
  const int nautos = tomo.clustering_Npowerspectra;
  if (0 >= nautos || nautos != redshift.clustering_nbin) {
    fail_interactive("{}: clustering pair count must match installed lens bins",
                     fname);
  }
  const int npairs = get_gg_cross_npairs();
  if (0 > npairs) {
    fail_interactive("{}: invalid cross pair count", fname);
  }
  matrix auto_spectra(nautos, nell);
  matrix cross_spectra(npairs, nell);
  double** ca = (double**) malloc2d(nautos, nell);
  double** cx = 0 < npairs ? (double**) malloc2d(npairs, nell) : nullptr;
  C_gg_kwindow_tomo_ells(kmax, keep_ir, ells.memptr(), nell, ca, cx);
  for (int i = 0; i < nell; ++i) {
    for (int s = 0; s < nautos; ++s) {
      auto_spectra(s, i) = ca[s][i];
    }
    for (int n = 0; n < npairs; ++n) {
      cross_spectra(n, i) = cx[n][i];
    }
  }
  free(ca);
  if (nullptr != cx) {
    free(cx);
  }
  return py::make_tuple(carma::mat_to_arr(auto_spectra),
                        carma::mat_to_arr(cross_spectra));
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// UV-FRACTION SCALE CUT: FOURIER C_ss AND C_gs (arXiv:2603.13031)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The Fourier cosmic-shear EE spectra at the data-vector band centers
// (like.ell) with the k window of the UV-fraction scale cuts
// (arXiv:2603.13031): the IR part (keep_ir = 1, modes k <= kmax/D(z))
// or the UV part (keep_ir = 0), or the full spectra for kmax <= 0.
// Engine: C_ss_kwindow_tomo_ells (cosmo2D_scuts.c), the Limber engine of
// the data vector. The values are the spectra before the shear
// calibration and the mask of the data vector.
//
// Parameters:
//   kmax    - cut at z = 0 in h/Mpc; kmax <= 0 = no window; a NaN or
//             infinite kmax is rejected
//   keep_ir - 1 = IR part, 0 = UV part; any other value is rejected
//
// Returns:
//   arma::Mat (shear_Npowerspectra, nell): row s = the source pair
//   (Z1(s), Z2(s)), the order of the ss block of the data vector
// ---------------------------------------------------------------------------
arma::Mat<double> C_ss_kwindow_tomo_cpp(
    const double kmax,   // cut at z = 0 in h/Mpc (<= 0: no window)
    const int keep_ir    // 1 = IR part, 0 = UV part
  )
{
  static constexpr std::string_view fname = "C_ss_kwindow_tomo_cpp"sv;

  check_kwindow_args(kmax, keep_ir, fname);
  const int nell = like.Ncl;
  check_fourier_bands(fname);
  const int nspec = tomo.shear_Npowerspectra;
  if (0 >= nspec) {
    fail_interactive("{}: no spectra", fname);
  }
  matrix shear_spectra(nspec, nell);
  double** cs = (double**) malloc2d(nspec, nell);
  C_ss_kwindow_tomo_ells(kmax, keep_ir, like.ell, nell, cs);
  for (int s = 0; s < nspec; ++s) {
    for (int i = 0; i < nell; ++i) {
      shear_spectra(s, i) = cs[s][i];
    }
  }
  free(cs);
  return shear_spectra;
}

// ---------------------------------------------------------------------------
// The Fourier galaxy-galaxy lensing spectra at the data-vector band
// centers (like.ell) with the k window of the UV-fraction scale cuts:
// the IR part (keep_ir = 1) or the UV part (keep_ir = 0), or the full
// spectra for kmax <= 0.
//
// Engine: C_gs_kwindow_tomo_ells (cosmo2D_scuts.c), with the projection
// the likelihood selected (like.adopt_limber[1]: Limber, or FKEM
// below LMAX_NOLIMBER). The values are the spectra before the shear
// calibration and the mask of the data vector.
//
// Parameters:
//   kmax    - cut at z = 0 in h/Mpc; kmax <= 0 = no window; a NaN or
//             infinite kmax is rejected
//   keep_ir - 1 = IR part, 0 = UV part; any other value is rejected
//
// Returns:
//   arma::Mat (ggl_Npowerspectra, nell): row s = the ggl pair
//   (ZL(s), ZS(s)) kept after init_ggl_exclude, the order of the gs
//   block of the data vector
// ---------------------------------------------------------------------------
arma::Mat<double> C_gs_kwindow_tomo_cpp(
    const double kmax,   // cut at z = 0 in h/Mpc (<= 0: no window)
    const int keep_ir    // 1 = IR part, 0 = UV part
  )
{
  static constexpr std::string_view fname = "C_gs_kwindow_tomo_cpp"sv;

  check_kwindow_args(kmax, keep_ir, fname);
  const int nell = like.Ncl;
  check_fourier_bands(fname);
  const int nspec = tomo.ggl_Npowerspectra;
  if (0 >= nspec) {
    fail_interactive("{}: no spectra", fname);
  }
  matrix ggl_spectra(nspec, nell);
  double** cs = (double**) malloc2d(nspec, nell);
  C_gs_kwindow_tomo_ells(kmax, keep_ir, like.ell, nell, cs);
  for (int s = 0; s < nspec; ++s) {
    for (int i = 0; i < nell; ++i) {
      ggl_spectra(s, i) = cs[s][i];
    }
  }
  free(cs);
  return ggl_spectra;
}

// ---------------------------------------------------------------------------
// The UV-fraction scale cuts (arXiv:2603.13031) of the Fourier
// cosmic-shear EE spectra at the data-vector band centers (like.ell):
// per band power the fraction |C_l^UV|/(|C_l^UV| + |C_l^IR|) of signal
// above the cut kmax/D(z), and the bands kept below alpha.
//
// The values hold for the cosmology and nuisances (intrinsic alignment
// included) of the model's last evaluation. The engine is
// ss_scale_cuts_tomo_ells_work (cosmo2D_scuts.c); this wrapper
// validates and pack_fourier_cuts does the rest, as for
// gg_scale_cuts_tomo_cpp.
//
// The step at kmax/D(z) falls between the Limber nodes, so the kept
// bands move with the quadrature. Use integration_accuracy >= 3 or
// integration_accuracy_ss >= 6 (the engine header explains why).
//
// The cuts are a diagnostic of that evaluated model: downstream
// analysis fixes the selected data and covariance rows and evaluates
// the full theory on them. The k window is never applied to measured
// spectra, and ordinary data-vector evaluations run without it.
//
// Spectrum rows s are the source pairs of the ss block of the data
// vector; row s, column i is entry nell*s + i counted from the first
// entry of that block. pairs names the two source bins of each row.
//
// Parameters:
//   kmax  - cuts at z = 0 in h/Mpc, strictly ascending; an empty array,
//           any kmax that is NaN, infinite or <= 0, or an array that is
//           not strictly ascending is rejected
//   alpha - allowed UV fraction, in (0, 1); other values are rejected
//
// Returns:
//   dict of numpy arrays (nspec = shear_Npowerspectra, nell = band
//   centers, nk = number of cuts); kmax and ell come out of CARMA as
//   one-column arrays (np.ravel gives the 1d arrays):
//     kmax        (nk, 1)              the cuts, as passed
//     alpha       float
//     ell         (nell, 1)            the band centers
//     pairs       (nspec, 2) int       (z_i, z_j), z_i <= z_j, per row
//     lmax        (nspec, nk)          center of the last band kept
//                                      (0 when no band survives)
//     mask        (nspec, nell, nk)    1 = band kept, 0 = cut
//     uv_fraction (nspec, nell, nk)    |C^UV|/(|C^UV| + |C^IR|)
//     full        (nspec, nell)        the full spectra
//     ir          (nspec, nell, nk)    the IR parts
// ---------------------------------------------------------------------------
py::dict ss_scale_cuts_tomo_cpp(
    const arma::Col<double> kmax,   // cuts at z = 0 in h/Mpc
    const double alpha              // allowed UV fraction
  )
{
  static constexpr std::string_view fname = "ss_scale_cuts_tomo_cpp"sv;

  check_scale_grid(kmax, alpha, fname);
  check_fourier_bands(fname);
  const int nspec = tomo.shear_Npowerspectra;
  if (0 >= nspec) {
    fail_interactive("{}: no spectra", fname);
  }

  return pack_fourier_cuts(kmax, alpha, nspec, CutSpectrum::ss);
}

// ---------------------------------------------------------------------------
// The UV-fraction scale cuts (arXiv:2603.13031) of the Fourier
// galaxy-galaxy lensing spectra at the data-vector band centers
// (like.ell), with the projection the likelihood selected
// (like.adopt_limber[1]): ss_scale_cuts_tomo_cpp above, key
// for key, with the ggl pairs as rows. The engine is
// gs_scale_cuts_tomo_ells_work (cosmo2D_scuts.c).
//
// Spectrum rows s are the ggl pairs of the gs block of the data vector,
// the ones the project keeps after init_ggl_exclude; row s, column i is
// entry nell*s + i counted from the first entry of that block. That
// pair list cannot be rebuilt in a notebook without the exclusion rule,
// so pairs names the lens and source bin of each row.
//
// Parameters:
//   kmax  - cuts at z = 0 in h/Mpc, strictly ascending; an empty array,
//           any kmax that is NaN, infinite or <= 0, or an array that is
//           not strictly ascending is rejected
//   alpha - allowed UV fraction, in (0, 1); other values are rejected
//
// Returns:
//   dict of numpy arrays (nspec = ggl_Npowerspectra, nell = band
//   centers, nk = number of cuts); kmax and ell come out of CARMA as
//   one-column arrays (np.ravel gives the 1d arrays):
//     kmax        (nk, 1)              the cuts, as passed
//     alpha       float
//     ell         (nell, 1)            the band centers
//     pairs       (nspec, 2) int       (lens bin, source bin) per row
//     lmax        (nspec, nk)          center of the last band kept
//                                      (0 when no band survives)
//     mask        (nspec, nell, nk)    1 = band kept, 0 = cut
//     uv_fraction (nspec, nell, nk)    |C^UV|/(|C^UV| + |C^IR|)
//     full        (nspec, nell)        the full spectra
//     ir          (nspec, nell, nk)    the IR parts
// ---------------------------------------------------------------------------
py::dict gs_scale_cuts_tomo_cpp(
    const arma::Col<double> kmax,   // cuts at z = 0 in h/Mpc
    const double alpha              // allowed UV fraction
  )
{
  static constexpr std::string_view fname = "gs_scale_cuts_tomo_cpp"sv;

  check_scale_grid(kmax, alpha, fname);
  check_fourier_bands(fname);
  const int nspec = tomo.ggl_Npowerspectra;
  if (0 >= nspec) {
    fail_interactive("{}: no spectra", fname);
  }

  return pack_fourier_cuts(kmax, alpha, nspec, CutSpectrum::gs);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// UV-FRACTION SCALE CUT: REAL-SPACE w_gg (arXiv:2603.13031)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// w(theta) of every lens bin with the k window of the UV-fraction scale
// cuts (arXiv:2603.13031): the IR part (keep_ir = 1, modes
// k <= kmax/D(z)) or the UV part (keep_ir = 0), or the full w(theta)
// for kmax <= 0.
//
// Engine: w_gg_kwindow_tomo (cosmo2D_scuts.c), with the projection the
// likelihood selected. With like.adopt_limber[0] = 1 the full
// w(theta) equals the data vector's w_gg_tomo bit for bit; on the
// non-Limber engines it differs by the early-exit step of w_gg_tomo
// (see the engine's header).
//
// The IR and UV parts add up to the full w(theta); the scale-cut tests
// verify that partition through this function.
//
// Parameters:
//   kmax    - cut at z = 0 in h/Mpc; kmax <= 0 = no window; a NaN or
//             infinite kmax is rejected
//   keep_ir - 1 = IR part, 0 = UV part; any other value is rejected
//
// Returns:
//   arma::Mat (clustering_Npowerspectra, Ntheta): row = lens bin,
//   column = angular bin (ascending theta)
// ---------------------------------------------------------------------------
arma::Mat<double> w_gg_kwindow_tomo_cpp(
    const double kmax,   // cut at z = 0 in h/Mpc (<= 0: no window)
    const int keep_ir    // 1 = IR part, 0 = UV part
  )
{
  static constexpr std::string_view fname = "w_gg_kwindow_tomo_cpp"sv;

  check_kwindow_args(kmax, keep_ir, fname);
  const int ntheta = Ntable.Ntheta;
  const int nbins = tomo.clustering_Npowerspectra;
  if (0 >= ntheta || 0 >= nbins ||
      nbins != redshift.clustering_nbin || INT_MAX / ntheta < nbins) {
    fail_interactive("{}: invalid clustering bins or angular binning", fname);
  }
  vector wv(nbins * ntheta, arma::fill::none);
  matrix window_correlation(nbins, ntheta);
  w_gg_kwindow_tomo(kmax, keep_ir, wv.memptr());
  for (int s = 0; s < nbins; ++s) {
    for (int i = 0; i < ntheta; ++i) {
      window_correlation(s, i) = wv[s * ntheta + i];
    }
  }
  return window_correlation;
}

// ---------------------------------------------------------------------------
// The UV-fraction scale cuts (arXiv:2603.13031) of w(theta), per lens
// bin, at the real-space angular bins: per bin the fraction
// |w_UV|/(|w_UV| + |w_IR|) of the correlation from modes above the cut
// kmax/D(z), the bins kept below alpha, and the smallest kept angle
// theta_min.
//
// The values hold for the cosmology and nuisances of the model's last
// evaluation. The engine is w_gg_scale_cuts_tomo_work (cosmo2D_scuts.c,
// where the criterion and the suffix rule are explained); this wrapper
// validates, allocates and converts.
//
// The cuts are a diagnostic of that evaluated model: downstream
// analysis fixes the selected data and covariance rows and evaluates
// the full theory on them. The k window is never applied to measured
// correlation functions, and ordinary data-vector evaluations run
// without it. Only the clustering autos are cut.
//
// theta_min is the center of the smallest kept bin, in the convention
// of get_binning_real_space (cosmo2D_wrapper.cpp): the area-weighted
// mean angle of the bin, in arcmin. When no bin survives, theta_min is
// the upper edge of the angular range (a value no measured bin
// reaches), and the all-zero row of mask is the authoritative
// statement.
//
// Parameters:
//   kmax  - cuts at z = 0 in h/Mpc, strictly ascending; an empty array,
//           any kmax that is NaN, infinite or <= 0, or an array that is
//           not strictly ascending is rejected
//   alpha - allowed UV fraction, in (0, 1); other values are rejected
//
// Returns:
//   dict of numpy arrays (nbin = clustering_nbin, nt = Ntheta,
//   nk = number of cuts); kmax and theta come out of CARMA as
//   one-column arrays, as the Fourier dict's kmax and ell:
//     kmax        (nk, 1)            the cuts, as passed
//     alpha       float
//     theta       (nt, 1)            angular bin centers in arcmin
//     nbins       int                lens bins (autos only)
//     theta_min   (nbin, nk)         smallest kept bin center, arcmin
//                                    (the range's upper edge when no
//                                    bin survives)
//     mask        (nbin, nt, nk)     1 = bin kept, 0 = cut
//     uv_fraction (nbin, nt, nk)     |w_UV|/(|w_UV| + |w_IR|)
//     full        (nbin, nt)         the full w(theta)
//     ir          (nbin, nt, nk)     the IR parts
// ---------------------------------------------------------------------------
py::dict w_gg_scale_cuts_tomo_cpp(
    const arma::Col<double> kmax,   // cuts at z = 0 in h/Mpc
    const double alpha              // allowed UV fraction
  )
{
  static constexpr std::string_view fname = "w_gg_scale_cuts_tomo_cpp"sv;

  check_scale_grid(kmax, alpha, fname);
  const int nk = static_cast<int>(kmax.n_elem);
  const int ntheta = Ntable.Ntheta;
  const int nbins = tomo.clustering_Npowerspectra;
  if (0 >= ntheta || 0 >= nbins ||
      nbins != redshift.clustering_nbin ||
      INT_MAX / ntheta < nbins) {
    fail_interactive("{}: invalid clustering bins or angular binning", fname);
  }
  const double arcmin = ARCMIN_TO_RAD;
  const double theta_edge = Ntable.vt[RANGE_MAX] / arcmin;
  vector theta = get_binning_real_space();
  matrix full_correlation(nbins, ntheta);
  matrix first_kept_theta(nbins, nk);
  cube ir_correlation(nbins, ntheta, nk);
  cube uv_fraction(nbins, ntheta, nk);
  cube keep_mask(nbins, ntheta, nk);
  vector cut_wavenumbers = kmax;

  double** full = (double**) malloc2d(nbins, ntheta);
  double*** ir = (double***) malloc3d(nk, nbins, ntheta);
  double*** uvfrac = (double***) malloc3d(nk, nbins, ntheta);
  int** nkeep = (int**) malloc2d_int(nk, nbins);
  w_gg_scale_cuts_tomo_work(kmax.memptr(), nk, alpha, full, ir, uvfrac, nkeep);
  for (int s = 0; s < nbins; ++s) {
    for (int i = 0; i < ntheta; ++i) {
      full_correlation(s, i) = full[s][i];
    }
  }
  for (int m = 0; m < nk; ++m) {
    for (int s = 0; s < nbins; ++s) {
      const int first_kept = ntheta - nkeep[m][s];
      first_kept_theta(s, m) = 0 < nkeep[m][s] ?
                               theta(first_kept) : theta_edge;
      for (int i = 0; i < ntheta; ++i) {
        ir_correlation(s, i, m) = ir[m][s][i];
        uv_fraction(s, i, m) = uvfrac[m][s][i];
        keep_mask(s, i, m) = i >= first_kept ? 1.0 : 0.0;
      }
    }
  }
  free(full);
  free(ir);
  free(uvfrac);
  free(nkeep);

  py::dict out;
  out["kmax"]        = carma::col_to_arr(cut_wavenumbers);
  out["alpha"]       = alpha;
  out["theta"]       = carma::col_to_arr(theta);
  out["nbins"]       = nbins;
  out["theta_min"]   = carma::mat_to_arr(first_kept_theta);
  out["mask"]        = carma::cube_to_arr(keep_mask);
  out["uv_fraction"] = carma::cube_to_arr(uv_fraction);
  out["full"]        = carma::mat_to_arr(full_correlation);
  out["ir"]          = carma::cube_to_arr(ir_correlation);
  return out;
}

} // end namespace cosmolike_interface
