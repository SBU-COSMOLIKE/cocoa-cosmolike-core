#ifndef COSMOLIKE_DIMENSIONS_COV_HPP
#define COSMOLIKE_DIMENSIONS_COV_HPP
#include "../interactive_failure.hpp"
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <spdlog/spdlog.h>
namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Input rules shared by the two routes into the covariance C code.
//
// - Production bindings (covariances/*_interface_cov.cpp) borrow the
//   caller's NumPy arrays: C reads that memory in place, with no copy.
// - Notebook bindings (covariances/*_wrapper_cov.cpp) first copy every
//   argument into an owning Armadillo container
//   (covariances/notebook_bindings_cov.hpp).
//
// Both routes hand a borrowed span to these helpers, so one rule serves
// both and the two routes cannot drift apart.
//
// Every helper calls fail_interactive at the first invalid value
// (interactive_failure.hpp: a project module logs and exits, the pip
// module raises ValueError). context, or name, says which function or
// dimension failed.
//
// The callers check rank and size first. require_angle_edges_cov and
// require_raw_mask_cov also rely on the callers' NaN and infinity scan
// (vector_cov on both routes); require_scale_edges_cov and
// require_finite_shift_cov test finiteness themselves.
// ---------------------------------------------------------------------------

// Gauss-Legendre sizes that the C kernels accept: GSL stores the rules
// through 1024 nodes and generates 2048-8192 when the descriptor is
// allocated. 64 serves low-level tests; the others form the public
// accuracy ladder.
inline void require_quadrature_cov(
    const int nquad,    // quadrature node count
    const std::string_view context // diagnostic context for invalid input
  )
{
  if (64 != nquad && 96 != nquad && 128 != nquad && 256 != nquad &&
      512 != nquad && 1024 != nquad && 2048 != nquad &&
      4096 != nquad && 8192 != nquad) {
    fail_interactive("{}: unsupported quadrature rule", context);
  }
}

// Angular-bin edges in radians: at least two, the first >= 0 and the
// last <= pi (the separations possible on the sphere), strictly
// increasing so that every bin has positive width.
inline void require_angle_edges_cov(
    const std::span<const double> edges // angular-bin boundaries [radians]
  )
{
  const std::size_t count = edges.size();
  if (count < 2 || edges[0] < 0.0 || edges[count-1] > M_PI) {
    fail_interactive("angles_cov: need at least two angle edges inside [0,pi]");
  }
  for (std::size_t edge=1; edge<count; edge++) {
    if (edges[edge] <= edges[edge-1]) {
      fail_interactive("angles_cov: angle edges must increase strictly");
    }
  }
}

// Scale-factor edges of the radial Gauss-Legendre panels: at least two
// nodes, finite, inside (0,1), strictly increasing, and the first one
// at or above a_min, the earliest scale factor of the core tables.
// Each pair of neighbors is one panel of positive width between the far
// boundary and the observer at a = 1.
inline void require_scale_edges_cov(
    const std::span<const double> edges, // radial-panel scale-factor boundaries
    const double a_min,                  // earliest scale factor in core tables
    const std::string_view context       // diagnostic context for invalid input
  )
{
  const std::size_t count = edges.size();
  if (count < 2) {
    fail_interactive("{}: a_edges needs at least two nodes", context);
  }
  for (std::size_t edge=0; edge<count; edge++) {
    if (!std::isfinite(edges[edge]) || edges[edge] <= 0.0 ||
        edges[edge] >= 1.0 || (0 == edge && edges[edge] < a_min) ||
        (edge > 0 && edges[edge] <= edges[edge-1])) {
      fail_interactive(
          "{}: a_edges must increase strictly, be finite, start at a >= {} "
          "(the core tables start there) and stay below 1", context, a_min);
    }
  }
}

// Base-10 log wavenumbers before a common shift: every shifted value
// log10k + shift must be finite. Two finite addends can still overflow
// to infinity, so the sum itself is tested.
inline void require_finite_shift_cov(
    const std::span<const double> logk, // base-10 log wavenumber nodes
    const double shift,                 // additive shift in log10 wavenumber
    const std::string_view context      // diagnostic context for invalid input
  )
{
  for (std::size_t entry=0; entry<logk.size(); entry++) {
    if (!std::isfinite(logk[entry] + shift)) {
      fail_interactive("{}: shifted log wavenumbers must be finite", context);
    }
  }
}

// Raw angular power spectrum of the survey mask, mask_cl[ell] for
// ell = 0..count-1, and the footprint area in steradians.
//
// - The area lies in (0, 4 pi], at most the full sky.
// - Every C_ell is nonnegative, as a power spectrum must be.
// - The monopole is the raw one, C_0 = area^2/(4 pi), to a relative
//   1e-8 for rounding. A normalized spectrum, or one computed for
//   another area, fails this test.
//
// The negated test !(monopole > 0 && ...) also fails for a NaN ratio,
// and the monopole > 0 term rejects an area so small that area^2
// underflows to zero.
inline void require_raw_mask_cov(
    const std::span<const double> mask, // raw survey-mask angular power spectrum
    const double area                  // survey solid angle [sr]
  )
{
  const std::size_t count = mask.size();
  if (0 == count ||
      !std::isfinite(area) ||
      area <= 0.0 ||
      area > 4.0*M_PI) {
    fail_interactive("raw_mask_cov: area_sr must lie in (0,4*pi]");
  }
  for (std::size_t ell=0; ell<count; ell++) {
    if (mask[ell] < 0.0) {
      fail_interactive("raw_mask_cov: mask_cl must be nonnegative");
    }
  }
  const double monopole = area*area/(4.0*M_PI);
  if (!(monopole > 0.0 && std::fabs(mask[0]/monopole-1.0) <= 1.e-8)) {
    fail_interactive("raw_mask_cov: raw mask C0 must equal area_sr^2/(4*pi)");
  }
}

// Uniform log-k mode coordinates are common to every pair sharing a
// separation. Validate the original grid before constructing those views.
inline std::vector < double> ratio_mode_logs_cov(
    const std::span<const double> modes, const std::string_view caller)
{
  const std::size_t nk = modes.size();
  std::vector < double> mode_log10k(nk);
  for (std::size_t mode = 0; mode < nk; mode++) {
    if (!std::isfinite(modes[mode]) || modes[mode] <= 0.0) {
      throw std::invalid_argument(std::string(caller) +
          ": physical wavenumbers must be finite and positive");
    }
    mode_log10k[mode] = std::log10(modes[mode]);
  }
  // Check the actual repeated K,Q values and the logarithmic axis before
  // interpreting pair j-i as a shared ratio. A rectangular or permuted
  // array may have the same size as the triangle but different physics.
  const double step = nk > 1 ? (mode_log10k[nk-1]-mode_log10k[0])/(nk-1) : 0.0;
  for (std::size_t mode = 1; mode < nk; mode++) {
    const double interval = mode_log10k[mode]-mode_log10k[mode-1];
    const double scale = std::fmax(1.0, std::fmax(std::fabs(mode_log10k[mode]),
                                               std::fabs(mode_log10k[mode-1])));
    const double tolerance = 1.e-12*std::fabs(step)
                            +8.0*std::numeric_limits < double>::epsilon()*scale;
    if (!(interval > 0.0) || std::fabs(interval-step) > tolerance) {
      throw std::invalid_argument(std::string(caller) +
          ": K,Q modes must increase uniformly in log k");
    }
  }

  return mode_log10k;
}

// Check canonical separations against one physical shell's mode axis.
inline void validate_ratio_modes_cov(
    const std::span<const double> modes,
    const std::span<const double> ratios,
    const std::string_view caller)
{
  if (modes.size() != ratios.size()) {
    throw std::invalid_argument(std::string(caller) +
        ": ratio and mode dimensions disagree");
  }
  for (std::size_t mode = 0; mode < modes.size(); mode++) {
    const double ratio = ratios[mode];
    const double expected = modes[mode]/modes[0];
    if (!(modes[mode] > 0.0) || !std::isfinite(expected) || !(ratio >= 1.0)
        || (mode == 0 && ratio != 1.0)
        || (mode > 0 && ratio <= ratios[mode-1])
        || std::fabs(ratio/expected-1.0) > 1.e-11) {
      throw std::invalid_argument(std::string(caller) +
          ": canonical ratios disagree with the uniform log grid");
    }
  }
}

// Convert a NumPy or Armadillo count, or a product of counts formed in
// 64 bits, into the int that the C routines take. A value above INT_MAX
// would wrap to a wrong (often negative) size, so it is refused.
inline int checked_count_cov(
    const std::uint64_t count, // count to narrow to a C int
    const std::string_view name // input name used in validation errors
  )
{
  if (count > INT_MAX) {
    fail_interactive("{}: dimension exceeds int range", name);
  }
  return static_cast<int>(count);
}
}
#endif
