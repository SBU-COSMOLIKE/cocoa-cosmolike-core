#include "../interactive_failure.hpp"
#include <string_view>
#include "physics_grid_3pcf.h"
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
#include <algorithm>
#include <cfloat>
#endif
#include <climits>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include <spdlog/spdlog.h>
#include "physics_wrapper.hpp"

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// physics_wrapper.cpp: the notebook route to the 3PCF physics model.
// The notebook adapter receives private Armadillo arrays. Armadillo is
// column-major: it stores each column contiguously, so the first (row)
// index runs fastest in memory. The C model reads row-major tables,
// where the last index runs fastest.
//
// The loops here copy between those layouts; they neither evaluate a
// physical kernel nor choose an integration rule. physics_3pcf.h and
// physics_grid_3pcf.h hold the physics these calls reach, and
// physics_wrapper.hpp defines the terms IA, TATT, NLA and DMO.
// ---------------------------------------------------------------------------


// Build the immutable C model with physics_try_create_3pcf
// (physics_3pcf.h). The C model copies every table it keeps, so the
// caller may change or free the input arrays afterwards.
//
// physics_try_create_3pcf returns a message, instead of stopping, for
// these input errors:
//   - Omega_m(z) does not cover [0, zmax];
//   - a source bin whose n(z), sampled NLA kernel or shape kernel
//     integrates to zero.
// Before it returns, it frees its scratch arrays and passes the partly
// built model to physics_destroy_3pcf, which frees every table already
// allocated (the others are still NULL). The owner hands the message
// to fail_interactive:
//   - the pip module raises ValueError; model still holds nullptr, so
//     nothing is left to free;
//   - a survey build logs the message and exits.
// For every other invalid input physics_try_create_3pcf itself stops
// the process (log_fatal and exit) in both builds; the pip adapters
// check most of those inputs before this call.
physics_owner_3pcf::physics_owner_3pcf(
  const physics_input_3pcf& input  // validated arrays and scalars copied into
  // this owner
)
  : model(nullptr, physics_destroy_3pcf)
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  , nbin_(input.nbin), has_feedback_(nullptr != input.feedback)
#endif
{
  physics_model_3pcf* prepared = nullptr;
  if (const char* error = physics_try_create_3pcf(&input, &prepared)) {
    fail_interactive("physics_owner_3pcf: {}", error);
  }
  model.reset(prepared);
}


// Expose the borrowed C pointer; the owner must outlive every reader.
const physics_model_3pcf* physics_owner_3pcf::get() const
{
  return this->model.get();
}



#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
// ---------------------------------------------------------------------------
// Pip-only checks. CMake defines COSMOLIKE_STANDALONE_EXCEPTIONS for the
// pip module alone, so only that build compiles the helpers between
// here and the matching #endif. Each refuses a request through
// fail_interactive (a Python ValueError) before a C call could stop
// the process for the same input. A survey build keeps the C checks.
//
// Domain checks. read_log_table (physics_grid_3pcf.c) reads the
// supplied matter B and the feedback tables. With clamp = 0 it stops
// the process for a query outside the declared table domain.
// physics_point_domain_error_3pcf and physics_los_domain_error_3pcf
// (physics_3pcf.c) apply the same test first and return its message:
//   - table_kind 0 is the supplied B, 1 the feedback B ratio and 2 the
//     feedback P ratio;
//   - a B query must form a valid triangle; its sides map to the
//     sorted coordinates (z, ln k, ln u, v) of physics_3pcf.h, with k
//     the middle side; a P query uses (z, ln k);
//   - every coordinate must be finite and lie between the first and
//     the last node, widened by 64 DBL_EPSILON max(1, |x|) for rounding;
//   - a clamped table (clamp = 1) or an absent feedback table returns
//     NULL at once, without a loop.
// physics_los_domain_error_3pcf repeats the point test at every
// line-of-sight node, at the node's z with k_i = ell_i/chi, for the
// tables that the requested component reads: the residual IA
// (component 2) reads no B table, and feedback enters only at a
// nonzero amplitude.
//
// An unclamped table therefore need not cover the model. Construction
// accepts, for example, a B table that ends below zmax. Every query
// inside the table is served; only a query that leaves it is refused.
// ---------------------------------------------------------------------------
// The shared feedback amplitude must be finite, and a nonzero value
// needs the paired response tables in this model.
void physics_owner_3pcf::validate_feedback(const double amplitude) const
{
  static constexpr std::string_view fname = "validate_feedback";
  if (!std::isfinite(amplitude) || (!has_feedback_ && 0.0 != amplitude)) {
    fail_interactive("{}: 3pcf feedback_amplitude must be finite; nonzero "
      "amplitudes require paired feedback response tables", fname);
  }
}

// A projection request needs a valid feedback amplitude and every
// source bin in [0, nbin).
void physics_owner_3pcf::validate_projection(
    const std::span<const int> bins, // source-bin labels, borrowed
    const physics_ia_3pcf& parameters // IA and feedback parameters
  ) const
{
  static constexpr std::string_view fname = "validate_projection";
  validate_feedback(parameters.feedback_amplitude);
  for (size_t i=0; i<bins.size(); i++) {
    if (bins[i] < 0 || bins[i] >= nbin_) {
      fail_interactive(
          "{}: 3pcf projection source bin {} must be in [0, {})", fname,
        bins[i], nbin_);
    }
  }
}

// The single-pair and many-pair notebook paths share the same C kernel.
// Check every pair before starting the first line-of-sight integral:
//   - the bins and the amplitude (validate_projection);
//   - a2 = bta = ct = 0 (no TATT loops) and fb = 0 (fb scales only
//     the bispectrum);
//   - 0 < nell <= INT_MAX, and nlos min(nell, 256) <= INT_MAX, the
//     workspace limit of physics_nla_power_batch_3pcf;
//   - every ell positive and finite;
//   - the feedback P table at k = ell/chi on every line-of-sight node
//     (physics_los_domain_error_3pcf, mode 1).
void physics_owner_3pcf::validate_nla_power(
    const std::span<const double> ell, // multipoles of the C_ell
    const std::span<const int> bins, // source bins of the pair
    const physics_ia_3pcf& parameters // NLA and feedback parameters
  ) const
{
  static constexpr std::string_view fname = "validate_nla_power";
  validate_projection(bins, parameters);
  const size_t nell = ell.size();
  if (0.0 != parameters.a2 || 0.0 != parameters.bta ||
      0.0 != parameters.ct || 0.0 != parameters.fb) {
    fail_interactive(
        "{}: 3pcf NLA power needs zero TATT and legacy fb parameters", fname);
  }
  if (0 == nell || nell > INT_MAX || bins.empty() ||
      static_cast<size_t>(physics_radial_count_3pcf(get()))*
          std::min<size_t>(nell, 256) > INT_MAX) {
    fail_interactive(
        "{}: 3pcf NLA power needs nonempty, representable tables", fname);
  }
  for (size_t i=0; i<nell; ++i) {
    if (!std::isfinite(ell[i]) || ell[i] <= 0.0) {
      fail_interactive("{}: 3pcf NLA power needs positive finite ell", fname);
    }
  }
  if (const char* error = physics_los_domain_error_3pcf(
        get(), 1, static_cast<int>(nell), ell.data(), 0, 1,
        parameters.feedback_amplitude)) {
    fail_interactive("validate_nla_power: {}", error);
  }
}

// Refuse an axis with fewer than two finite nodes, or one that does not
// strictly increase.
static void increasing_axis(const arma::Col<double>& axis, // nodes
  // axis label for the message
  const std::string_view name)
{
  static constexpr std::string_view fname = "increasing_axis";
  if (axis.n_elem < 2 || !axis.is_finite()) {
    fail_interactive(
        "{}: 3pcf {} axis needs at least two finite nodes", fname, name);
  }
  for (arma::uword i=1; i<axis.n_elem; i++) {
    if (axis(i) <= axis(i-1)) {
      fail_interactive("{}: 3pcf {} axis must strictly increase", fname, name);
    }
  }
}

// Refuse an axis that is not piecewise uniform with at most maximum
// segments. A segment ends where the spacing changes by more than
// 1e-9 of the current spacing, the rule of detect_uniform_segments
// (basics.c), which stops the process for too many segments. The C
// model allows ten segments for z, source_z and Omega_m(z), and one
// for ln k.
//
// Parameters:
//   axis    - nodes; must strictly increase
//   maximum - largest permitted number of uniform segments
//   name    - axis label for the messages
static void uniform_segments(const arma::Col<double>& axis,
  const int maximum, const std::string_view name)
{
  static constexpr std::string_view fname = "uniform_segments";
  increasing_axis(axis, name);
  double step = axis(1) - axis(0);
  int count = 1;
  for (arma::uword i=1; i<axis.n_elem; i++) {
    const double delta = axis(i) - axis(i-1);
    if (!std::isfinite(delta)) {
      fail_interactive(
          "{}: 3pcf {} axis has unrepresentable spacing", fname, name);
    }
    if (std::fabs(delta - step) > 1.0e-9*std::fabs(step)) {
      step = delta;
      ++count;
    }
  }
  if (count > maximum) {
    fail_interactive(
        "{}: 3pcf {} axis permits at most {} uniform segments", fname,
      name, maximum);
  }
}

// Check one supplied B or feedback table with the rules that
// baseline_create_3pcf and feedback_create_3pcf enforce by stopping
// the process:
//   - boost >= 1 and clamp 0 or 1;
//   - each axis strictly increasing, with at least four nodes, uniform
//     within 64 DBL_EPSILON max(1, |first|, |last|);
//   - each dense axis of boost (n - 1) + 1 nodes, and the product of
//     those dense counts, within INT_MAX;
//   - z >= 0, ln u <= 0 and v in [0, 1], the sorted-triangle ranges.
//
// Parameters:
//   table_name    - "baseline" or "feedback", the axis label in messages
//   z, logk, logu - redshift, ln k and ln u axes
//   v             - shape axis (largest - middle)/smallest
//   boost, clamp  - the table's dense factor and boundary policy
static void validate_log_table(
  const std::string_view table_name,
  const arma::Col<double>& z,
  const arma::Col<double>& logk, const arma::Col<double>& logu,
  const arma::Col<double>& v, const int boost, const int clamp)
{
  static constexpr std::string_view fname = "validate_log_table";
  if (boost < 1 || (0 != clamp && 1 != clamp)) {
    fail_interactive(
        "{}: 3pcf baseline and feedback need boost >= 1 and clamp 0 or 1",
            fname);
  }
  const arma::Col<double>* axes[] = {&z, &logk, &logu, &v};
  size_t dense_size = 1;
  for (const arma::Col<double>* axis : axes) {
    increasing_axis(*axis, table_name);
    if (axis->n_elem < 4 || axis->n_elem - 1 >
        static_cast<size_t>((INT_MAX - 1)/boost)) {
      fail_interactive("{}: 3pcf baseline/feedback axis needs four nodes and a "
        "representable dense size", fname);
    }
    const double low = axis->front();
    const double high = axis->back();
    const double step = (high - low)/(axis->n_elem - 1);
    const double tolerance = 64.0*DBL_EPSILON*
      std::max(1.0, std::max(std::fabs(low), std::fabs(high)));
    const size_t dense_count = boost*(axis->n_elem - 1) + 1;
    if (!(std::isfinite(step) && step > 0.0
          && std::isfinite((dense_count - 1)/(high - low))
          && dense_count <= INT_MAX/dense_size)) {
      fail_interactive(
          "{}: 3pcf baseline/feedback grid spacing or dense size is invalid",
              fname);
    }
    dense_size *= dense_count;
    for (arma::uword i=0; i<axis->n_elem; i++) {
      if (!(std::fabs((*axis)(i) - (low + i*step)) <= tolerance)) {
        fail_interactive(
            "{}: 3pcf baseline/feedback axes must be uniform", fname);
      }
    }
  }
  if (!(z.front() >= 0.0 && logu.back() <= 0.0
        && v.front() >= 0.0 && v.back() <= 1.0)) {
    fail_interactive("{}: 3pcf baseline/feedback axes need z >= 0, logu <= 0, "
      "and v in [0,1]", fname);
  }
}

// Refuse sides that do not form a finite triangle; the rule and its
// 32 DBL_EPSILON slack belong to physics_triangle_error_3pcf.
static void validate_triangle(
    const double first, // first side, h/Mpc or a multipole
    const double second, // second side, same units
    const double third // third side, same units
  )
{
  static constexpr std::string_view fname = "validate_triangle";
  if (const char* error = physics_triangle_error_3pcf(first, second, third)) {
    fail_interactive(
        "{}: 3pcf sides must form a finite triangle: {}", fname, error);
  }
}

// Refuse invalid grid settings with the one-setting message of
// physics_grid_settings_error_3pcf; the C grid constructor would stop
// the process for the same settings. The IA parameters matter because
// a component selector needs signed_baseline = 1, and a TATT residual
// adds the PUV tables to the size limits.
static void validate_grid_settings(
    const physics_grid_settings_3pcf& settings, // grid bounds and counts
    const physics_ia_3pcf& parameters // IA parameters of the grid
  )
{
  if (const char* error = physics_grid_settings_error_3pcf(
        &settings, &parameters)) {
    fail_interactive("validate_grid_settings: {}", error);
  }
}

// Pip route of the single-grid constructor: check the model, the three
// bins (validate_projection) and the settings, then call
// physics_grid_try_create_many_3pcf for one triplet.
//
// That C call refuses an out-of-domain grid before its OpenMP region.
// It visits every node of the sorted (r, u, v) baseline chart and,
// with residual_scaling and a TATT residual, the equilateral triangle
// of side p/3 at each perimeter node, and passes those sides to
// physics_los_domain_error_3pcf. On the first failure it frees its
// scratch and every grid of the batch and returns
// PHYSICS_GRID_DOMAIN_ERROR_3PCF, whose message is the text that
// read_log_table would print. Any status other than success goes to
// fail_interactive here.
//
// Parameters:
//   model      - owner of the physical model, kept alive by the caller
//   parameters - IA and feedback parameters of the grid
//   bins       - [3] ordered source bins, borrowed
//   settings   - grid bounds, node counts and cutoffs
//
// Returns:
//   the new grid; the calling physics_grid_owner_3pcf owns it
static physics_grid_3pcf* create_validated_grid(
  const std::shared_ptr<physics_owner_3pcf>& model,
  const physics_ia_3pcf& parameters, const int* bins,
  const physics_grid_settings_3pcf& settings)
{
  static constexpr std::string_view fname = "create_validated_grid";
  if (!model || !model->get() || !bins) {
    fail_interactive(
        "{}: 3pcf physics wrapper: invalid grid model or bins", fname);
  }
  model->validate_projection({bins, 3}, parameters);
  validate_grid_settings(settings, parameters);
  physics_grid_3pcf* grid = nullptr;
  const int status = physics_grid_try_create_many_3pcf(
    model->get(), &parameters, 1, bins, &settings, &grid, 0);
  if (status != PHYSICS_GRID_SUCCESS_3PCF) {
    fail_interactive("{}: {}", fname, physics_grid_status_message_3pcf(status));
  }
  return grid;
}
#endif

// Build the table of one ordered source triplet; maximum_order keeps
// settings.lmax for the multipole readers.
//   - pip: create_validated_grid checks the request, and the C batch
//     refuses an out-of-domain grid before any OpenMP work;
//     has_residual_ records whether a2, bta or ct is nonzero;
//   - survey: physics_grid_create_3pcf (physics_grid_3pcf.h) stops the
//     process for invalid settings or any failed status. A missing
//     model or bins pointer leaves grid empty, and the body then
//     refuses the call (fail_interactive).
physics_grid_owner_3pcf::physics_grid_owner_3pcf(
  const std::shared_ptr<physics_owner_3pcf>& model,  // retained during setup
  const physics_ia_3pcf& parameters,  // intrinsic-alignment and feedback
  // parameters
  const int* bins, // ordered source-bin labels for the requested correlation
  const physics_grid_settings_3pcf& settings  // grid bounds, sizes and cutoffs
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
) : grid(create_validated_grid(model, parameters, bins, settings),
    physics_grid_destroy_3pcf), maximum_order(settings.lmax),
  settings_(settings), has_residual_(0.0 != parameters.a2 ||
    0.0 != parameters.bta || 0.0 != parameters.ct)
#else
) : grid(model && model->get() && bins
      ? physics_grid_create_3pcf(model->get(), &parameters, bins, &settings)
      : nullptr,
      physics_grid_destroy_3pcf), maximum_order(settings.lmax)
#endif
{
  if (!this->grid) {
    fail_interactive("3pcf physics wrapper: invalid grid model or bins");
  }
  // All physical projections are complete at construction. The table
  // owns its values and remains valid even after the model is released.
}


// Adopt a table the batch factory already built; physics_wrapper.hpp
// explains why lmax travels alongside it.
physics_grid_owner_3pcf::physics_grid_owner_3pcf(
    physics_grid_3pcf* prepared, // table to adopt; this owner frees it
    const physics_grid_settings_3pcf& settings, // settings it was built with
    [[maybe_unused]] const physics_ia_3pcf& parameters // its IA parameters
  ) : grid(prepared, physics_grid_destroy_3pcf), maximum_order(settings.lmax)
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  , settings_(settings), has_residual_(0.0 != parameters.a2 ||
      0.0 != parameters.bta || 0.0 != parameters.ct)
#endif
{
}


// Borrow the completed grid while this owner remains alive.
const physics_grid_3pcf* physics_grid_owner_3pcf::get() const
{
  return this->grid.get();
}


// Return the largest Legendre degree stored by this grid.
int physics_grid_owner_3pcf::lmax() const
{
  return this->maximum_order;
}



#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
// Pip support checks for the prepared grid. The C grid reader stops the
// process for a coordinate outside an axis; these refuse it first.
//
// validate_coordinate refuses x outside [lower, upper] after the snap
// of physics_grid_snap_coordinate_3pcf, the rule the reader applies: a
// coordinate just outside an edge moves onto it when the gap is at most
//   - 64 DBL_EPSILON (1 + |edge|) on the production charts;
//   - 1e-5 + 1e-8 |edge|, the fastnc tolerance, in reference mode.
//
// Parameters:
//   x            - query coordinate on one table axis
//   lower, upper - first and last node of that axis
//   reference    - true for the reference charts (reference_mode = 1)
static void validate_coordinate(const double x, const double lower,
  const double upper, const bool reference)
{
  static constexpr std::string_view fname = "validate_coordinate";
  double snapped;
  if (!physics_grid_snap_coordinate_3pcf(x, lower, upper, reference,
      &snapped)) {
    fail_interactive(
        "{}: 3pcf query lies outside prepared grid support", fname);
  }
}

// Check x against the first and last node of one prepared axis, read
// with physics_grid_axis_3pcf.
//
// Parameters:
//   grid      - prepared grid, borrowed
//   axis      - PHYSICS_GRID_AXIS_*_3PCF code (physics_grid_3pcf.h)
//   x         - query coordinate on that axis
//   reference - true for the reference charts (reference_mode = 1)
static void validate_axis_coordinate(const physics_grid_3pcf* grid,
  int axis, double x, bool reference)
{
  int count;
  const double* values;
  physics_grid_axis_3pcf(grid, axis, &count, &values);
  validate_coordinate(x, values[0], values[count-1], reference);
}

// Pip check before a b_L read, with the limits that the C multipole
// reader enforces by stopping the process:
//   - the table holds b_L (prepare_multipoles = 1);
//   - ell is nonempty and nell^2 <= INT_MAX/4, the weight count of the
//     C query;
//   - every ell positive and finite;
//   - the two-leg magnitude ELL = sqrt(ell1^2 + ell2^2) at its two
//     extremes, sqrt(2) min ell and sqrt(2) max ell, lies on the
//     log ELL axis;
//   - the smallest opening angle PSI = atan2(min ell, max ell) lies on
//     the PSI axis, which ends at pi/4. That axis stores log PSI.
//     Outside reference mode with psi_scale > 0, the production chart
//     adds PSI/scale, so the check adds it to the coordinate and to
//     both bounds.
void physics_grid_owner_3pcf::validate_multipole_support(
    const std::span<const double> ell) const
{
  static constexpr std::string_view fname = "validate_multipole_support";
  const size_t count = ell.size();
  if (!settings_.prepare_multipoles) {
    fail_interactive(
        "{}: 3pcf grid omitted b_L; set prepare_multipoles=1", fname);
  }
  if (!count || count > INT_MAX/count/4) {
    fail_interactive(
        "{}: 3pcf multipole query weight count exceeds INT_MAX", fname);
  }
  for (size_t i=0; i<count; i++) {
    if (!std::isfinite(ell[i]) || ell[i] <= 0.0) {
      fail_interactive(
          "{}: 3pcf multipole query ell must be positive and finite", fname);
    }
  }
  const auto bounds = std::minmax_element(ell.begin(), ell.end());
  const double minimum = *bounds.first;
  const double maximum = *bounds.second;
  const bool reference = 0 != settings_.reference_mode;
  validate_axis_coordinate(get(), PHYSICS_GRID_AXIS_LOG_ELL_3PCF,
    std::log(std::hypot(minimum, minimum)),
    reference);
  validate_axis_coordinate(get(), PHYSICS_GRID_AXIS_LOG_ELL_3PCF,
    std::log(std::hypot(maximum, maximum)),
    reference);

  int npsi;
  const double* log_psi;
  physics_grid_axis_3pcf(get(), PHYSICS_GRID_AXIS_LOG_SMALL_PSI_3PCF,
    &npsi, &log_psi);
  const double psi = std::atan2(minimum, maximum);
  double coordinate = std::log(psi);
  double lower = log_psi[0];
  double upper = log_psi[npsi-1];
  if (!reference && settings_.psi_scale > 0.0) {
    // The exposed axis is log(PSI); its interpolation chart adds PSI/scale.
    const double scale = settings_.psi_scale;
    coordinate += psi/scale;
    lower += std::atan2(settings_.ell_min, settings_.ell_max)/scale;
    upper += M_PI_4/scale;
  }
  validate_coordinate(coordinate, lower, upper, reference);
}

// Pip check before one projected-bispectrum read from the table: a
// valid triangle, a component in [0, 2], and coordinates on the axes
// that component reads.
//   - components 0 and 1 read the sorted chart: ln r (middle side) and
//     ln u (smallest/middle);
//   - components 0 and 2 read the residual chart when the model has a
//     TATT residual: ln p (perimeter), and u = ell1/p and v = ell2/p in
//     [physics_grid_shape_min_3pcf, 1/2].
//
// Parameters:
//   first, second, third - ordered Fourier sides ell1, ell2, ell3
//   component            - total=0, NLA baseline=1, residual IA=2
void physics_grid_owner_3pcf::validate_triangle_support(
  const double first, const double second, const double third,
  const int component) const
{
  static constexpr std::string_view fname = "validate_triangle_support";
  validate_triangle(first, second, third);
  if (component < 0 || component > 2) {
    fail_interactive(
        "{}: 3pcf projected-grid component must be 0, 1 or 2", fname);
  }
  const bool reference = 0 != settings_.reference_mode;
  const double smallest = std::min(first, std::min(second, third));
  const double middle = std::max(std::min(first, second),
    std::min(std::max(first, second), third));
  if (2 != component) {
    validate_axis_coordinate(get(), PHYSICS_GRID_AXIS_LOG_R_3PCF,
    std::log(middle), reference);
    validate_axis_coordinate(get(), PHYSICS_GRID_AXIS_LOG_U_3PCF,
    std::log(smallest/middle), reference);
  }
  if (1 != component && has_residual_) {
    const double perimeter = first+second+third;
    const double minimum = physics_grid_shape_min_3pcf(&settings_);
    validate_axis_coordinate(get(), PHYSICS_GRID_AXIS_LOG_P_3PCF,
    std::log(perimeter), reference);
    validate_coordinate(first/perimeter, minimum, 0.5, reference);
    validate_coordinate(second/perimeter, minimum, 0.5, reference);
  }
}

// Pip check of a full-aperture request before the quadrature runs:
//   - positive finite ell, dell, dphi and radii; phi in [0, 2 pi];
//     increasing ell and phi; dphi summing to 2 pi within 1e-10;
//   - sizes that keep the C counts within INT_MAX and SIZE_MAX;
//   - every quadrature triangle (ell1, ell2, phi) inside the support,
//     with the closing side ell3 = hypot(ell1 + ell2 cos phi,
//     ell2 sin phi). With a grid, validate_triangle_support checks it
//     (component 0); without one, the triangle rule and
//     physics_los_domain_error_3pcf check it on the model.
// A zero ell3, and equal legs at phi = pi, are skipped: the C
// quadrature gives those points zero weight and reads no bispectrum.
//
// Parameters:
//   ell, dell          - Fourier quadrature nodes and weights
//   phi, dphi          - angle nodes and weights, radians
//   filters            - [nfilter,3] aperture radii, radians
//   grid               - prepared table, or nullptr for the direct route
//   model              - physical model of the direct route
//   feedback_amplitude - shared log-response amplitude (direct route)
static void validate_aperture(const arma::Col<double>& ell,
  const arma::Col<double>& dell, const arma::Col<double>& phi,
  const arma::Col<double>& dphi, const arma::Mat<double>& filters,
  const physics_grid_owner_3pcf* grid,
  const physics_model_3pcf* model,
  const double feedback_amplitude)
{
  static constexpr std::string_view fname = "validate_aperture";
  if (!(ell.is_finite() && ell.min() > 0.0 && dell.is_finite()
        && dell.min() > 0.0 && phi.is_finite() && phi.min() >= 0.0
        && phi.max() <= 2.0*M_PI && dphi.is_finite() && dphi.min() > 0.0
        && filters.is_finite() && filters.min() > 0.0
        && filters.n_rows <= INT_MAX/2/ell.n_elem)) {
    fail_interactive(
        "{}: 3pcf full aperture needs positive finite ell, weights "
      "and radii and phi in [0,2pi]", fname);
  }
  if (ell.n_elem > 1) {
    increasing_axis(ell, "full-aperture ell");
  }
  if (phi.n_elem > 1) {
    increasing_axis(phi, "full-aperture phi");
  }
  double angle_norm = 0.0;
  for (const double weight : dphi) {
    angle_norm += weight;
  }
  if (std::fabs(angle_norm-2.0*M_PI) >= 1.0e-10) {
    fail_interactive(
        "{}: 3pcf full-aperture angular weights must sum to 2pi", fname);
  }
  if (ell.n_elem > SIZE_MAX/ell.n_elem/phi.n_elem) {
    fail_interactive("{}: 3pcf aperture triangle count overflows", fname);
  }
  for (arma::uword first=0; first<ell.n_elem; first++) {
    for (arma::uword second=0; second<ell.n_elem; second++) {
      for (const double angle : phi) {
        const double third = std::hypot(ell(first)+ell(second)*std::cos(angle),
          ell(second)*std::sin(angle));
        if (0.0 == third || (first == second &&
            std::fabs(angle-M_PI) <= 4.0*DBL_EPSILON*M_PI)) {
          continue;
        }
        if (grid) {
          grid->validate_triangle_support(ell(first), ell(second), third, 0);
        } else {
          const double triangle[] = {ell(first), ell(second), third};
          validate_triangle(triangle[0], triangle[1], triangle[2]);
          if (const char* error = physics_los_domain_error_3pcf(
                model, 0, 3, triangle, 0, 0, feedback_amplitude)) {
            fail_interactive("validate_aperture: {}", error);
          }
        }
      }
    }
  }
}
#endif

// ---------------------------------------------------------------------------
// Notebook model factory. It validates the Armadillo tables, repacks
// the two matrices into row-major C storage, and hands the pointers to
// physics_owner_3pcf, whose physics_try_create_3pcf call copies every
// physical value into an immutable model. physics_3pcf.h defines the
// table contract and the units: k in h/Mpc, chi in Mpc/h, P in
// (Mpc/h)^3, a redshift grid that includes zero.
//
// Both builds check the shapes below. The pip build also repeats the
// C constructor's value rules (grids, positivity, sizes, and the B and
// feedback tables through validate_log_table), so a bad input raises
// ValueError there instead of stopping the process inside C.
//
// Parameters:
//   documented argument by argument in physics_wrapper.hpp
//
// Returns:
//   shared owner of the C model; Python keeps it alive
// ---------------------------------------------------------------------------
std::shared_ptr<physics_owner_3pcf> physics_model_cpp_3pcf(
  const arma::Col<double>& k, // wavenumbers in h/Mpc
  const arma::Col<double>& p_linear0, // linear P(k,0), in (Mpc/h)^3
  const arma::Col<double>& z, // redshift coordinates of the supplied values
  const arma::Mat<double>& p_nonlinear, // nonlinear P [z,k], in (Mpc/h)^3
  const arma::Col<double>& chi, // comoving distances at each z, in Mpc/h
  const arma::Col<double>& dz_dchi, // background Jacobian at each z, in h/Mpc
  const arma::Col<double>& growth, // linear growth D(z), normalized to D(0)=1
  const arma::Mat<double>& sources, // densities per z [bin,source node]
  const double omega_m, // matter density parameter today
  const double omega_de, // compatibility scalar; never read (the
                         // supplied flat background owns the expansion)
  const double w0, // compatibility scalar; never read
  const double wa, // compatibility scalar; never read
  const double ns, // compatibility scalar; never read
  const double sigma8, // compatibility scalar; does not rescale power
  const double los_zmin, // lower redshift end of the line of sight
  const int nlos, // Gauss-Legendre order of the line-of-sight integral
  const int kernel_nz, // number of radial-kernel preparation nodes
  const bool source_readers, // retain cubic source reads for comparisons
  const int table_boost, // dense intervals; zero uses the default
  const arma::Col<double>& source_z, // optional source redshift axis
  const physics_feedback_tables_cpp_3pcf* feedback, // hydro/DMO responses
  const arma::Col<double>* pixel_window, // optional W(ell) samples
  const physics_baseline_table_cpp_3pcf* baseline, // required matter B table
  const arma::Col<double>* omega_m_z, // required matter fraction on z
  const physics_variance_tables_cpp_3pcf* variance, // validated; never read
  const arma::Col<double>* omega_m_redshift // optional fraction axis
)
{
  static constexpr std::string_view fname = "physics_model_cpp_3pcf";
  const arma::uword nsource = source_z.n_elem ? source_z.n_elem : z.n_elem;

  // One chained size check: cubic preparation needs at least four k
  // nodes, four z nodes and four source-coordinate nodes; the line of
  // sight needs a rule of order at least two; at least one source bin
  // must exist; every count must fit the C int fields of
  // physics_input_3pcf.
  if (!(4 <= k.n_elem && INT_MAX >= k.n_elem
        && 4 <= z.n_elem && INT_MAX >= z.n_elem
        && 0 < sources.n_rows && INT_MAX >= sources.n_rows
        && 2 <= nlos
        && 4 <= nsource && INT_MAX >= nsource)) {
    fail_interactive(
        "{}: 3pcf physics wrapper: invalid model dimensions", fname);
  }

  // Cross-table shapes of physics_input_3pcf (physics_3pcf.h), in one
  // chained check:
  //   p_linear0 [nk], p_nonlinear [nz,nk];
  //   chi, dz_dchi and growth [nz];
  //   sources [nbin,nsource], one density per source-coordinate node.
  if (!(p_linear0.n_elem == k.n_elem
        && p_nonlinear.n_rows == z.n_elem && p_nonlinear.n_cols == k.n_elem
        && chi.n_elem == z.n_elem && dz_dchi.n_elem == z.n_elem
        && growth.n_elem == z.n_elem && sources.n_cols == nsource)) {
    fail_interactive(
        "{}: 3pcf physics wrapper: model table shapes disagree", fname);
  }

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  const double zmax = z.back();
  const arma::Col<double>& source_axis = source_z.n_elem ? source_z : z;
  const auto positive = [](const auto& values) {
    return values.is_finite() && values.min() > 0.0;
  };
  if (0.0 != z.front() || 0.0 != chi.front()) {
    fail_interactive("{}: 3pcf background z and chi must start at zero", fname);
  }
  uniform_segments(z, 10, "z");
  increasing_axis(chi, "chi");
  uniform_segments(source_axis, 10, "source_z");
  if (source_axis.front() < 0.0 || source_axis.back() > zmax) {
    fail_interactive("{}: 3pcf source_z must lie in [0,zmax]", fname);
  }
  if (!positive(k)) {
    fail_interactive("{}: 3pcf k must be finite and positive", fname);
  }
  uniform_segments(arma::log(k), 1, "log k");
  if (!(kernel_nz >= 4 && table_boost >= 0
        && los_zmin > 0.0 && los_zmin < zmax
        && std::fabs(growth.front()-1.0) <= 1.0e-10
        && std::isfinite(omega_m) && omega_m > 0.0
        && positive(growth) && positive(dz_dchi)
        && positive(p_linear0) && positive(p_nonlinear))) {
    fail_interactive(
        "{}: 3pcf model requires kernel_nz >= 4, table_boost >= 0, "
      "0 < los_zmin < zmax, growth(0)=1 and positive finite omega_m, "
      "growth, dz_dchi and power", fname);
  }
  if (!source_readers) {
    const int boost = 0 == table_boost ? 8 : table_boost;
    const size_t max_intervals = (INT_MAX-1)/boost;
    if (k.n_elem-1 > max_intervals || z.n_elem-1 > max_intervals ||
        (omega_m_redshift && omega_m_redshift->n_elem > max_intervals+1)) {
      fail_interactive(
          "{}: 3pcf table_boost produces a dense axis exceeding INT_MAX",
              fname);
    }
  }
  if (sources.n_rows > INT_MAX/nsource
      || sources.n_rows > INT_MAX/static_cast<size_t>(kernel_nz)
      || sources.n_rows > INT_MAX/static_cast<size_t>(nlos)
      || nlos > INT_MAX/8) {
    fail_interactive(
        "{}: 3pcf source or radial table exceeds INT_MAX elements", fname);
  }
  if (!sources.is_finite() || sources.min() < 0.0) {
    fail_interactive(
        "{}: 3pcf source densities must be finite and nonnegative", fname);
  }
  for (arma::uword bin=0; bin<sources.n_rows; bin++) {
    if (0.0 == source_axis.front() && 0.0 != sources(bin, 0)) {
      fail_interactive("{}: 3pcf source density must vanish at z=0", fname);
    }
    double integral = 0.0;
    for (arma::uword i=1; i<nsource; i++) {
      integral += 0.5*(source_axis(i)-source_axis(i-1))*
        (sources(bin,i)+sources(bin,i-1));
    }
    if (!std::isfinite(integral) || integral <= 0.0) {
      fail_interactive(
          "{}: 3pcf source bin {} needs a positive finite trapezoid integral",
              fname,
        bin);
    }
  }
#endif

  // Repack both matrices for C. Armadillo stores them column-major
  // (row index fastest); the C model reads row-major tables (last
  // index fastest), so each loop writes one row at a time.
  arma::Col<double> nonlinear(p_nonlinear.n_elem);
  arma::Col<double> source(sources.n_elem);

  // nonlinear[row*nk + column] lays P(z,k) out with k running fastest
  for (arma::uword row=0; row<p_nonlinear.n_rows; row++) {
    for (arma::uword column=0; column<p_nonlinear.n_cols; column++) {
      nonlinear[row*p_nonlinear.n_cols + column] = p_nonlinear(row, column);
    }
  }

  // source[row*nsource + column] puts the source coordinate fastest
  for (arma::uword row=0; row<sources.n_rows; row++) {
    for (arma::uword column=0; column<sources.n_cols; column++) {
      source[row*sources.n_cols + column] = sources(row, column);
    }
  }

  // Fill the C input struct: sizes and preparation controls first.
  physics_input_3pcf input = {};
  input.nk = static_cast<int>(k.n_elem);
  input.nz = static_cast<int>(z.n_elem);
  input.nbin = static_cast<int>(sources.n_rows);
  input.nlos = nlos;
  input.kernel_nz = kernel_nz;
  input.source_readers = source_readers ? 1 : 0;
  input.table_boost = table_boost;

  // Table pointers: the vectors as they arrive, the two matrices as
  // their row-major repacks above. physics_try_create_3pcf copies
  // every table before it returns.
  input.k = k.memptr();
  input.p_linear0 = p_linear0.memptr();
  input.z = z.memptr();
  input.p_nonlinear = nonlinear.memptr();
  input.chi = chi.memptr();
  input.dz_dchi = dz_dchi.memptr();
  input.growth = growth.memptr();
  input.sources = source.memptr();
  if (source_z.n_elem) {
    input.nsource = static_cast<int>(source_z.n_elem);
    input.source_z = source_z.memptr();
  }

  // Scalars. omega_m sets the lensing-kernel and IA amplitudes; the
  // five compatibility scalars travel along unread.
  input.los_zmin = los_zmin;
  input.omega_m = omega_m;
  input.omega_de = omega_de;
  input.w0 = w0;
  input.wa = wa;
  input.ns = ns;
  input.sigma8 = sigma8;

  // Compatibility smoothing snapshots (physics_wrapper.hpp): the four
  // arrays must share one anchor count of at least four. The adapter
  // validates them; the C model never reads them.
  if (nullptr != variance) {
    const arma::uword count = variance->z.n_elem;
    if (4 > count
        || INT_MAX < count
        || count != variance->rnl.n_elem
        || count != variance->neff.n_elem
        || count != variance->sigma8.n_elem) {
      fail_interactive("{}: 3pcf physics wrapper: variance arrays must have "
        "one common anchor count of at least four", fname);
    }
  }

  feedback_input_3pcf response = {};
  if (nullptr != feedback) {
    // The four axis counts must fit the C int fields before any size_t
    // arithmetic uses them.
    if (!(INT_MAX >= feedback->z.n_elem
          && INT_MAX >= feedback->logk.n_elem
          && INT_MAX >= feedback->logu.n_elem
          && INT_MAX >= feedback->v.n_elem)) {
      fail_interactive("{}: 3pcf physics wrapper: feedback axis sizes exceed C "
        "integer storage", fname);
    }

    const size_t nz = feedback->z.n_elem;
    const size_t nk = feedback->logk.n_elem;
    const size_t nu = feedback->logu.n_elem;
    const size_t nv = feedback->v.n_elem;

    // Feedback table checks, in one chained condition:
    //   - at least four nodes per axis, for cubic preparation;
    //   - division guards: no product of axis counts wraps SIZE_MAX;
    //   - each flattened table matches its axis product exactly.
    if (!(4 <= nz && 4 <= nk && 4 <= nu && 4 <= nv
          && nz <= SIZE_MAX/nk && nz*nk <= SIZE_MAX/nu
          && nz*nk*nu <= SIZE_MAX/nv
          && feedback->log_power.n_elem == nz*nk
          && feedback->log_bispectrum.n_elem == nz*nk*nu*nv)) {
      fail_interactive("{}: 3pcf physics wrapper: flattened paired feedback "
        "arrays disagree with their axes", fname);
    }

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
    validate_log_table("feedback", feedback->z, feedback->logk, feedback->logu,
      feedback->v, feedback->boost, feedback->clamp);
    if (!feedback->log_power.is_finite() ||
        !feedback->log_bispectrum.is_finite()) {
      fail_interactive("{}: 3pcf feedback tables must be finite", fname);
    }
#endif
    response.nz = static_cast<int>(nz);
    response.nk = static_cast<int>(nk);
    response.nu = static_cast<int>(nu);
    response.nv = static_cast<int>(nv);
    response.z = feedback->z.memptr();
    response.logk = feedback->logk.memptr();
    response.logu = feedback->logu.memptr();
    response.v = feedback->v.memptr();
    response.log_power = feedback->log_power.memptr();
    response.log_bispectrum = feedback->log_bispectrum.memptr();
    response.boost = feedback->boost;
    response.clamp = feedback->clamp;
    input.feedback = &response;
  }

  if (nullptr != pixel_window) {
    // The window reader interpolates linearly between integer
    // multipoles, so it needs at least two samples.
    if (!(2 <= pixel_window->n_elem
          && INT_MAX >= pixel_window->n_elem && pixel_window->is_finite())) {
      fail_interactive("{}: 3pcf physics wrapper: pixel window requires a "
        "finite vector with at least two samples", fname);
    }
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
    if (pixel_window->min() < 0.0) {
      fail_interactive("{}: 3pcf pixel window must be nonnegative", fname);
    }
#endif
    input.nwindow = static_cast<int>(pixel_window->n_elem);
    input.window = pixel_window->memptr();
  }

  // omega_m_z holds Omega_m(z) (physics_3pcf.h). It lives on the
  // background z grid unless omega_m_redshift supplies its own axis;
  // an axis that arrives without its fraction is refused.
  if (nullptr != omega_m_redshift && nullptr == omega_m_z) {
    fail_interactive("{}: omega_m_redshift requires omega_m_z", fname);
  }
  if (nullptr != omega_m_z) {
    const arma::uword count = omega_m_redshift
      ? omega_m_redshift->n_elem : z.n_elem;
    if (count != omega_m_z->n_elem || INT_MAX < count) {
      fail_interactive("{}: Omega_m(z) must match its redshift axis", fname);
    }
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
    const arma::Col<double>& axis = omega_m_redshift ? *omega_m_redshift : z;
    uniform_segments(axis, 10, "omega_m_redshift");
    if (!(count >= 4 && 0.0 == axis.front() && axis.back() >= z.back()
          && positive(*omega_m_z))) {
      fail_interactive("{}: 3pcf omega_m_z must be positive on at least four "
        "redshift nodes covering [0,zmax]", fname);
    }
#endif
    input.omega_m_z = omega_m_z->memptr();
    if (nullptr != omega_m_redshift) {
      input.nomega = static_cast<int>(count);
      input.omega_m_redshift = omega_m_redshift->memptr();
    }
  }

  // The supplied absolute matter bispectrum (physics_3pcf.h defines
  // both representations and their units) requires Omega_m(z), because
  // the C side reconstructs no background of its own. Its axis checks:
  //   - at least four nodes per axis, for natural cubic preparation;
  //   - the running product of the axis counts stays within INT_MAX
  //     at each step, so the flattened size fits the C int fields.
  baseline_input_3pcf supplied = {};
  bihalofit_input_3pcf fit_input = {};
  if (nullptr != baseline) {
    if (nullptr == omega_m_z) {
      fail_interactive(
        "{}: 3pcf: supplied B needs Omega_m(z)", fname);
    }

    // Axis checks, with the running product for the table-size check.
    const size_t counts[4] = {baseline->z.n_elem, baseline->logk.n_elem,
      baseline->logu.n_elem, baseline->v.n_elem};
    size_t size = 1;
    for (int axis=0; axis < 4; axis++) {
      if (4 > counts[axis] || INT_MAX < counts[axis]) {
        fail_interactive(
          "{}: 3pcf: B axes need four nodes", fname);
      }
      if (!baseline->fit_mode && counts[axis] > INT_MAX/size) {
        fail_interactive(
          "{}: 3pcf: B dimensions exceed C storage", fname);
      }
      if (!baseline->fit_mode) {
        size *= counts[axis];
      }
    }

    if (baseline->fit_mode) {
      const physics_bihalofit_cpp_3pcf& fit = baseline->fit;
      const arma::uword nfit = fit.fit_z.n_elem;
      const arma::uword ngrowth = fit.growth_z.n_elem;
      const arma::uword nlinear = fit.linear_logk.n_elem;
      if (source_readers || 4 > nfit || 4 > ngrowth || 2 > nlinear
          || INT_MAX < nfit || INT_MAX < ngrowth || INT_MAX < nlinear
          || ngrowth != fit.growth.n_elem || nfit != fit.radius.n_elem
          || nfit != fit.neff.n_elem || nfit != fit.sigma8.n_elem
          || nfit != fit.omega_m.n_elem
          || nlinear != fit.linear_logp.n_elem
          || !fit.fit_z.is_finite() || !fit.growth_z.is_finite()
          || !fit.growth.is_finite() || !fit.radius.is_finite()
          || !fit.neff.is_finite() || !fit.sigma8.is_finite()
          || !fit.omega_m.is_finite() || !fit.linear_logk.is_finite()
          || !fit.linear_logp.is_finite()
          || !std::isfinite(fit.low_slope)
          || !std::isfinite(fit.high_slope) || !std::isfinite(fit.ns)) {
        fail_interactive("{}: 3pcf fit curves or scalars are invalid", fname);
      }
      fit_input.nfit = static_cast<int>(nfit);
      fit_input.ngrowth = static_cast<int>(ngrowth);
      fit_input.nlinear = static_cast<int>(nlinear);
      fit_input.fit_z = fit.fit_z.memptr();
      fit_input.growth_z = fit.growth_z.memptr();
      fit_input.growth = fit.growth.memptr();
      fit_input.radius = fit.radius.memptr();
      fit_input.neff = fit.neff.memptr();
      fit_input.sigma8 = fit.sigma8.memptr();
      fit_input.omega_m = fit.omega_m.memptr();
      fit_input.linear_logk = fit.linear_logk.memptr();
      fit_input.linear_logp = fit.linear_logp.memptr();
      fit_input.low_slope = fit.low_slope;
      fit_input.high_slope = fit.high_slope;
      fit_input.ns = fit.ns;
    } else if (size != baseline->log_bispectrum.n_elem) {
      fail_interactive("{}: 3pcf: B table size disagrees with axes", fname);
    }

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
    if (!baseline->fit_mode) {
      validate_log_table("baseline", baseline->z, baseline->logk,
        baseline->logu, baseline->v, baseline->boost, baseline->clamp);
      if (!baseline->log_bispectrum.is_finite()) {
        fail_interactive("{}: 3pcf baseline table must be finite", fname);
      }
    }
#endif
    // Lend the Armadillo storage to the C input;
    // physics_try_create_3pcf copies it.
    supplied.nz = static_cast<int>(counts[0]);
    supplied.nk = static_cast<int>(counts[1]);
    supplied.nu = static_cast<int>(counts[2]);
    supplied.nv = static_cast<int>(counts[3]);
    supplied.z = baseline->z.memptr();
    supplied.logk = baseline->logk.memptr();
    supplied.logu = baseline->logu.memptr();
    supplied.v = baseline->v.memptr();
    supplied.log_bispectrum = baseline->fit_mode ? nullptr
      : baseline->log_bispectrum.memptr();
    supplied.boost = baseline->boost;
    supplied.clamp = baseline->clamp;
    supplied.fit = baseline->fit_mode ? &fit_input : nullptr;
    if (baseline->fit_mode) {
      if (const char* error = fit_domain_axes_error_3pcf(supplied)) {
        fail_interactive("{}: {}", fname, error);
      }
      if (const char* error = bihalofit_input_error_3pcf(
            &fit_input, supplied.z[0], supplied.z[supplied.nz-1])) {
        fail_interactive("{}: {}", fname, error);
      }
    }
    input.baseline = &supplied;
  }

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  if (!baseline || !omega_m_z) {
    fail_interactive(
        "{}: 3pcf model needs baseline and omega_m_z tables", fname);
  }
#endif
  return std::make_shared<physics_owner_3pcf>(input);
}


// ---------------------------------------------------------------------------
// Notebook point evaluator: the Armadillo twin of the production
// dispatch points_physics in physics_interface.cpp. One integer
// selects the C function of physics_3pcf.h:
//
//   0 - matter bispectrum
//   1 - the nineteen IA bispectra
//   2 - projected bispectrum; three source bins replace the redshifts
//   3 - the nineteen IA bispectra for triangles of one common shape
//   4 - baryon-feedback bispectrum response
//
// This route stays serial on purpose, while the production route
// parallelizes over triangles: the notebook adapter serves interactive
// exploration, where a plain serial loop is worth more than speed.
//
// The pip build checks every row before any C call: the triangle rule,
// z in [0, zmax], the common shape of operation 3, and the domain of
// each table the operation reads. physics_point_domain_error_3pcf
// covers the supplied B (operation 0, component 0) and the feedback B
// (operation 4, nonzero amplitude); physics_los_domain_error_3pcf
// covers operation 2.
//
// Parameters:
//   documented argument by argument in physics_wrapper.hpp
//
// Returns:
//   [point,ncomponent] matrix (ncomponent = 19 for operations 1 and 3,
//   else 1), checked finite
// ---------------------------------------------------------------------------
arma::Mat<double> physics_points_cpp_3pcf(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const arma::Mat<double>& sides,  // triangles [point,3], in h/Mpc or angular
  // multipoles
  // redshift for each physical query; empty after projection
  const arma::Col<double>& redshifts,
  const arma::Col<int>& bins,  // ordered source-bin labels for the requested
  // correlation
  const physics_ia_3pcf& parameters,  // intrinsic-alignment and feedback
  // parameters
  const int operation,  // 0=matter, 1=IA, 2=projected, 3=shared-shape IA,
  // 4=response
  const int component, // matter term (0 supplied B, 1 tree) or
                       // projected split, selected by operation
  const bool remove_alignment  // omit the linear-alignment baseline from IA
  // outputs
)
{
  static constexpr std::string_view fname = "physics_points_cpp_3pcf";
  if (!(0 < sides.n_rows && INT_MAX >= sides.n_rows
        && 3 == sides.n_cols)) {
    fail_interactive(
        "{}: 3pcf physics wrapper: sides must have shape [point,3]", fname);
  }
  // NaN or infinity in a side or a redshift would reach every C reader.
  if (!sides.is_finite() || !redshifts.is_finite()) {
    fail_interactive("{}: 3pcf physics wrapper: nonfinite point input", fname);
  }
  if (operation < 0 || operation > 4) {
    fail_interactive(
        "{}: 3pcf physics wrapper: unknown point operation", fname);
  }
  if (2 == operation ? 3 != bins.n_elem
                     : redshifts.n_elem != sides.n_rows) {
    fail_interactive(
        "{}: 3pcf physics wrapper: point query shapes disagree", fname);
  }

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  if ((0 == operation && (component < 0 || component > 1)) ||
      (2 == operation && (component < 0 || component > 2))) {
    fail_interactive("{}: 3pcf invalid point-query component", fname);
  }
  if (!std::isfinite(parameters.fb)) {
    fail_interactive(
        "{}: 3pcf matter feedback amplitude fb must be finite", fname);
  }
  owner.validate_feedback(parameters.feedback_amplitude);
  if (2 == operation) {
    owner.validate_projection({bins.memptr(), bins.n_elem}, parameters);
  }
  for (arma::uword i=0; i<sides.n_rows; i++) {
    const double triangle[] = {sides(i,0), sides(i,1), sides(i,2)};
    validate_triangle(triangle[0], triangle[1], triangle[2]);
    if (3 == operation) {
      // Match the common-shape tolerance in physics_ia_same_shape_3pcf.
      for (int leg=1; leg<3; ++leg) {
        const double ratio = sides(i,leg)/sides(i,0);
        const double reference = sides(0,leg)/sides(0,0);
        const double scale = std::max(std::fabs(reference), std::fabs(ratio));
        if (!std::isfinite(ratio) ||
            std::fabs(ratio - reference) > 64.0*DBL_EPSILON*scale) {
          fail_interactive("{}: 3pcf common-shape IA needs identical triangle "
            "side ratios. Check triangle {}.", fname, i);
        }
      }
    }
    if (2 != operation &&
        (redshifts(i) < 0.0 ||
         redshifts(i) > physics_model_zmax_3pcf(owner.get()))) {
      fail_interactive("{}: 3pcf redshifts must lie in [0,zmax]", fname);
    }
    const char* error = nullptr;
    if (2 == operation) {
      error = physics_los_domain_error_3pcf(owner.get(), 0, 3, triangle,
        0, component, parameters.feedback_amplitude);
    } else if ((0 == operation && 0 == component) ||
               (4 == operation && 0.0 != parameters.feedback_amplitude)) {
      error = physics_point_domain_error_3pcf(owner.get(),
          0 == operation ? 0 : 1,
        redshifts(i), triangle[0], triangle[1], triangle[2]);
    }
    if (error) {
      fail_interactive("physics_points_cpp_3pcf: {}", error);
    }
  }
#endif

  // Operations 1 and 3 fill nineteen columns, the density/E/B leg
  // order of physics_ia_bispectra_3pcf (physics_3pcf.h); the others
  // fill one.
  const int ncomponent = 1 == operation || 3 == operation ? 19 : 1;
  arma::Mat<double> result(sides.n_rows, ncomponent);

  if (3 == operation) {
    // physics_ia_same_shape_3pcf takes every triangle in one C call,
    // so the adapter packs the sides into C layout first and unpacks
    // the results after the call returns.
    arma::Col<double> triangles(sides.n_elem);
    arma::Col<double> values(sides.n_rows*19); // [point,19], row-major

    // pack: Armadillo [point,3] column-major (point index fastest) to
    // C row-major, where the leg index runs fastest
    for (arma::uword point=0; point<sides.n_rows; point++) {
      for (arma::uword leg=0; leg < 3; leg++) {
        triangles[point*3 + leg] = sides(point, leg);
      }
    }

    physics_ia_same_shape_3pcf(owner.get(), &parameters,
      static_cast<int>(sides.n_rows), triangles.memptr(), redshifts.memptr(),
      remove_alignment ? 1 : 0, values.memptr());

    // unpack: C row-major [point,19] back into the Armadillo matrix
    for (arma::uword point=0; point<sides.n_rows; point++) {
      for (int term=0; term<19; term++) {
        result(point, term) = values[point*19 + term];
      }
    }

    if (!result.is_finite()) {
      fail_interactive(
          "{}: 3pcf physics wrapper: nonfinite common-shape IA", fname);
    }

    return result;
  }

  // One shared projector for operation 2, nullptr otherwise. The
  // unique_ptr calls physics_projector_destroy_3pcf when projection
  // leaves scope, on every exit path.
  std::unique_ptr<physics_projection_3pcf,
    decltype(&physics_projector_destroy_3pcf)> projection(
      2 == operation
        ? physics_projector_create_3pcf(owner.get(), &parameters, bins.memptr())
        : nullptr, physics_projector_destroy_3pcf);

  // Each iteration evaluates one physical triangle through the C
  // function that operation selects and copies its components into one
  // result row. The loop stays serial by design (see the header above).
  for (arma::uword point=0; point<sides.n_rows; point++) {
    double values[19]; // scratch row: up to the nineteen IA entries
    if (0 == operation) { // matter bispectrum
      values[0] = physics_matter_3pcf(owner.get(), sides(point, 0),
        sides(point, 1), sides(point, 2), redshifts(point), component,
        parameters.fb);
    } else if (1 == operation) { // nineteen IA bispectra
      physics_ia_bispectra_3pcf(owner.get(), &parameters, sides(point, 0),
        sides(point, 1), sides(point, 2), redshifts(point),
        remove_alignment ? 1 : 0, values);
    } else if (4 == operation) { // feedback bispectrum response
      const double triangle[3] = {sides(point, 0), sides(point, 1),
        sides(point, 2)};
      values[0] = physics_feedback_bispectrum_3pcf(owner.get(), triangle,
        redshifts(point), parameters.feedback_amplitude);
    } else { // operation 2: projection through the shared projector
      values[0] = physics_projected_3pcf(projection.get(), sides(point, 0),
        sides(point, 1), sides(point, 2), component);
    }

    // Copy the components into the result row. A nonfinite value stops
    // the run here, next to the triangle that produced it.
    for (int index=0; index<ncomponent; index++) {
      if (!std::isfinite(values[index])) {
        fail_interactive("{}: 3pcf physics wrapper: physical model returned a "
          "nonfinite value", fname);
      }
      result(point, index) = values[index];
    }
  }

  return result;
}


// ---------------------------------------------------------------------------
// Paired power response at each (k, z) pair, scaled by the shared
// amplitude; physics_feedback_power_3pcf in physics_3pcf.h holds the
// physics. The value is the dimensionless multiplicative ratio that
// takes the DMO (dark-matter-only) power to the feedback power, so an
// amplitude of zero returns 1, not the power spectrum itself.
//
// The pip build checks the amplitude, k > 0 and z >= 0, and at a
// nonzero amplitude each (z, ln k) on the feedback P table
// (physics_point_domain_error_3pcf, table_kind 2).
//
// Parameters:
//   k, z      - equal-length wavenumber and redshift arrays
//   amplitude - shared log-response amplitude
//
// Returns:
//   [n] positive power-response ratios (multiply the DMO power by them)
// ---------------------------------------------------------------------------
arma::Col<double> physics_feedback_power_cpp_3pcf(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const arma::Col<double>& k, // wavenumbers in h/Mpc
  const arma::Col<double>& z, // evaluation redshift of each entry of k
  const double amplitude // shared logarithmic feedback response; zero is DMO
)
{
  static constexpr std::string_view fname = "physics_feedback_power_cpp_3pcf";
  if (!(k.n_elem == z.n_elem && 0 < k.n_elem
        && k.is_finite() && z.is_finite())) {
    fail_interactive(
        "{}: 3pcf physics wrapper: power response axes disagree", fname);
  }

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  owner.validate_feedback(amplitude);
  if (k.min() <= 0.0 || z.min() < 0.0) {
    fail_interactive(
        "{}: 3pcf power response needs positive k and nonnegative z", fname);
  }
  if (0.0 != amplitude) {
    for (arma::uword i=0; i<k.n_elem; ++i) {
      if (const char* error = physics_point_domain_error_3pcf(
            owner.get(), 2, z[i], k[i], 0., 0.)) {
        fail_interactive("physics_feedback_power_cpp_3pcf: {}", error);
      }
    }
  }
#endif
  arma::Col<double> result(k.n_elem);
  for (arma::uword index=0; index<k.n_elem; index++) {
    result[index] = physics_feedback_power_3pcf(owner.get(), k[index],
      z[index], amplitude);
  }
  if (!result.is_finite()) {
    fail_interactive(
        "{}: 3pcf physics wrapper: power response is not finite", fname);
  }

  return result;
}


// ---------------------------------------------------------------------------
// Notebook twin of multipoles_physics: physics_multipoles_3pcf
// (physics_3pcf.h) evaluates the Legendre multipoles b_L(ell1,ell2)
// of the projected bispectrum; this wrapper sizes the C buffer and
// unpacks it into an Armadillo cube.
//
// The pip build checks the bins, ell, nmu and the component, then the
// B tables at every (ell1, ell2) pair, mu node and line-of-sight node
// (physics_los_domain_error_3pcf, mode 2), before the C call.
//
// Parameters:
//   documented argument by argument in physics_wrapper.hpp
//
// Returns:
//   cube [lmax+1,nell,nell], checked finite entry by entry
// ---------------------------------------------------------------------------
arma::Cube<double> physics_multipoles_cpp_3pcf(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const arma::Col<double>& ell, // angular-multipole nodes
  const arma::Col<int>& bins,  // ordered source-bin labels for the requested
  // correlation
  const physics_ia_3pcf& parameters,  // intrinsic-alignment and feedback
  // parameters
  const int lmax, // largest retained Legendre degree L
  const int nmu, // angular quadrature nodes per Legendre integral
  const int component // 0=total, 1=NLA baseline, 2=residual IA
)
{
  static constexpr std::string_view fname = "physics_multipoles_cpp_3pcf";
  if (!(0 < ell.n_elem && INT_MAX >= ell.n_elem
        && 3 == bins.n_elem && 0 <= lmax && INT_MAX > lmax)) {
    fail_interactive(
        "{}: 3pcf physics wrapper: invalid multipole dimensions", fname);
  }

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  owner.validate_projection({bins.memptr(), bins.n_elem}, parameters);
  if (!(ell.is_finite() && ell.min() > 0.0 && nmu >= 2 && nmu > lmax
        && component >= 0 && component <= 2
        && static_cast<size_t>(lmax+1)*nmu <= INT_MAX)) {
    fail_interactive("{}: 3pcf multipoles need positive finite ell, nmu >= 2 "
      "and nmu > lmax, and component in [0,2]", fname);
  }
  if (const char* error = physics_los_domain_error_3pcf(owner.get(), 2,
        static_cast<int>(ell.n_elem), ell.memptr(), nmu, component,
        parameters.feedback_amplitude)) {
    fail_interactive("physics_multipoles_cpp_3pcf: {}", error);
  }
#endif
  const size_t nell = ell.n_elem;

  // Guard each product before the [lmax+1,nell,nell] allocation:
  // nell*nell, then (lmax+1) times it, then the byte count against
  // SIZE_MAX/sizeof(double) for the Armadillo buffer. (The production
  // twin bounds the same count by NumPy's signed ssize_t instead.)
  if (!(nell <= SIZE_MAX/nell
        && static_cast<size_t>(lmax + 1) <= SIZE_MAX/(nell*nell)
        && static_cast<size_t>(lmax + 1)*nell*nell
        <= SIZE_MAX/sizeof(double))) {
    fail_interactive("{}: 3pcf physics wrapper: multipole allocation size "
      "overflows", fname);
  }

  arma::Col<double> buffer(static_cast<size_t>(lmax + 1)*nell*nell);

  physics_multipoles_3pcf(owner.get(), &parameters, bins.memptr(),
                          static_cast<int>(nell), ell.memptr(), lmax, nmu,
                          component, buffer.memptr());

  // The C buffer is row-major [L,ell1,ell2] with ell2 running fastest;
  // the Armadillo cube is column-major inside each slice. The loop
  // places each value one at a time and checks it finite on the way.
  arma::Cube<double> result(lmax + 1, nell, nell);
  for (int order=0; order<=lmax; order++) {
    for (size_t first=0; first<nell; first++) {
      for (size_t second=0; second<nell; second++) {
        const double value = buffer[(static_cast<size_t>(order)*nell
          + first)*nell + second];
        if (!std::isfinite(value)) {
          fail_interactive("{}: 3pcf physics wrapper: multipole returned a "
            "nonfinite value", fname);
        }
        result(order, first, second) = value;
      }
    }
  }

  return result;
}


// ---------------------------------------------------------------------------
// Notebook twin of aperture_full_physics: physics_aperture_full_3pcf
// (physics_3pcf.h) evaluates the third-order aperture statistic by
// direct (ell, phi) quadrature. This wrapper packs the radii into C
// order and returns one value per filter-radius triple. The pip build
// checks the bins and then the request with validate_aperture.
//
// Parameters:
//   documented argument by argument in physics_wrapper.hpp; phi, dphi
//   and the filter radii are in radians
//
// Returns:
//   [nfilter] aperture means, checked finite
// ---------------------------------------------------------------------------
arma::Col<double> physics_aperture_full_cpp_3pcf(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const arma::Col<double>& ell, // angular-multipole nodes
  const arma::Col<double>& dell, // weights for integration over ell
  const arma::Col<double>& phi, // triangle opening-angle nodes, in radians
  const arma::Col<double>& dphi,  // opening-angle integration weights, in
  // radians
  const arma::Mat<double>& filters, // aperture radii [filter,3], in radians
  const arma::Col<int>& bins,  // ordered source-bin labels for the requested
  // correlation
  const physics_ia_3pcf& parameters  // intrinsic-alignment and feedback
  // parameters
)
{
  static constexpr std::string_view fname = "physics_aperture_full_cpp_3pcf";
  if (!(0 < ell.n_elem && INT_MAX >= ell.n_elem
        && 0 < phi.n_elem && INT_MAX >= phi.n_elem
        && 0 < filters.n_rows && INT_MAX >= filters.n_rows
        && 3 == filters.n_cols && 3 == bins.n_elem
        && dell.n_elem == ell.n_elem && dphi.n_elem == phi.n_elem)) {
    fail_interactive("{}: 3pcf physics wrapper: full-aperture input shapes "
      "disagree", fname);
  }

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  owner.validate_projection({bins.memptr(), bins.n_elem}, parameters);
  validate_aperture(ell, dell, phi, dphi, filters, nullptr, owner.get(),
                    parameters.feedback_amplitude);
#endif

  // pack the radii: Armadillo [nfilter,3] column-major to the C
  // row-major layout, where the leg index runs fastest
  arma::Col<double> radii(filters.n_elem);
  for (arma::uword filter=0; filter<filters.n_rows; filter++) {
    for (arma::uword leg=0; leg < 3; leg++) {
      radii[filter*3 + leg] = filters(filter, leg);
    }
  }

  arma::Col<double> result(filters.n_rows);
  physics_aperture_full_3pcf(owner.get(), &parameters, bins.memptr(),
    static_cast<int>(ell.n_elem), ell.memptr(), dell.memptr(),
    static_cast<int>(phi.n_elem), phi.memptr(), dphi.memptr(),
    static_cast<int>(filters.n_rows), radii.memptr(), result.memptr());

  if (!result.is_finite()) {
    fail_interactive(
        "{}: 3pcf physics wrapper: nonfinite full-aperture mean", fname);
  }

  return result;
}


// ---------------------------------------------------------------------------
// Notebook twin of projected_grid_physics: one serial read of the
// prepared table (physics_grid_projected_3pcf in physics_grid_3pcf.h)
// per row of multipole triangles. The pip build checks each row first
// (validate_triangle_support).
//
// Parameters:
//   sides     - [point,3] angular Fourier triangles
//   component - total=0, NLA baseline=1, residual IA=2
//
// Returns:
//   [point] interpolated values, checked finite
// ---------------------------------------------------------------------------
arma::Col<double> physics_grid_projected_cpp_3pcf(
  const physics_grid_owner_3pcf& owner,  // owner of the immutable
  // projected-bispectrum grid
  const arma::Mat<double>& sides, // multipole triangles [point,3]
  const int component // 0=total, 1=NLA baseline, 2=residual IA
)
{
  static constexpr std::string_view fname = "physics_grid_projected_cpp_3pcf";
  if (!(0 < sides.n_rows && INT_MAX >= sides.n_rows
        && 3 == sides.n_cols && sides.is_finite())) {
    fail_interactive(
        "{}: 3pcf physics wrapper: invalid grid-query sides", fname);
  }

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  for (arma::uword row=0; row<sides.n_rows; row++) {
    owner.validate_triangle_support(sides(row,0), sides(row,1), sides(row,2),
      component);
  }
#endif
  arma::Col<double> result(sides.n_rows);
  for (arma::uword row=0; row<sides.n_rows; row++) {
    result(row) = physics_grid_projected_3pcf(owner.get(), sides(row, 0),
      sides(row, 1), sides(row, 2), component);
  }

  if (!result.is_finite()) {
    fail_interactive(
        "{}: 3pcf physics wrapper: nonfinite interpolated bispectrum", fname);
  }

  return result;
}


// ---------------------------------------------------------------------------
// Interpolated Legendre multipoles b_L from the prepared grid table;
// the owner carries the Legendre cutoff the table was built with. The
// pip build checks ell (validate_multipole_support) and the component.
//
// Parameters:
//   ell       - Fourier sides of the b_L output grid
//   component - total=0, NLA baseline=1, residual IA=2
//
// Returns:
//   cube [lmax+1,nell,nell], checked finite
// ---------------------------------------------------------------------------
arma::Cube<double> physics_grid_multipoles_cpp_3pcf(
  const physics_grid_owner_3pcf& owner,  // owner of the immutable
  // projected-bispectrum grid
  const arma::Col<double>& ell, // angular-multipole nodes
  const int component // 0=total, 1=NLA baseline, 2=residual IA
)
{
  static constexpr std::string_view fname = "physics_grid_multipoles_cpp_3pcf";
  if (0 == ell.n_elem || ell.n_elem > INT_MAX) {
    fail_interactive("{}: 3pcf physics wrapper: invalid interpolated-multipole "
      "dimensions", fname);
  }

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  owner.validate_multipole_support({ell.memptr(), ell.n_elem});
  if (component < 0 || component > 2) {
    fail_interactive("{}: 3pcf multipole component must be 0, 1 or 2", fname);
  }
#endif
  const size_t count = ell.n_elem;
  const size_t norder = static_cast<size_t>(owner.lmax() + 1);

  if (!(count <= SIZE_MAX/count
        && norder <= SIZE_MAX/(count*count)
        && norder*count*count <= SIZE_MAX/sizeof(double))) {
    fail_interactive("{}: 3pcf physics wrapper: interpolated-multipole "
      "allocation overflows", fname);
  }

  arma::Col<double> packed(norder*count*count);

  physics_grid_multipoles_3pcf(owner.get(), static_cast<int>(count),
    ell.memptr(), component, packed.memptr());

  // The C buffer is row-major [L,ell1,ell2] with ell2 running fastest;
  // the loop places each value into the column-major Armadillo cube.
  arma::Cube<double> result(norder, count, count);
  for (size_t order=0; order<norder; order++) {
    for (size_t first=0; first<count; first++) {
      for (size_t second=0; second<count; second++) {
        result(order, first, second) = packed[(order*count + first)*count
          + second];
      }
    }
  }

  if (!result.is_finite()) {
    fail_interactive(
        "{}: 3pcf physics wrapper: nonfinite interpolated multipole", fname);
  }

  return result;
}


// ---------------------------------------------------------------------------
// Batch projection-grid factory: one prepared table per ordered source
// triplet. physics_grid_create_many_3pcf shares the triangle and
// redshift preparation across the whole batch, which is why building
// many tables together beats building them one by one.
//
// The pip build checks the bins, the settings and 8 nlos ntriplet <=
// INT_MAX, then calls physics_grid_try_create_many_3pcf, which refuses
// an out-of-domain batch before its OpenMP region (see
// create_validated_grid); a failed status goes to fail_interactive. A
// survey build calls physics_grid_create_many_3pcf, which stops the
// process for any failed status.
//
// Parameters:
//   bins - [ntriplet,3] ordered source triplets; parameters and
//          settings apply to every table
//
// Returns:
//   one shared owner per triplet, in the input row order
// ---------------------------------------------------------------------------
std::vector<std::shared_ptr<physics_grid_owner_3pcf>>
physics_grids_cpp_3pcf(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const arma::Mat<int>& bins,  // ordered source-bin labels for the requested
  // correlation
  const physics_ia_3pcf& parameters,  // intrinsic-alignment and feedback
  // parameters
  const physics_grid_settings_3pcf& settings  // grid bounds, sizes and cutoffs
)
{
  static constexpr std::string_view fname = "physics_grids_cpp_3pcf";
  if (!(0 < bins.n_rows && INT_MAX >= bins.n_rows
        && 3 == bins.n_cols)) {
    fail_interactive("{}: 3pcf physics wrapper: batch bins must have shape "
      "[ntriplet,3]", fname);
  }

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  owner.validate_projection({bins.memptr(), bins.n_elem}, parameters);
  validate_grid_settings(settings, parameters);
  const size_t nlos = physics_radial_count_3pcf(owner.get());
  if (bins.n_rows > INT_MAX/8/nlos) {
    fail_interactive(
        "{}: 3pcf batch projection weights exceed INT_MAX elements", fname);
  }
#endif

  // pack the triplets: Armadillo [ntriplet,3] column-major to the C
  // row-major layout, where the leg index runs fastest
  arma::Col<int> ordered(bins.n_elem);
  for (arma::uword row=0; row<bins.n_rows; row++) {
    for (arma::uword leg=0; leg < 3; leg++) {
      ordered[row*3 + leg] = bins(row, leg);
    }
  }

  // owned holds one unique_ptr per table (deleter physics_grid_destroy_3pcf),
  // so a throw before the hand-off below frees every table of the batch.
  std::vector<physics_grid_3pcf*> prepared(bins.n_rows, nullptr);
  using grid_handle = std::unique_ptr<physics_grid_3pcf,
    decltype(&physics_grid_destroy_3pcf)>;
  std::vector<grid_handle> owned;
  owned.reserve(prepared.size());
  for (size_t index=0; index<prepared.size(); index++) {
    // Reserve owners first: later reset cannot allocate or leak.
    owned.emplace_back(nullptr, physics_grid_destroy_3pcf);
  }
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  const int status = physics_grid_try_create_many_3pcf(owner.get(), &parameters,
    static_cast<int>(bins.n_rows), ordered.memptr(), &settings,
    prepared.data(), 0);
  if (status != PHYSICS_GRID_SUCCESS_3PCF) {
    fail_interactive("{}: {}", fname, physics_grid_status_message_3pcf(status));
  }
#else
  physics_grid_create_many_3pcf(owner.get(), &parameters,
    static_cast<int>(bins.n_rows), ordered.memptr(), &settings,
    prepared.data());
#endif
  for (size_t index=0; index<prepared.size(); index++) {
    owned[index].reset(prepared[index]);
  }

  // Each shared owner adopts its table first; release() then drops the
  // handle's claim without destroying the table.
  std::vector<std::shared_ptr<physics_grid_owner_3pcf>> result;
  result.reserve(bins.n_rows);
  for (auto& table : owned) {
    std::shared_ptr<physics_grid_owner_3pcf> table_owner =
        std::make_shared<physics_grid_owner_3pcf>(
            table.get(), settings, parameters);
    table.release();
    result.push_back(table_owner);
  }

  return result;
}


// ---------------------------------------------------------------------------
// Aperture statistic from the prepared grid table: the same (ell, phi)
// quadrature as the direct route, reading interpolated values instead
// of line-of-sight projections. The pip build checks the request with
// validate_aperture against the grid axes.
//
// Parameters:
//   documented argument by argument in physics_wrapper.hpp; phi, dphi
//   and the filter radii are in radians
//
// Returns:
//   [nfilter] aperture means, checked finite
// ---------------------------------------------------------------------------
arma::Col<double> physics_grid_aperture_cpp_3pcf(
  const physics_grid_owner_3pcf& owner,  // owner of the immutable
  // projected-bispectrum grid
  const arma::Col<double>& ell, // angular-multipole nodes
  const arma::Col<double>& dell, // weights for integration over ell
  const arma::Col<double>& phi, // triangle opening-angle nodes, in radians
  const arma::Col<double>& dphi,  // opening-angle integration weights, in
  // radians
  const arma::Mat<double>& filters // aperture radii [filter,3], in radians
)
{
  static constexpr std::string_view fname = "physics_grid_aperture_cpp_3pcf";
  // One chained check: both quadrature node arrays must be nonempty and
  // fit the C int counts; each filter row holds three radii; each
  // weight array matches its node array.
  if (!(0 < ell.n_elem && INT_MAX >= ell.n_elem
        && 0 < phi.n_elem && INT_MAX >= phi.n_elem
        && 0 < filters.n_rows && INT_MAX >= filters.n_rows
        && 3 == filters.n_cols && dell.n_elem == ell.n_elem
        && dphi.n_elem == phi.n_elem)) {
    fail_interactive("{}: 3pcf physics wrapper: grid aperture input shapes "
      "disagree", fname);
  }

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  validate_aperture(ell, dell, phi, dphi, filters, &owner, nullptr, 0.0);
#endif

  // pack the radii: Armadillo [nfilter,3] column-major to the C
  // row-major layout, where the leg index runs fastest
  arma::Col<double> radii(filters.n_elem);
  for (arma::uword filter=0; filter<filters.n_rows; filter++) {
    for (arma::uword leg=0; leg < 3; leg++) {
      radii[filter*3 + leg] = filters(filter, leg);
    }
  }

  arma::Col<double> result(filters.n_rows);
  physics_grid_aperture_full_3pcf(owner.get(), static_cast<int>(ell.n_elem),
    ell.memptr(), dell.memptr(), static_cast<int>(phi.n_elem), phi.memptr(),
    dphi.memptr(), static_cast<int>(filters.n_rows), radii.memptr(),
    result.memptr());

  if (!result.is_finite()) {
    fail_interactive(
        "{}: 3pcf physics wrapper: nonfinite grid aperture mean", fname);
  }

  return result;
}


// ---------------------------------------------------------------------------
// Shear power spectrum C_ell with NLA kernels for one source-bin pair,
// through physics_nla_power_batch_3pcf; no TATT loop integrals enter
// this diagnostic. The pip build checks the request with
// validate_nla_power.
//
// Parameters:
//   ell  - output multipoles of the shear C_ell
//   bins - [2] source bins of the power spectrum
//
// Returns:
//   [nell] C_ell values, checked finite
// ---------------------------------------------------------------------------
arma::Col<double> physics_nla_power_cpp_3pcf(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const arma::Col<double>& ell, // angular-multipole nodes
  const arma::Col<int>& bins,  // ordered source-bin labels for the requested
  // correlation
  const physics_ia_3pcf& parameters  // intrinsic-alignment and feedback
  // parameters
)
{
  static constexpr std::string_view fname = "physics_nla_power_cpp_3pcf";
  if (!(0 < ell.n_elem && INT_MAX >= ell.n_elem
        && ell.is_finite() && 2 == bins.n_elem)) {
    fail_interactive(
        "{}: 3pcf physics wrapper: invalid NLA power arrays", fname);
  }

#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  owner.validate_nla_power({ell.memptr(), ell.n_elem},
                           {bins.memptr(), bins.n_elem}, parameters);
#endif
  arma::Col<double> result(ell.n_elem);
  physics_nla_power_batch_3pcf(owner.get(), &parameters, bins[0], bins[1],
    static_cast<int>(ell.n_elem), ell.memptr(), result.memptr());

  if (!result.is_finite()) {
    fail_interactive(
        "{}: 3pcf physics wrapper: nonfinite NLA power result", fname);
  }

  return result;
}

}
