#include <string_view>
// ---------------------------------------------------------------------------
// Standalone Python entry point: the module _cosmolike_core of the pip
// package cosmolike_core. With projections_standalone.cpp and
// clusters_standalone.cpp it is the pip equivalent of a survey project's
// interface/interface.cpp. No survey project compiles these three files.
//
// The pip module and a project module serve different purposes:
//   - a project interface.cpp registers what its Cobaya likelihood needs:
//     readers of the n(z) and data files, and the data vector. Its
//     setters log an invalid input and stop the process;
//   - this module has no data vector. A notebook installs samples,
//     cosmology and nuisance parameters as arrays and evaluates single
//     spectra, kernels and tables. The bindings check their inputs before
//     the C call and raise ValueError, TypeError or RuntimeError; the C++
//     setters raise ValueError through fail_interactive.
//
// All surveys share one set of C tables, so one process holds one model,
// and initial_setup starts a new one. Only the notebook registration
// functions below publish predictions. PYBIND11_MODULE registers, once at
// import: module setup, accuracy and cosmology (this file); samples and
// nuisance parameters (bind_standalone_samples, end of this file); the
// projections, CMB and clusters; then the shared FAST-PT, covariance and
// 3PCF bindings.
// ---------------------------------------------------------------------------
#include <carma.h>
#include <hdf5.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <spdlog/spdlog.h>
#include <string>
#include <boost/algorithm/string.hpp>
#include "cosmolike/redshift_spline_interface.hpp"
#include "cosmolike/cosmo2D_interface.hpp"
#include "cosmolike/nonlimber/cosmo2D_nonlimber_interface.hpp"
#include "cosmolike/generic_interface.hpp"
#include "cosmolike/standalone/bindings_standalone.hpp"
#include "cosmolike/standalone/checks_standalone.hpp"

#include "cosmolike/pt_cfastpt_wrapper.hpp"
#include "cosmolike/pk_1loop/rept_wrapper.hpp"
#include "cosmolike/cmb_data_vector/generic_interface_cmb.hpp"
#include "cosmolike/cluster_data_vector/generic_interface_cluster.hpp"
#include "cosmolike/3pcf/threepcf.h"
#include "cosmolike/3pcf/threepcf_interface.hpp"
#include "cosmolike/3pcf/threepcf_wrapper.hpp"
#include "cosmolike/3pcf/transform_wrapper.hpp"
#include "cosmolike/3pcf/physics_wrapper.hpp"
#include "cosmolike/3pcf/covariance_wrapper.hpp"
#include "cosmolike/covariances/spectra_wrapper_cov.hpp"
#include "cosmolike/covariances/gaussian_wrapper_cov.hpp"
#include "cosmolike/covariances/nongaussian_wrapper_cov.hpp"
#include "cosmolike/covariances/cluster_wrapper_cov.hpp"
extern "C" {
#include "log.c/src/log.h"
}

namespace py = pybind11;
namespace ci = cosmolike_interface;
namespace check = ci::standalone;
namespace {
// ---------------------------------------------------------------------------
// Format a number with six significant digits for an error message.
//
// Parameters:
//   value - number to print
// ---------------------------------------------------------------------------
std::string display_number(double value)
{
  return spdlog::fmt_lib::format("{:.6g}", value);
}

// ---------------------------------------------------------------------------
// Python initial_setup: reset every native table of the process.
//
// It runs the core initial_setup, then the resets of the optional modules
// that the pip build links: CMB (reset_cmb), clusters (reset_cluster), the
// one-loop power spectrum (reset_pk_1loop) and the 3PCF bridge
// (reset_threepcf_core_bridge, reset_threepcf_state). A project
// interface.cpp calls the resets of the modules it compiles from its own
// initial_setup binding.
//
// The registration uses def, not mutate: initial_setup draws new cache
// keys itself.
// ---------------------------------------------------------------------------
void reset_model()
{
  ci::initial_setup();
  ci::reset_cmb();
  ci::reset_cluster();
  reset_pk_1loop();
  reset_threepcf_core_bridge();
  ci::reset_threepcf_state();
}

// ---------------------------------------------------------------------------
// Python init_accuracy_boost: the pip version of the project binding of
// the same name, which also takes the cluster and CMB quadrature factors.
//
// All factors refer to the same setup. The checks of this function run
// before the first apply_* call, so a value they refuse changes no grid.
// Publish the new cache tag only once every probe has received its
// resolution.
//
// internal_accuracyboost is the ratio of the FAST-PT convolution grid to
// its output grid for this call, multiplied by boost; None uses the ratio
// of the setup.
//
// Refused (ValueError; RuntimeError before initial_setup):
//   - boost outside [1, 1024];
//   - boost times the non-Limber boost (Ntable.NL_Nchi_boost) outside
//     [32/512, 1024]: the radial grid keeps at least 32 of its default
//     512 nodes (exactly 32 is valid);
//   - level outside [-126, 126];
//   - a factor that is not finite and positive, or so large that its
//     8192-node rule, over all panels of one integral, overflows an int;
//   - an internal FAST-PT ratio that gives an invalid grid.
// ---------------------------------------------------------------------------
void set_accuracy(
    double boost,   // accuracy_boost: global multiplier of the table sizes
    int level,      // integration_accuracy: quadrature level (magnitude)
    double ss,      // quadrature factor of shear
    double gs,      // quadrature factor of galaxy-shear
    double gg,      // quadrature factor of galaxy clustering
    double cg,      // quadrature factor of cluster-galaxy
    double cc,      // quadrature factor of cluster clustering
    double cs,      // quadrature factor of cluster-shear
    double n,       // quadrature factor of cluster number counts
    double gk,      // quadrature factor of galaxy-CMB lensing
    double ks,      // quadrature factor of CMB lensing-shear
    double kk,      // quadrature factor of the CMB lensing auto-spectrum
    std::optional<double> internal)  // internal_accuracyboost, or None
{
  check::accuracy();
  check::positive(boost, "accuracy_boost");
  if (1.0 > boost || 1024.0 < boost || 1024.0 < boost*Ntable.NL_Nchi_boost ||
      -126 > level || 126 < level) {
    throw py::value_error("Expected a boost in [1,1024] and a level in [-126,126]");
  }
  if (32.0 > 512.0 * (boost * Ntable.NL_Nchi_boost)) {
    throw py::value_error("Invalid non-Limber grid size");
  }
  // Validate all ten factors before the first grid or cache key changes.
  static constexpr std::string_view fname = "init_accuracy_boost";
  ci::require_quadrature_factor(ss, 1, "ss", fname);
  ci::require_quadrature_factor(gs, 2, "gs", fname);
  ci::require_quadrature_factor(gg, 4, "gg", fname);
  ci::require_quadrature_factor(cg, 2, "cg", fname);
  ci::require_quadrature_factor(cc, 2, "cc", fname);
  ci::require_quadrature_factor(cs, 2, "cs", fname);
  ci::require_quadrature_factor(n, 1, "n", fname);
  ci::require_quadrature_factor(gk, 2, "gk", fname);
  ci::require_quadrature_factor(ks, 1, "ks", fname);
  ci::require_quadrature_factor(kk, 1, "kk", fname);

  if (internal) {
    check::positive(*internal, "internal_accuracyboost");
    if (!ci::valid_fpt_grid(*internal*boost, static_cast<int>(boost-1),
                            Ntable.FPT_refinement)) {
      throw py::value_error("Invalid internal FAST-PT resolution");
    }
  } else {
    ci::validate_default_fpt_boost(boost);
  }
  ci::validate_accuracy_boost(boost, level);
  ci::apply_cosmo2D_accuracy_boost(boost, level, ss, gs, gg);
  ci::apply_redshift_spline_accuracy_boost(boost);
  ci::apply_nonlimber_accuracy_boost(boost);
  ci::apply_halo_accuracy_boost(boost);
  ci::apply_cosmo3D_accuracy_boost(boost);
  ci::apply_pt_cfastpt_accuracy_boost(boost, internal);
  ci::apply_cluster_accuracy_boost(cg, cc, cs, n);
  ci::apply_cmb_accuracy_boost(gk, ks, kk);
  Ntable.random = ci::RandomNumber::get_instance().get();
}

// ---------------------------------------------------------------------------
// The interpolator indexes uniform pieces directly. Reject a malformed
// axis before a setter replaces any part of the previous cosmology:
//   - at least five strictly increasing nodes, at most INT_MAX;
//   - log10 k: one uniform spacing;
//   - z: a first node at z = 0, and at most MAX_GRID_SEGMENTS pieces of
//     uniform spacing (a relative change above 1e-9 starts a new piece).
// Throws ValueError.
// ---------------------------------------------------------------------------
void check_grid(
    const arma::vec& x,             // axis nodes
    const std::string_view name,    // axis name in the error messages
    bool logk = false)              // true for the log10 k axis
{
  if (5 > x.n_elem || INT_MAX < x.n_elem || (!logk && 0.0 != x[0])) {
    throw py::value_error(std::string(name) +
        (logk ? " needs at least five nodes" : " needs at least five nodes starting at z = 0"));
  }
  double step = x[1] - x[0];
  int pieces = 1;
  for (arma::uword i = 1; i < x.n_elem; ++i) {
    const double dx = x[i] - x[i-1];
    if (!(0.0 < dx) || !std::isfinite(dx) || !std::isfinite(1.0/dx)) {
      throw py::value_error(std::string(name) + " must be strictly increasing");
    }
    if (std::abs(dx - step) > 1.e-9 * step) {
      step = dx;
      if (logk || MAX_GRID_SEGMENTS < ++pieces) {
        throw py::value_error(std::string(name) +
            (logk ? " must be uniform" : " has too many distinct spacings"));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Check a distance table: z passes check_grid, and chi has one value per
// z, starts at chi >= 0 and increases strictly. Throws ValueError.
// ---------------------------------------------------------------------------
void check_distances(
    const arma::vec& z,     // redshift nodes, z_1D
    const arma::vec& chi)   // comoving distance at each z, Mpc/h
{
  check_grid(z, "z_1D");
  if (z.n_elem != chi.n_elem || 0.0 > chi[0] ||
      !chi.is_sorted("strictascend")) {
    throw py::value_error("chi must increase with z and match z_1D in length");
  }
}

// ---------------------------------------------------------------------------
// Lend a column to the C++ setters as std::span (pointer and length). The
// setters copy the values during the call and keep no pointer.
//
// Parameters:
//   values - checked copy of a Python input
// ---------------------------------------------------------------------------
std::span<const double> view(const arma::vec& values)
{
  return {values.memptr(), values.n_elem};
}

// ---------------------------------------------------------------------------
// Return a power table in the flat order of the C++ setters,
// flat[i * nz + j] = ln P(k_i, z_j), so z varies fastest. The input is a
// 2-D array of shape (nk, nz), or a flat array of nk * nz entries already
// in that order (NumPy C order). Throws ValueError for another shape.
// ---------------------------------------------------------------------------
arma::vec power_table(
    py::handle value,               // ln P table from Python
    const std::string_view name,    // argument name in the error messages
    arma::uword nk,                 // number of k nodes
    arma::uword nz)                 // number of z nodes
{
  // Native row i holds all redshifts at k_i. Armadillo stores columns
  // consecutively, so transpose a 2-D input before flattening.
  if (2 == ci::real_numeric_array(value, name).ndim()) {
    const arma::mat table = ci::owned_matrix(value, name);
    if (table.n_rows != nk || table.n_cols != nz) {
      throw py::value_error(std::string(name) + " needs shape (nk, nz)");
    }
    return arma::vectorise(table.t());
  }
  arma::vec flat = ci::owned_column(value, name);
  if (flat.n_elem != nk * nz) {
    throw py::value_error(std::string(name) + " needs nk * nz entries");
  }
  return flat;
}

// ---------------------------------------------------------------------------
// Python set_cosmology: install a flat cosmology from CAMB tables.
//
// The function copies and checks every input before the first C++ setter
// runs, so an input refused here leaves the previous cosmology in place.
// The setters of cosmo3D_interface.cpp then install the parameters, the
// linear, cold-matter and nonlinear power, the growth and the distances.
//
// Units: k as log10(k in h/Mpc), P as ln(P in (Mpc/h)^3), chi in Mpc/h,
// H0 in km/s/Mpc. The k axis must reach from log10(k in Mpc^-1) = -4.99
// to 2, unless allow_narrow_k_range is true.
//
// Refused (ValueError): Omega_m or H0 not positive, a negative Omega_b or
// omega_nu h^2, Omega_nu >= Omega_m, an axis that fails check_grid, a
// table of the wrong size, a G that is not positive, and distances that
// fail check_distances. TypeError for non-numeric inputs.
// ---------------------------------------------------------------------------
void set_cosmology(
    double om,                   // Omega_m today, massive neutrinos included
    double h0,                   // H0 in km/s/Mpc
    py::handle k,                // log10k_2D nodes, k in h/Mpc
    py::handle z,                // z_2D nodes of the power tables
    py::handle linear,           // ln P_lin, shape (nk, nz) or flat
    py::handle nonlinear,        // ln P_nonlinear, same shape
    py::handle G,                // growth G(z) = D(z)/a at the z_G nodes
    py::handle zd,               // z_1D nodes of the distance table
    py::handle chi,              // comoving distance at z_1D, Mpc/h
    double ob,                   // Omega_b today; 0 = not given
    py::handle zg,               // z_G nodes; None or empty uses z_2D
    double onu,                  // omega_nu h^2 of the massive neutrinos
    py::handle cb,               // ln P_lin of cold matter; None: no table
    bool allow_narrow_k_range)   // true skips the k-range check
{
  check::positive(om, "omegam");
  check::positive(h0, "H0");
  check::finite(ob, "omegab");
  check::finite(onu, "omegan2");
  if (0.0 > ob || 0.0 > onu || !(onu / std::pow(h0/100., 2) < om)) {
    throw py::value_error("Expected nonnegative densities with Omega_nu < Omega_m");
  }
  const arma::vec logk = ci::owned_column(k, "log10k_2D");
  const arma::vec zpower = ci::owned_column(z, "z_2D");
  check_grid(logk, "log10k_2D", true);
  check_grid(zpower, "z_2D");
  const double logh = std::log10(h0/100.);
  if (!allow_narrow_k_range &&
      (logk.front() > -4.99-logh+1.e-12 || logk.back() < 2.0-logh-1.e-12)) {
    std::string error = "log10k_2D spans [" + display_number(logk.front()) +
        ", " + display_number(logk.back()) +
        "]. Supply log10(k in h/Mpc) covering [" +
        display_number(-4.99-logh) + ", " + display_number(2.0-logh) +
        "] or set allow_narrow_k_range=True.";
    if (0.0 <= logk.front()) {
      error += " Did you supply linear k instead of log10(k)?";
    }
    throw py::value_error(error);
  }
  const arma::vec plin = power_table(linear, "lnP_linear",
      logk.n_elem, zpower.n_elem);
  const arma::vec pnl = power_table(nonlinear, "lnP_nonlinear",
      logk.n_elem, zpower.n_elem);
  arma::vec pcb;
  if (!cb.is_none()) {
    const py::array_t<double, py::array::forcecast> input = ci::real_numeric_array(cb, "lnP_linear_cb");
    if (1 != input.ndim() || 0 != input.size()) {
      pcb = power_table(input, "lnP_linear_cb", logk.n_elem, zpower.n_elem);
    }
  }
  const arma::vec growth = ci::owned_column(G, "G");
  const arma::vec zgrowth = (zg.is_none() || 0 == py::len(zg))
      ? zpower : ci::owned_column(zg, "z_G");
  check_grid(zgrowth, "z_G");
  if (zgrowth.n_elem != growth.n_elem || 0.0 >= growth.min()) {
    throw py::value_error("G must be positive with one value per growth redshift");
  }
  const arma::vec zdist = ci::owned_column(zd, "z_1D");
  const arma::vec distance = ci::owned_column(chi, "chi");
  check_distances(zdist, distance);

  ci::set_cosmological_parameters(om, ob, h0, onu);
  ci::set_linear_power_spectrum(view(logk), view(zpower), view(plin));
  ci::set_linear_power_spectrum_cb(view(logk), view(zpower), view(pcb));
  ci::set_non_linear_power_spectrum(view(logk), view(zpower), view(pnl));
  ci::set_growth(view(zgrowth), view(growth));
  ci::set_distances(view(zdist), view(distance));
}
} // namespace

// ---------------------------------------------------------------------------
// Module registration, run once at import.
//
// The thread request starts from OMP_NUM_THREADS. Functions registered
// through m (guarded_scope) run with the thread request; m.mutate marks
// the functions that change the model, and a successful call to one of
// them invalidates the cached tables. set_omp_threads and
// _requested_omp_threads use target.def without guards: they only store
// or read the request.
// ---------------------------------------------------------------------------
PYBIND11_MODULE(_cosmolike_core, target)
{
  check::requested_threads.store(check::environment_threads(), std::memory_order_relaxed);
  check::guarded_scope m{target};
  target.doc() = "CosmoLike notebook kernels for a single flat cosmology per process.";
  ci::set_blas_single_threaded();
  m.def("reset_cache", &check::invalidate_tables,
        "Recompute cached values for the current model and survey. "
        "Keep the FAST-PT tables supplied from Python.");
  m.def("initial_setup", &reset_model, "Reset all cosmology, projection and survey tables.");
  target.def("set_omp_threads", &check::request_threads, py::arg("n"));
  target.def("_requested_omp_threads", &check::thread_request);
  m.def("set_log_level_info", []() {
    spdlog::set_level(spdlog::level::info);
    log_set_level(LOG_INFO);
  });
  m.def("set_log_level_debug", []() {
    spdlog::set_level(spdlog::level::debug);
    log_set_level(LOG_DEBUG);
  });
  // Let initialize check the proposed grid before replacing the active
  // survey. A fresh setup always starts with refinement one.
  m.def("_valid_fpt_grid", &ci::valid_fpt_grid, py::arg("fraction"),
        py::arg("boost"), py::arg("refinement"));
  m.mutate("init_accuracy_boost", &set_accuracy,
        "Apply the common grid boost and per-probe quadrature factors.",
        py::kw_only(),
        py::arg("accuracy_boost") = 1., py::arg("integration_accuracy") = 0,
        py::arg("integration_accuracy_ss") = 1., py::arg("integration_accuracy_gs") = 1.,
        py::arg("integration_accuracy_gg") = 1.,
        py::arg("integration_accuracy_cg") = 1., py::arg("integration_accuracy_cc") = 1.,
        py::arg("integration_accuracy_cs") = 1., py::arg("integration_accuracy_n") = 1.,
        py::arg("integration_accuracy_gk") = 1., py::arg("integration_accuracy_ks") = 1.,
        py::arg("integration_accuracy_kk") = 1., py::arg("internal_accuracyboost") = py::none());
  // The non-Limber radial grid uses factor = nonlimber_boost x the global
  // boost. Refuse a factor above the refinement cap 1024, or one that
  // leaves fewer than 32 nodes on the default 512-node grid.
  m.mutate("init_nonlimber_accuracy_boost", [](double x) {
    check::accuracy();
    check::positive(x, "nonlimber_boost");
    const double factor = x*Ntable.accuracy_boost;
    if (1024. < factor || factor*512 < 32.) {
      throw py::value_error("Invalid non-Limber grid size");
    }
    ci::init_nonlimber_accuracy_boost(x);
  }, py::arg("nonlimber_boost"));
  m.mutate("init_fastpt_refinement", &ci::init_fastpt_refinement,
           py::arg("refinement"));
  m.mutate("init_cosmo_runmode", &ci::init_cosmo_runmode, py::arg("is_linear"));
  m.mutate("set_cosmology", &set_cosmology,
        "Install flat-universe CAMB tables. Use log10(k in h/Mpc), ln(P in (Mpc/h)^3), "
        "and comoving distances in Mpc/h. Power tables have shape (nk, nz) or C-order flat.",
        py::kw_only(),
        py::arg("omegam"), py::arg("H0"), py::arg("log10k_2D"), py::arg("z_2D"),
        py::arg("lnP_linear"), py::arg("lnP_nonlinear"), py::arg("G"), py::arg("z_1D"),
        py::arg("chi"), py::arg("omegab") = 0., py::arg("z_G") = py::none(),
        py::arg("omegan2") = 0., py::arg("lnP_linear_cb") = py::none(),
        py::arg("allow_narrow_k_range") = false);
  // Replace only the distance table: z and chi (Mpc/h), checked as in
  // set_cosmology.
  m.mutate("set_distances", [](py::handle z, py::handle chi) {
    const arma::vec x = ci::owned_column(z, "z");
    const arma::vec y = ci::owned_column(chi, "chi");
    check_distances(x, y);
    ci::set_distances(view(x), view(y));
  }, py::arg("z"), py::arg("chi"));

  ci::bind_standalone_samples(target);
  ci::bind_standalone_optical(target);
  ci::bind_standalone_physics(target);
  ci::bind_standalone_cmb(target);
  ci::bind_standalone_clusters(target);
  ci::bind_pt_cfastpt(target, true);
  ci::bind_covariance_spectra_notebook(target);
  ci::bind_covariance_gaussian_notebook(target);
  ci::bind_covariance_nongaussian_notebook(target);
  ci::bind_covariance_cluster_notebook(target);
  py::module_ three = target.def_submodule("threepcf");
  ci::bind_threepcf_notebook(three);
  ci::bind_threepcf_physics_notebook(three);
  ci::bind_threepcf_transform_notebook(three);
  ci::bind_threepcf_covariance_notebook(three);
}

// ---------------------------------------------------------------------------
// Survey settings, samples and nuisance parameters (bind_standalone_samples).
//
// Notebook setup in dependency order: angular sampling, lens and source
// distributions, galaxy bias and intrinsic alignments, then optional tables.
// A project interface.cpp reads the n(z) from files (for example
// init_redshift_distributions_from_files); here they arrive as arrays.
// ---------------------------------------------------------------------------
namespace cosmolike_interface {
namespace py = pybind11;
using py::arg;

namespace {
// ---------------------------------------------------------------------------
// Throw ValueError with message when valid is false.
// ---------------------------------------------------------------------------
void require(
    bool valid,           // result of the check
    const char* message)  // error message for Python
{
  if (!valid) {
    throw py::value_error(message);
  }
}

// ---------------------------------------------------------------------------
// Copy one value per tomographic bin. Refuse a count other than bins, or
// bins < 1 (no sample size yet). Throws ValueError.
// ---------------------------------------------------------------------------
arma::vec per_bin(
    py::handle input,              // values from Python
    const std::string_view name,   // argument name in the error messages
    int bins)                      // number of tomographic bins
{
  arma::vec x = owned_column(input, name);
  if (1 > bins || x.n_elem != static_cast<arma::uword>(bins)) {
    throw py::value_error(std::string(name) + " needs one value per tomographic bin");
  }
  return x;
}

// ---------------------------------------------------------------------------
// per_bin with one value per lens bin (redshift.clustering_nbin).
// ---------------------------------------------------------------------------
arma::vec lens_values(
    py::handle input,              // values from Python
    const std::string_view name)   // argument name in the error messages
{
  return per_bin(input, name, redshift.clustering_nbin);
}

// ---------------------------------------------------------------------------
// Copy and check an n(z) table for set_source_sample or set_lens_sample.
//
// Shape (number of z rows, bins + 1): column 0 holds z and column j holds
// the n(z) of bin j - 1. init_source_sample_size or init_lens_sample_size
// sets bins and must run first. Refused (ValueError):
//   - fewer than three rows, or a column count other than bins + 1;
//   - z negative or not strictly increasing; with the default reader
//     (init_photoz_histogram_akima(0)), also unequal z spacing;
//   - a bin with a negative value, or with fewer than two rows above the
//     support threshold of validate_redshift_table;
//   - a source bin whose support ends at z <= 1.001e-5.
// ---------------------------------------------------------------------------
arma::mat histogram(
    py::handle input,  // n(z) table from Python
    bool source)       // true for the source sample, false for lenses
{
  int bins = source ? redshift.shear_nbin : redshift.clustering_nbin;
  arma::mat data = owned_matrix(input, "nofz");
  require(0 < bins && data.n_cols == static_cast<arma::uword>(bins + 1) &&
          data.n_rows <= INT_MAX,
          "Set the sample size first, then supply columns z, n_1(z), ..., n_B(z)");
  require(3 <= data.n_rows, "n(z) needs at least three redshift rows");
  const arma::vec z = data.col(0);
  require(0.0 <= z.min() && z.is_sorted("strictascend"),
          "Redshifts must be nonnegative and strictly increasing");
  if (0 == Ntable.photoz_histogram_akima) {
    require(first_uneven_redshift_row(z.memptr(), z.n_elem) == z.n_elem,
            "The default n(z) reader needs uniform z rows. Resample on a "
            "uniform z grid, or call init_photoz_histogram_akima(1) "
            "before you declare the bin count");
  }
  for (int j = 1; j <= bins; ++j) {
    const arma::subview_col<double> density = data.col(j);
    // Use the same support threshold as validate_redshift_table.
    const arma::uvec support = arma::find(density > 0.999e-8 * density.max());
    require(0.0 <= density.min() && 2 <= support.n_elem &&
            (!source || 1.001e-5 < z[support.back()]),
            "Each n(z) needs nonnegative values and support of positive width");
  }
  return data;
}

// ---------------------------------------------------------------------------
// Copy a flat list of bin pairs (i0, j0, i1, j1, ...) as integers. An
// empty list is allowed. Refused (ValueError): not 1-D, an odd length, or
// an entry that is negative, not a whole number or >= MAX_SIZE_ARRAYS.
//
// Parameters:
//   input - pair list from Python
// ---------------------------------------------------------------------------
arma::Col<int> pairs(py::handle input)
{
  py::array_t<double, py::array::forcecast> a = real_numeric_array(input, "pairs");
  require(1 == a.ndim() && a.size() % 2 == 0 && a.size() <= INT_MAX,
          "Expected a flat list of bin pairs");
  if (!a.size()) return {};
  const arma::vec x = owned_column(a, "pairs");
  require(0 <= x.min() && x.max() < MAX_SIZE_ARRAYS &&
          arma::all(x == arma::floor(x)), "Invalid bin index");
  return arma::conv_to<arma::Col<int>>::from(x);
}

// ---------------------------------------------------------------------------
// Register the survey and projection settings: survey name, area (deg^2)
// and shape noise sigma_e, probes, angular binning (arcmin), Fourier
// binning, and the Limber and non-Limber controls. Most entries bind the
// C++ setter that the project interfaces also bind, under the same Python
// name; that setter checks its own input and raises ValueError here. The
// setters are mutators; the get_* readers use def.
//
// Parameters:
//   target - the pip module
// ---------------------------------------------------------------------------
void bind_sampling(py::module_& target)
{
  standalone::guarded_scope m{target};
  m.mutate("init_survey_parameters", [](std::string name, double area, double sigma) {
    require(!name.empty() && name.size() < CHAR_MAX_SIZE, "Invalid survey name");
    init_survey(name, area, sigma);
  }, arg("surveyname"), arg("area"), arg("sigma_e"));
  m.mutate("init_probes", [](std::string probes) {
    boost::trim(probes);
    boost::to_lower(probes);
    init_probes(probes);
  }, arg("possible_probes"));
  m.mutate("init_binning", &init_binning_real_space,
      arg("ntheta_bins"), arg("theta_min_arcmin"), arg("theta_max_arcmin"));
  m.mutate("init_binning_fourier", &init_binning_fourier, py::kw_only(),
      arg("nells"), arg("lmin"), arg("lmax"), arg("lmax_shear") = -1);
  m.mutate("init_binning_fourier_ells", [](py::handle ells, int cut) {
    init_binning_fourier_ells(owned_column(ells, "ells"), cut);
  }, arg("ells"), arg("lmax_shear") = -1);

  m.mutate("init_adopt_limber_gg", &init_adopt_limber_gg,
        arg("adopt_limber_gg"));
  // The redshift-space distortion (RSD) term of galaxy clustering, in
  // every clustering spectrum, autos and cross pairs: 1 keeps it (the
  // value initial_setup restores), 0 removes it. Galaxy-shear spectra
  // never carry it.
  //
  // The native setter rejects values outside 0 or 1 and disabling RSD
  // while nonlinear Kaiser rows are on. The standalone wheel binds no
  // nonlinear Kaiser setter, so that flag stays 0 here.
  //
  // As a mutator, a call that succeeds also marks every cached table out
  // of date (invalidate_tables). The C setter alone keeps Ntable.random:
  // there, only the three clustering caches that store the switch in
  // their keys rebuild.
  m.mutate("init_include_RSD_GG", &init_include_RSD_GG, arg("include_RSD_GG"),
     "Galaxy clustering RSD (autos and cross pairs): 1 (default) or 0.");
  m.def("get_include_RSD_GG", &get_include_RSD_GG,
        "Return the galaxy clustering RSD switch, 1 (default) or 0.");
  m.mutate("init_adopt_limber_gs", &init_adopt_limber_gs,
        arg("adopt_limber_gs"));
  m.mutate("init_adopt_limber_ss", &init_adopt_limber_ss,
        arg("adopt_limber_ss"));
  m.def("get_adopt_limber_ss", &get_adopt_limber_ss);
  m.mutate("init_nonlimber_zmax", &init_nonlimber_zmax, arg("zmax") = 4.);
  m.def("get_nonlimber_zmax", []() { return Ntable.NL_zmax; });
  m.mutate("init_ntable_lmax", &init_ntable_lmax, arg("lmax"),
      "Set the highest multipole for real-space projections.");
  m.mutate("init_lmax_nonlimber", &init_lmax_nonlimber, arg("lmax"));
  m.mutate("init_nonlimber_tolerance", &init_nonlimber_tolerance,
      arg("gg_tol") = 0.002, arg("gs_tol") = 0.01);
  m.mutate("init_nonlimber_tolerance_ss", &init_nonlimber_tolerance_ss,
      arg("ss_tol") = 0.0);
  m.def("get_nonlimber_tolerance_ss", &get_nonlimber_tolerance_ss);
  m.mutate("init_lowrank_nonlimber_gg", &init_lowrank_nonlimber_gg,
      arg("flag") = 0, arg("nrank") = 5, arg("lmax") = 150);
}

// ---------------------------------------------------------------------------
// Register the redshift samples, all as mutators:
//   - n(z) reader options and the bin counts (init_*_sample_size). A new
//     lens count must still contain every installed gg cross pair;
//   - the n(z) tables (set_source_sample, set_lens_sample; see histogram),
//     which need a model setup first;
//   - the pair lists init_ggl_exclude and init_gg_cross_pairs (see pairs);
//   - per-bin source photo-z shifts and shear calibration M, and the lens
//     photo-z shifts with optional stretches (positive).
//
// Parameters:
//   target - the pip module
// ---------------------------------------------------------------------------
void bind_samples(py::module_& target)
{
  standalone::guarded_scope m{target};
  m.mutate("init_photoz_conventions", &init_photoz_conventions,
      arg("interpolation_type"), arg("zmid_convention"));
  m.mutate("init_photoz_histogram_akima", &init_photoz_histogram_akima,
      arg("enabled"), arg("preparation_factor") = 3);
  m.mutate("init_source_sample_size", &set_source_sample_size,
        arg("Ntomo"));
  m.mutate("init_lens_sample_size", [](int n) {
    for (int pair = 0; pair < gg_cross_npairs; ++pair) {
      require(gg_cross_j[pair] < n,
              "Installed gg cross pair exceeds the new lens bin count");
    }
    set_lens_sample_size(n);
  }, arg("Ntomo"));
  m.mutate("set_source_sample", [](py::handle x) {
    standalone::accuracy();
    install_source_sample(histogram(x, true));
  }, arg("nofz"));
  m.mutate("set_lens_sample", [](py::handle x) {
    standalone::accuracy();
    install_lens_sample(histogram(x, false));
  }, arg("nofz"));
  m.mutate("init_ntomo_powerspectra", &init_ntomo_powerspectra);
  m.mutate("init_ggl_exclude", [](py::handle x) { init_ggl_exclude(pairs(x)); },
        arg("ggl_exclude"));
  m.mutate("init_gg_cross_pairs", [](py::handle x) { init_gg_cross_pairs(pairs(x)); },
        arg("pairs_flat"));
  m.mutate("set_nuisance_shear_photoz", [](py::handle x) {
    set_nuisance_shear_photoz(per_bin(x, "bias", redshift.shear_nbin));
  }, arg("bias"));
  m.mutate("set_nuisance_shear_calib", [](py::handle x) {
    set_nuisance_shear_calib(per_bin(x, "M", redshift.shear_nbin));
  }, arg("M"));
  m.mutate("set_nuisance_clustering_photoz", [](py::handle bias, py::handle stretch) {
    arma::vec b = lens_values(bias, "bias");
    if (!stretch.is_none()) {
      arma::vec s = lens_values(stretch, "stretch");
      require(0 < s.min(), "Photo-z stretches must be positive");
      set_nuisance_clustering_photoz_stretch(s);
    }
    set_nuisance_clustering_photoz(b);
  }, arg("bias"), arg("stretch") = py::none(),
     "Set the photo-z shift and, if given, the stretch of each lens bin. "
     "stretch = None keeps the stretches of the previous call (1 after "
     "initial_setup).");
}

// ---------------------------------------------------------------------------
// Register the galaxy bias and intrinsic-alignment (IA) models and their
// parameters, all as mutators:
//   - the HOD and halo-model IA switches, the IA model (init_IA) and the
//     bias model codes (init_bias);
//   - set_nuisance_ia: the IA amplitudes A1, A2 and B_TA;
//   - set_nuisance_bias and set_nuisance_bias_tidal: one value per lens
//     bin of b1, b2, magnification bias, b3nl and bK, and in the tidal
//     form also bs2. Their docstrings give the rules for bs2.
// The C++ setters check the values against the selected models.
//
// Parameters:
//   target - the pip module
// ---------------------------------------------------------------------------
void bind_nuisance(py::module_& target)
{
  standalone::guarded_scope m{target};
  m.mutate("init_include_HOD_GX", &init_include_HOD_GX, arg("include_HOD_GX"));
  m.mutate("init_include_halo_IA", &init_include_halo_IA, arg("include_halo_IA"));
  m.mutate("init_IA", &init_IA_fastpt,
      arg("ia_model"), arg("ia_redshift_evolution"), arg("ia_code"));
  m.mutate("set_nuisance_ia", [](py::handle a1, py::handle a2, py::handle bta) {
    arma::vec x = owned_column(a1, "A1");
    arma::vec y = owned_column(a2, "A2");
    arma::vec b = owned_column(bta, "B_TA");
    set_nuisance_IA(x, y, b);
  }, arg("A1"), arg("A2"), arg("B_TA"));
  m.mutate("init_bias", [](py::handle model) {
    init_bias(owned_column(model, "bias_model"));
  }, arg("bias_model"));
  m.mutate("set_nuisance_bias", [](py::handle b1, py::handle b2, py::handle mag,
                               py::handle b3, py::handle k) {
    const arma::vec linear = lens_values(b1, "B1");
    const arma::vec quadratic = lens_values(b2, "B2");
    const arma::vec magnification = lens_values(mag, "B_MAG");
    const arma::vec third = lens_values(b3, "B3nl");
    const arma::vec nonlocal = lens_values(k, "BK");
    set_nuisance_bias_fastpt(linear, quadratic, magnification, third, nonlocal);
  }, py::kw_only(),
      arg("B1"), arg("B2"), arg("B_MAG"), arg("B3nl"), arg("BK"),
     "Per-bin galaxy bias with the tidal bias bs2 derived from entry i of "
     "B1 as bs2 = -(4/7)(b1 - 1). b1 codes 3 (growth) and 4 (power law) "
     "have no b1 per bin, so with the one-loop terms active (b2 from b1, "
     "or a nonzero B2 entry) they raise ValueError: set the bs2 code "
     "(third entry of bias_model) to 1, or pass bs2 per bin through "
     "set_nuisance_bias_tidal. With the one-loop terms off, nothing reads "
     "bs2. Code 4 requires at least two lens bins. B1[0] sets the "
     "amplitude and B1[1] the exponent.");
  m.mutate("set_nuisance_bias_tidal", [](py::handle b1, py::handle b2, py::handle s2,
                                     py::handle mag, py::handle b3, py::handle k) {
    const arma::vec linear = lens_values(b1, "B1");
    const arma::vec quadratic = lens_values(b2, "B2");
    const arma::vec tidal = lens_values(s2, "BS2");
    const arma::vec magnification = lens_values(mag, "B_MAG");
    const arma::vec third = lens_values(b3, "B3nl");
    const arma::vec nonlocal = lens_values(k, "BK");
    set_nuisance_bias_fastpt_tidal(linear, quadratic, tidal,
                                  magnification, third, nonlocal);
  }, py::kw_only(),
      arg("B1"), arg("B2"), arg("BS2"), arg("B_MAG"), arg("B3nl"), arg("BK"),
     "Per-bin galaxy bias with a free tidal bias BS2, valid with every b1 "
     "code, 3 and 4 included. It needs the bs2 code 0 (one bs2 per bin): "
     "with code 1 the prediction derives bs2 from b1 and would ignore "
     "BS2. The library records that BS2 is free, so a later init_bias "
     "keeps the free values. A nonzero BS2 also needs the one-loop terms "
     "(b2 from b1, or a nonzero B2 entry), or bs2 would never be read. "
     "Code 4 requires at least two lens bins. B1[0] sets the amplitude "
     "and B1[1] the exponent.");
}

// ---------------------------------------------------------------------------
// Imported FAST-PT spectra use row-major storage. The final two rows
// contain k and the linear spectrum in each table. The input is a 2-D
// array of shape (rows, n), or a flat array already in row-major order;
// set_IA_PS and set_bias_PS check its length.
// ---------------------------------------------------------------------------
arma::vec spectra(
    py::handle input,  // FAST-PT table from Python
    arma::uword rows,  // table rows: 12 for IA, 8 for galaxy bias
    int n)             // number of k nodes per row
{
  if (2 == real_numeric_array(input, "PS").ndim()) {
    arma::mat a = owned_matrix(input, "PS");
    require(n >= 0 && a.n_rows == rows && a.n_cols == static_cast<arma::uword>(n),
            "Incorrect FAST-PT matrix shape");
    return arma::vectorise(a.t());
  }
  return owned_column(input, "PS");
}
// The native parser and HDF5 loader use fatal error paths. Check the
// standalone inputs first, including the same family names and aliases.
// Validate the library before the C reader releases the current grid.
// Each open HDF5 handle is closed even when a Python exception is raised.
//
// BaryonH5Handle owns one HDF5 identifier and closes it in its destructor.
// A negative identifier (a failed open) raises ValueError at once.
class BaryonH5Handle {
public:
  BaryonH5Handle(
      hid_t id,                  // identifier from an HDF5 open or create
      herr_t (*close)(hid_t),    // the matching HDF5 close function
      const std::string& what)   // object name for the error message
      : id_(id), close_(close)
  {
    if (0 > id_) {
      throw py::value_error("Cannot open HDF5 " + what);
    }
  }
  ~BaryonH5Handle() { close_(id_); }
  BaryonH5Handle(const BaryonH5Handle&) = delete;
  BaryonH5Handle& operator=(const BaryonH5Handle&) = delete;
  operator hid_t() const { return id_; }
private:
  hid_t id_;                // the HDF5 identifier
  herr_t (*close_)(hid_t);  // function that closes it
};

// ---------------------------------------------------------------------------
// Silence the automatic HDF5 error printout for one scope, so a failed
// open reaches Python only as ValueError. The destructor restores the
// caller's handler.
// ---------------------------------------------------------------------------
class BaryonH5Errors {
public:
  BaryonH5Errors()
  {
    saved_ = 0 <= H5Eget_auto2(H5E_DEFAULT, &handler_, &data_) &&
             0 <= H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
  }
  ~BaryonH5Errors()
  {
    if (saved_) {
      H5Eset_auto2(H5E_DEFAULT, handler_, data_);
    }
  }
  BaryonH5Errors(const BaryonH5Errors&) = delete;
  BaryonH5Errors& operator=(const BaryonH5Errors&) = delete;
private:
  H5E_auto2_t handler_ = nullptr;  // caller's error handler
  void* data_ = nullptr;           // caller's handler data
  bool saved_ = false;             // true when the handler was replaced
};

// ---------------------------------------------------------------------------
// Read the node count of a baryon axis from an integer attribute of its
// dataset. Refused (ValueError): an attribute that is missing or not a
// single value, a value that is not a whole number, or a count below 2.
// ---------------------------------------------------------------------------
int baryon_axis_count(
    hid_t dataset,             // open axis dataset
    const char* attribute,     // name of the count attribute
    const std::string& name)   // dataset path for the error messages
{
  const BaryonH5Handle count_attr(H5Aopen(dataset, attribute, H5P_DEFAULT),
      H5Aclose, name + "/" + attribute);
  const BaryonH5Handle space(H5Aget_space(count_attr), H5Sclose,
      name + " count dataspace");
  int count = 0;
  double exact = 0.0;
  if (1 != H5Sget_simple_extent_npoints(space) ||
      0 > H5Aread(count_attr, H5T_NATIVE_INT, &count) ||
      0 > H5Aread(count_attr, H5T_NATIVE_DOUBLE, &exact) ||
      2 > count || exact != static_cast<double>(count)) {
    throw py::value_error("Invalid HDF5 axis count in " + name);
  }
  return count;
}

// Read using the same float conversion as baryons.c, in bounded blocks
// rather than retaining a second full grid. In particular, a finite
// double that overflows on conversion to float must be rejected here.
enum class BaryonValueKind { redshift, logk, ratio };

// ---------------------------------------------------------------------------
// Check the shape and values of one baryon dataset, 16384 values at a time.
//   - redshift: finite z > -1, with z strictly decreasing (the scale factor
//     1/(1 + z) strictly increasing);
//   - logk: finite and strictly increasing;
//   - ratio: finite log power ratios.
// Throws ValueError.
// ---------------------------------------------------------------------------
void validate_baryon_values(
    hid_t dataset,             // open HDF5 dataset
    int rows,                  // expected length of axis 0
    int columns,               // expected length of axis 1; 0 for a 1-D axis
    const std::string& name,   // dataset path for the error messages
    BaryonValueKind kind)      // kind of values, which selects the checks
{
  const BaryonH5Handle space(H5Dget_space(dataset), H5Sclose, name + " dataspace");
  const int rank = 0 == columns ? 1 : 2;
  hsize_t dims[2] = {};
  if (H5Sget_simple_extent_ndims(space) != rank ||
      H5Sget_simple_extent_dims(space, dims, nullptr) != rank ||
      dims[0] != static_cast<hsize_t>(rows) ||
      (2 == rank && dims[1] != static_cast<hsize_t>(columns))) {
    throw py::value_error("Invalid HDF5 dataset shape for " + name);
  }
  const hsize_t width = 1 == rank ? 1 : dims[1];
  const size_t max_points = std::numeric_limits<size_t>::max()/sizeof(double);
  if (width > max_points || dims[0] > max_points/width) {
    throw py::value_error("HDF5 dataset is too large for the native interpolation grid");
  }

  constexpr hsize_t block = 16384;
  std::array<float, block> values;
  const hsize_t column_block = std::min(width, block);
  const hsize_t row_block = block/column_block;
  double previous = -std::numeric_limits<double>::infinity();
  for (hsize_t row = 0; row < dims[0]; row += row_block) {
    for (hsize_t column = 0; column < width; column += column_block) {
      const hsize_t offset[2] = {row, column};
      const hsize_t count[2] = {
        std::min(row_block, dims[0]-row),
        std::min(column_block, width-column)
      };
      const hsize_t size = count[0]*count[1];
      if (H5Sselect_hyperslab(space, H5S_SELECT_SET, offset, nullptr,
                             count, nullptr) < 0) {
        throw py::value_error("Cannot select values in HDF5 " + name);
      }
      const BaryonH5Handle memory(H5Screate_simple(1, &size, nullptr),
          H5Sclose, name + " memory dataspace");
      if (H5Dread(dataset, H5T_NATIVE_FLOAT, memory, space, H5P_DEFAULT,
                  values.data()) < 0) {
        throw py::value_error("Cannot read HDF5 " + name);
      }
      for (hsize_t i = 0; i < size; ++i) {
        const float value = values[i];
        if (BaryonValueKind::ratio == kind) {
          if (!std::isfinite(value)) {
            throw py::value_error("Nonfinite baryon log-power ratio in HDF5 " + name);
          }
          continue;
        }
        const bool redshift = BaryonValueKind::redshift == kind;
        if (!std::isfinite(value) || (redshift && !(value > -1.0f))) {
          throw py::value_error("Nonfinite or invalid coordinate in HDF5 " + name);
        }
        const double coordinate = redshift ?
            1.0/(1.0 + static_cast<double>(value)) : static_cast<double>(value);
        if (!std::isfinite(coordinate) || !(coordinate > previous)) {
          throw py::value_error(redshift ?
              "Baryon snapshot redshifts must strictly decrease" :
              "Baryon log-k grid must strictly increase");
        }
        previous = coordinate;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Open one axis dataset of a baryon library, read its node count and check
// its values. Returns the node count.
// ---------------------------------------------------------------------------
int validate_baryon_axis(
    hid_t file,                // open HDF5 file
    const std::string& name,   // dataset path, /<family>/zBins or logkBins
    const char* count_name,    // count attribute, Na_bins or Nk_bins
    bool redshift)             // true for the redshift axis
{
  const BaryonH5Handle dataset(H5Dopen2(file, name.c_str(), H5P_DEFAULT),
      H5Dclose, name);
  const int count = baryon_axis_count(dataset, count_name, name);
  validate_baryon_values(dataset, count, 0, name,
      redshift ? BaryonValueKind::redshift : BaryonValueKind::logk);
  return count;
}

// ---------------------------------------------------------------------------
// Python init_baryons_contamination: select a baryonic power-ratio
// scenario. sim names a simulation family and a tag, for example
// BAHAMAS-2 (parsed by get_baryon_sim_name_and_tag).
//   - path None: a built-in scenario; TNG100, HzAGN, mb2, illustris and
//     eagle have tag 1, owls_AGN and BAHAMAS tags 1 to 3;
//   - path given: an HDF5 library with the datasets /<family>/zBins,
//     /<family>/logkBins and /<family>/logPkR/sim<tag>. Every axis and
//     ratio is checked before init_baryons_contamination releases the
//     current grid.
// Refused (ValueError): an unknown or malformed label, a missing file,
// HDF5 paths of 1000 characters or more, and invalid axes or values.
// ---------------------------------------------------------------------------
void initialize_baryon_scenario(
    std::string sim,    // simulation label
    py::object path)    // HDF5 library file, or None for built-in tables
{
  require(sim.find('\0') == std::string::npos, "Invalid simulation label");
  const auto& [name, tag] = get_baryon_sim_name_and_tag(std::move(sim), true);
  require(!name.empty() && 0 <= tag, "Expected simulation name and nonnegative tag");
  const std::string canonical = name + "-" + std::to_string(tag);
  if (path.is_none()) {
    static const std::set<std::string> models = {"TNG100", "HzAGN", "mb2",
      "illustris", "eagle", "owls_AGN", "BAHAMAS"};
    require(models.contains(name) && 1 <= tag &&
            tag <= ("owls_AGN" == name || "BAHAMAS" == name ? 3 : 1),
            "Unknown built-in baryon scenario");
    init_baryons_contamination(canonical);
    return;
  }

  const std::string file = path.cast<std::string>();
  std::error_code error;
  require(file.find('\0') == std::string::npos &&
      std::filesystem::is_regular_file(file, error), "Missing baryon library");
  const std::string root = "/" + name;
  const std::string z_name = root + "/zBins";
  const std::string k_name = root + "/logkBins";
  const std::string r_name = root + "/logPkR/sim" + std::to_string(tag);
  require(std::max({z_name.size(), k_name.size(), r_name.size()}) < 1000,
          "Baryon scenario name exceeds the native HDF5 path limit");
  // Keep the checked file open for reading across the native load.
  // No global baryon state is changed by the validation.
  const BaryonH5Errors quiet_errors;
  const BaryonH5Handle h5file(H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT),
      H5Fclose, file);
  const int na = validate_baryon_axis(h5file, z_name, "Na_bins", true);
  const int nk = validate_baryon_axis(h5file, k_name, "Nk_bins", false);
  const BaryonH5Handle ratio(H5Dopen2(h5file, r_name.c_str(), H5P_DEFAULT),
      H5Dclose, r_name);
  validate_baryon_values(ratio, nk, na, r_name, BaryonValueKind::ratio);
  init_baryons_contamination(canonical, file);
}
} // namespace

// ---------------------------------------------------------------------------
// Register the survey settings, samples and nuisance parameters
// (bind_sampling, bind_samples, bind_nuisance), then the FAST-PT tables
// computed in Python and the baryon scenarios. All are mutators:
//   - set_IA_PS and set_bias_PS take a table of 12 (IA) or 8 (bias) rows
//     of N values (see spectra), with k in h/Mpc and P in (Mpc/h)^3;
//   - init_baryons_contamination, see initialize_baryon_scenario;
//   - reset_bary_struct removes the baryon scenario and draws a new
//     cosmology.random.
//
// Parameters:
//   target - the pip module
// ---------------------------------------------------------------------------
void bind_standalone_samples(py::module_& target)
{
  standalone::guarded_scope m{target};
  bind_sampling(target);
  bind_samples(target);
  bind_nuisance(target);
  m.mutate("set_IA_PS", [](py::handle ps, double lo, double hi, double cutoff, int n) {
    set_IA_PS(spectra(ps, 12, n), lo, hi, cutoff, n);
  }, py::kw_only(),
      arg("PS"), arg("kmin"), arg("kmax"), arg("cutoff"), arg("N"));
  m.mutate("set_bias_PS", [](py::handle ps, double lo, double hi, double cutoff,
                          double sigma4, int n) {
    set_bias_PS(spectra(ps, 8, n), lo, hi, cutoff, sigma4, n);
  }, py::kw_only(),
      arg("PS"), arg("kmin"), arg("kmax"), arg("cutoff"), arg("sigma4"), arg("N"));
  m.mutate("init_baryons_contamination", &initialize_baryon_scenario,
      arg("sim"), arg("allsims") = py::none(),
      "Install a built-in or HDF5 baryonic power-ratio scenario.");
  m.mutate("reset_bary_struct", []() {
    reset_bary_struct();
    cosmology.random = RandomNumber::get_instance().get();
  });
}
} // namespace cosmolike_interface
