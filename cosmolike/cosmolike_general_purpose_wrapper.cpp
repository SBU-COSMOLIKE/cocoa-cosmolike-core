// Standalone Python entry point. All surveys share one set of C tables.
// Only the notebook registration functions below publish predictions.
#include <carma.h>
#include <string_view>
#include "cosmolike/generic_interface.hpp"
#include "cosmolike/standalone_checks.hpp"
#include "cosmolike/standalone_inputs.hpp"
#include "cosmolike/standalone_physics_bindings.hpp"
#include "cosmolike/standalone_survey_bindings.hpp"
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

#include "cosmolike/standalone_threads.hpp"

namespace py = pybind11;
namespace ci = cosmolike_interface;
namespace check = ci::standalone;
namespace cosmolike_interface {
void bind_standalone_optical(py::module_& m);
void bind_standalone_samples(py::module_& m);
}

namespace {
void reset_model()
{
  ci::initial_setup();
  ci::reset_cmb();
  ci::reset_cluster();
  reset_pk_1loop();
  reset_threepcf_core_bridge();
  ci::reset_threepcf_state();
}

// All factors refer to the same setup. Publish the new cache tag only
// once every probe has received its resolution.
void set_accuracy(double boost, int level, double ss, double gs, double gg,
                  double cg, double cc, double cs, double n, double gk,
                  double ks, double kk, std::optional<double> internal)
{
  check::accuracy();
  check::positive(boost, "accuracy_boost");
  if (boost < 1.0 || boost > 1024.0 || boost*Ntable.NL_Nchi_boost > 1024.0 ||
      level < -126 || level > 126) {
    throw py::value_error("Expected a boost in [1,1024] and a level in [-126,126]");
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

// The interpolator indexes uniform pieces directly. Reject a malformed
// axis before a setter replaces any part of the previous cosmology.
void check_grid(const arma::vec& x, const char* name, bool logk = false)
{
  if (x.n_elem < 5 || x.n_elem > INT_MAX || (!logk && 0.0 != x[0])) {
    throw py::value_error(std::string(name) +
        (logk ? " needs at least five nodes" : " needs at least five nodes starting at z = 0"));
  }
  double step = x[1] - x[0];
  int pieces = 1;
  for (arma::uword i = 1; i < x.n_elem; ++i) {
    const double dx = x[i] - x[i-1];
    if (!(dx > 0.0) || !std::isfinite(dx) || !std::isfinite(1.0/dx)) {
      throw py::value_error(std::string(name) + " must be strictly increasing");
    }
    if (std::abs(dx - step) > 1.e-9 * step) {
      step = dx;
      if (logk || ++pieces > MAX_GRID_SEGMENTS) {
        throw py::value_error(std::string(name) +
            (logk ? " must be uniform" : " has too many distinct spacings"));
      }
    }
  }
}

void check_distances(const arma::vec& z, const arma::vec& chi)
{
  check_grid(z, "z_1D");
  if (z.n_elem != chi.n_elem || chi[0] < 0.0 ||
      !chi.is_sorted("strictascend")) {
    throw py::value_error("chi must increase with z and match z_1D in length");
  }
}

std::span<const double> view(const arma::vec& values)
{
  return {values.memptr(), values.n_elem};
}

arma::vec power_table(py::handle value, const char* name,
                      arma::uword nk, arma::uword nz)
{
  // Native row i holds all redshifts at k_i. Armadillo stores columns
  // consecutively, so transpose a 2-D input before flattening.
  if (ci::real_numeric_array(value, name).ndim() == 2) {
    const auto table = ci::owned_matrix(value, name);
    if (table.n_rows != nk || table.n_cols != nz) {
      throw py::value_error(std::string(name) + " needs shape (nk, nz)");
    }
    return arma::vectorise(table.t());
  }
  auto flat = ci::owned_column(value, name);
  if (flat.n_elem != nk * nz) {
    throw py::value_error(std::string(name) + " needs nk * nz entries");
  }
  return flat;
}

void set_cosmology(double om, double h0, py::handle k, py::handle z,
                   py::handle linear, py::handle nonlinear, py::handle G,
                   py::handle zd, py::handle chi, double ob, py::handle zg,
                   double onu, py::handle cb, bool allow_narrow_k_range)
{
  check::positive(om, "omegam");
  check::positive(h0, "H0");
  check::finite(ob, "omegab");
  check::finite(onu, "omegan2");
  if (ob < 0.0 || onu < 0.0 || !(onu / std::pow(h0/100., 2) < om)) {
    throw py::value_error("Expected nonnegative densities with Omega_nu < Omega_m");
  }
  const auto logk = ci::owned_column(k, "log10k_2D");
  const auto zpower = ci::owned_column(z, "z_2D");
  check_grid(logk, "log10k_2D", true);
  check_grid(zpower, "z_2D");
  const double logh = std::log10(h0/100.);
  if (!allow_narrow_k_range &&
      (logk.front() > -4.99-logh+1.e-12 || logk.back() < 2.0-logh-1.e-12)) {
    std::ostringstream error;
    error << "log10k_2D spans [" << logk.front() << ", " << logk.back()
          << "]. Supply log10(k in h/Mpc) covering [" << -4.99-logh
          << ", " << 2.0-logh << "] or set allow_narrow_k_range=True.";
    if (logk.front() >= 0.0) {
      error << " Did you supply linear k instead of log10(k)?";
    }
    throw py::value_error(error.str());
  }
  auto table = [&](py::handle x, const char* name) {
    return power_table(x, name, logk.n_elem, zpower.n_elem);
  };
  const auto plin = table(linear, "lnP_linear");
  const auto pnl = table(nonlinear, "lnP_nonlinear");
  arma::vec pcb;
  if (!cb.is_none()) {
    const auto input = ci::real_numeric_array(cb, "lnP_linear_cb");
    if (input.ndim() != 1 || input.size() != 0) {
      pcb = table(input, "lnP_linear_cb");
    }
  }
  const auto growth = ci::owned_column(G, "G");
  const auto zgrowth = (zg.is_none() || py::len(zg) == 0)
      ? zpower : ci::owned_column(zg, "z_G");
  check_grid(zgrowth, "z_G");
  if (zgrowth.n_elem != growth.n_elem || growth.min() <= 0.0) {
    throw py::value_error("G must be positive with one value per growth redshift");
  }
  const auto zdist = ci::owned_column(zd, "z_1D");
  const auto distance = ci::owned_column(chi, "chi");
  check_distances(zdist, distance);

  ci::set_cosmological_parameters(om, ob, h0, onu);
  ci::set_linear_power_spectrum(view(logk), view(zpower), view(plin));
  ci::set_linear_power_spectrum_cb(view(logk), view(zpower), view(pcb));
  ci::set_non_linear_power_spectrum(view(logk), view(zpower), view(pnl));
  ci::set_growth(view(zgrowth), view(growth));
  ci::set_distances(view(zdist), view(distance));
}
} // namespace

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
  m.mutate("init_nonlimber_accuracy_boost", [](double x) {
    check::accuracy();
    check::positive(x, "nonlimber_boost");
    const double factor = x*Ntable.accuracy_boost;
    if (factor > 1024. || factor*512 < 32.) {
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
  m.mutate("set_distances", [](py::handle z, py::handle chi) {
    const auto x = ci::owned_column(z, "z");
    const auto y = ci::owned_column(chi, "chi");
    check_distances(x, y);
    ci::set_distances(view(x), view(y));
  }, py::arg("z"), py::arg("chi"));

  ci::bind_standalone_samples(target);
  ci::bind_standalone_optical(target);
  ci::bind_standalone_physics(target);
  ci::bind_standalone_surveys(target);
  ci::bind_pt_cfastpt(target, true);
  ci::bind_covariance_spectra_notebook(target);
  ci::bind_covariance_gaussian_notebook(target);
  ci::bind_covariance_nongaussian_notebook(target);
  ci::bind_covariance_cluster_notebook(target);
  auto three = target.def_submodule("threepcf");
  ci::bind_threepcf_notebook(three);
  ci::bind_threepcf_physics_notebook(three);
  ci::bind_threepcf_transform_notebook(three);
  ci::bind_threepcf_covariance_notebook(three);
}
