#include <carma.h>
#include <armadillo>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <string_view>
#define SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_DEBUG
#include <spdlog/spdlog.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "cosmolike/basics.h"
#include "cosmolike/bias_wrapper.hpp"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/pt_cfastpt.h"
#include "cosmolike/pt_cfastpt_interface.hpp"
#include "cosmolike/pt_cfastpt_wrapper.hpp"
#include "cosmolike/interactive_failure.hpp"
#include "cosmolike/structs.h"
#include "cosmolike/standalone/bindings_standalone.hpp"
#include "cosmolike/standalone/checks_standalone.hpp"


// ---------------------------------------------------------------------------
// Python access to the C-FAST-PT tables of pt_cfastpt.c: the native
// output tables, the raw IA kernels and the IA templates at one scale
// factor. bind_pt_cfastpt registers them in every survey module and, with
// interactive = true, in the pip module _cosmolike_core.
//
// "Rejected" below means fail_interactive (interactive_failure.hpp):
//   - the pip module raises a Python ValueError;
//   - a survey module logs the message and exits with status 1.
// In the pip module the bindings first run C++ checks that throw
// ValueError or RuntimeError, so most bad requests stop there.
//
// Units: pt_cfastpt.c works in code units, k in (c/H0)^-1 and P in
// (c/H0)^3. The native tables convert to h/Mpc and (Mpc/h)^3; the
// templates keep code units.
// ---------------------------------------------------------------------------
namespace py = pybind11;
namespace cosmolike_interface
{
namespace
{
// These names follow the FPTIA_*, FPTBIAS_* and FPTKAISER_* row enums
// in pt_cfastpt.h. The spectra precede k and P_lin in all three tables.
constexpr const char* ia_names[FPTIA_NROWS] = {
    "tt_E", "tt_B", "ta_dE1", "ta_dE2", "ta_0E0E", "ta_0B0B",
    "mix_A", "mix_B", "mix_DEE", "mix_DBB", "k", "P_lin"
  };
constexpr const char* bias_names[FPTBIAS_NROWS] = {
    "P_d1d2", "P_d2d2", "P_d1s2", "P_d2s2", "P_s2s2", "P_d1p3",
    "k", "P_lin"
  };
constexpr const char* kaiser_names[FPTKAISER_NROWS] = {
    "P22_dt", "P22_tt", "P13_d", "P13_t", "k", "P_lin"
  };

// Reject a table request before a linear matter power spectrum is
// installed: C-FAST-PT convolves P_lin(k).
//
// Parameters:
//   caller - name of the calling wrapper, for the message
void require_linear_power(std::string_view caller)
{
  if (NULL == cosmology.lnPL) {
    fail_interactive("{} requires an installed linear power spectrum",
                     caller);
  }
}

// coverH0^3: the factor that turns a power spectrum in (c/H0)^3 code
// units into (Mpc/h)^3.
double power_unit()
{
  const double c = cosmology.coverH0;
  return c*c*c;
}

// Copy the output rows into Python-owned arrays. pt_cfastpt.c uses
// dimensionless code units, whereas the Python FAST-PT producers use
// k / coverH0 and P * coverH0^3 (see pt_cfastpt_interface.cpp).
//
// Parameters:
//   table - FAST-PT table; table.tab[row] holds table.N values
//   names - dict key of each row, nrows entries
//   nrows - number of rows to copy
//   k_row - the wavenumber row, converted to h/Mpc; every other row is
//           a power spectrum, converted to (Mpc/h)^3
//
// Returns:
//   dict of one float64 array of length N per row name, plus N, units_k
//   and units_P. Each array is a copy, so a later rebuild of the table
//   does not change it.
py::dict copy_table(
    const FPT& table,
    const char* const* names,
    const int nrows,
    const int k_row
  )
{
  py::dict result;
  for (int row=0; row<nrows; row++) {
    py::array_t<double> values(table.N);
    double* const data = values.mutable_data();
    const double scale = row == k_row ? 1.0/cosmology.coverH0 : power_unit();
    for (int i=0; i<table.N; i++) {
      data[i] = scale*table.tab[row][i];
    }
    result[names[row]] = values;
  }
  result["N"] = table.N;
  result["units_k"] = "h/Mpc";
  result["units_P"] = "(Mpc/h)^3";
  return result;
}
}  // namespace

// ---------------------------------------------------------------------------
// NATIVE FAST-PT TABLES
// ---------------------------------------------------------------------------

// A native rebuild can replace a Python-installed table and revoke its
// read permission. The caller must resend with set_IA_PS/set_bias_PS
// before using IA_code = 1 again. All returned rows are snapshots that
// outlive any subsequent table rebuild.
//
// When N_int differs from N, the spectra have been regridded, and P_lin
// has been evaluated directly at the output grid nodes.
//
// get_cfastpt_IA_table_cpp builds or reuses the native IA table at a = 1
// (get_FPT_IA, rebuilt when the cosmology or Ntable changes) and copies
// it. A request without a linear power table is rejected.
//
// Returns:
//   dict of the ten IA spectra, k and P_lin (float64 arrays of length N,
//   in h/Mpc and (Mpc/h)^3), with N, N_int, units_k, units_P and
//   k_cutoff in h/Mpc
py::dict get_cfastpt_IA_table_cpp()
{
  static constexpr std::string_view fname = "get_cfastpt_IA_table_cpp";
  require_linear_power(fname);
  get_FPT_IA();
  py::dict result = copy_table(FPTIA, ia_names, FPTIA_NROWS, FPTIA_K);
  result["N_int"] = FPTIA.N_int;
  result["k_cutoff"] = FPTIA.k_cutoff/cosmology.coverH0;
  return result;
}

// The same for the galaxy-bias table (get_FPT_bias): the six bias
// templates, k and P_lin, plus sigma4 in (Mpc/h)^3.
py::dict get_cfastpt_bias_table_cpp()
{
  static constexpr std::string_view fname = "get_cfastpt_bias_table_cpp";
  require_linear_power(fname);
  get_FPT_bias();
  py::dict result = copy_table(FPTbias, bias_names, FPTBIAS_NROWS, FPTBIAS_K);
  result["N_int"] = FPTbias.N_int;
  result["k_cutoff"] = FPTbias.k_cutoff/cosmology.coverH0;
  result["sigma4"] = FPTbias.sigma4*power_unit();
  return result;
}

// The same for the nonlinear Kaiser velocity templates (get_FPT_kaiser),
// without k_cutoff.
py::dict get_cfastpt_kaiser_table_cpp()
{
  static constexpr std::string_view fname = "get_cfastpt_kaiser_table_cpp";
  require_linear_power(fname);
  get_FPT_kaiser();
  py::dict result = copy_table(FPTkaiser, kaiser_names, FPTKAISER_NROWS,
                               FPTKAISER_K);
  result["N_int"] = FPTkaiser.N_int;
  return result;
}

// ---------------------------------------------------------------------------
// The IA P13 radial kernels before the convolution tilt. The offsets are
// r = q/k = exp(-(i-Nk+1)*dlnk); delta_e2 = 224*r^3*(Z2(r)-10/21),
// and mix_b = r^3*(Z1(r)-29/315)/2, in the conventions of Blazek et al.
// (2019). The kernels' finite midpoint limits and far-tail expansions
// come directly from fpt_ia_kernels.
//
// Parameters:
//   Nk   - number of nodes of the ln k grid, 2 <= Nk <= INT_MAX/3
//   dlnk - spacing of that grid in ln k, finite and > 0
// The grid must span 3 <= (Nk-1)*dlnk <= 700; other grids are rejected.
//
// Returns:
//   dict of three float64 arrays of length 2*Nk-1: k_ratio = q/k and the
//   dimensionless kernels delta_e2 and mix_b
// ---------------------------------------------------------------------------
py::dict get_cfastpt_IA_kernels_cpp(
    const int Nk,
    const double dlnk
  )
{
  static constexpr std::string_view fname = "get_cfastpt_IA_kernels_cpp";
  // Match the native helper's integer bound and log-span
  // preconditions before allocating the outputs.
  if (2 > Nk || INT_MAX/3 < Nk || !std::isfinite(dlnk) ||
      0.0 >= dlnk || 3.0/dlnk > Nk-1 || (Nk-1)*dlnk > 700.0) {
    fail_interactive("{}: invalid log-k grid "
                     "(Nk = {}, dlnk = {})", fname, Nk, dlnk);
  }
  py::array_t<double> k_ratio(2*Nk-1);
  py::array_t<double> delta_e2(2*Nk-1);
  py::array_t<double> mix_b(2*Nk-1);
  fpt_ia_kernels(Nk, dlnk, k_ratio.mutable_data(), delta_e2.mutable_data(),
                 mix_b.mutable_data());

  py::dict result;
  result["k_ratio"] = k_ratio;
  result["delta_e2"] = delta_e2;
  result["mix_b"] = mix_b;
  return result;
}

// ---------------------------------------------------------------------------
// IA templates at a single scale factor, read from the active producer's
// table. Match the interpol1d convention in FPT_bias_templates_cpp for
// parity between the two diagnostics: linear interpolation in ln k,
// zero outside krange, and the last sample held over the final grid
// interval. The projected IA LERP paths in cosmo2D.c instead clamp that
// final interval to the penultimate sample.
//
// Validation, each failure rejected: k nonempty, finite and > 0; a
// growth table, and a linear power table for the native backend
// (IA_code = 0); 0 < a <= 1 with 1/a finite. With IA_code = 1 and no
// installed Python table, FPT_IA_tables ends the process; the pip
// binding checks that first.
//
// Parameters:
//   k - wavenumbers in (c/H0)^-1
//   a - scale factor
//
// Returns:
//   dict of the ten IA spectra in (c/H0)^3, each D(a)^4 times the table
//   value, as an (n, 1) array
// ---------------------------------------------------------------------------
py::dict FPT_IA_templates_cpp(
    const arma::Col<double> k,
    const double a
  )
{
  static constexpr std::string_view fname = "FPT_IA_templates_cpp";
  if (k.is_empty() || !k.is_finite() || 0.0 >= k.min()) {
    fail_interactive("{} requires finite positive k", fname);
  }
  if (NULL == cosmology.G ||
      (0 == nuisance.IA_code && NULL == cosmology.lnPL)) {
    fail_interactive(
        "{} needs growth and a linear power input", fname);
  }
  if (!(0.0 < a && 1.0 >= a) || !std::isfinite(1.0/a)) {
    fail_interactive("{}: a = {} outside 0 < a <= 1", fname, a);
  }
  FPT_IA_tables();

  const double lnkmin = log(FPTIA.krange[RANGE_MIN]);
  const double lnkmax = log(FPTIA.krange[RANGE_MAX]);
  const double dlnk = (lnkmax - lnkmin)/FPTIA.N;
  const double D = growfac(a);
  const double D4 = D*D*D*D;

  py::dict result;
  for (int t=0; t<FPTIA_NSPECTRA; t++) {
    arma::Col<double> P(k.n_elem, arma::fill::zeros);
    for (arma::uword i=0; i<k.n_elem; i++) {
      const double lnk = log(k(i));
      if (lnk >= lnkmin && lnk <= lnkmax) {
        P(i) = D4*interpol1d(FPTIA.tab[t], FPTIA.N, lnkmin, lnkmax,
                             dlnk, lnk);
      }
    }
    result[ia_names[t]] = carma::col_to_arr(P);
  }
  return result;
}

// A notebook can request templates before installing the power tables.
// The pip bindings call this preflight first, so the request raises
// std::runtime_error (Python RuntimeError) instead of ending the process
// in C. It requires:
//   - initialize() has run (standalone::accuracy);
//   - a finite coverH0 > 0, FPTboost >= 0, FPT_refinement >= 1, and a
//     FAST-PT grid that valid_fpt_grid accepts;
//   - when need_linear_power is true, a linear power table with at least
//     two k and two z nodes.
//
// Parameters:
//   need_linear_power - true when the native backend will convolve P_lin
static void check_fastpt_inputs(bool need_linear_power)
{
  standalone::accuracy();
  if (!(0.0 < cosmology.coverH0) || !std::isfinite(cosmology.coverH0) ||
      0 > Ntable.FPTboost || 1 > Ntable.FPT_refinement ||
      !valid_fpt_grid(Ntable.FPT_internal_accuracy_boost, Ntable.FPTboost,
                      Ntable.FPT_refinement)) {
    throw std::runtime_error("Initialize cosmology and the FAST-PT grid first");
  }
  if (need_linear_power &&
      (!cosmology.lnPL || 2 > Ntable.lnPL_nk || 2 > Ntable.lnPL_nz)) {
    throw std::runtime_error("Install linear matter power first");
  }
}

// ---------------------------------------------------------------------------
// Shared pybind11 bindings, with the existing bias signature preserved.
//
// Registers init_cfastpt_diagnostic_grid, the three native table
// readers, get_cfastpt_IA_kernels, FPT_IA_templates and
// FPT_bias_templates.
//
// Parameters:
//   module      - the Python module that receives the functions
//   interactive - false in survey modules; true in the pip module, which
//                 adds the C++ checks below so that a bad request raises
//                 an exception instead of ending the process
//
// Interactive mode:
//   - the table readers first run check_fastpt_inputs(true);
//   - get_cfastpt_IA_kernels repeats the grid test of
//     get_cfastpt_IA_kernels_cpp and raises ValueError;
//   - the template readers run check_fastpt_inputs (with linear power
//     for IA_code = 0), copy k into an owning column (owned_column), and
//     require k > 0, 0 < a <= 1, a growth table and, with IA_code = 1,
//     the installed Python table (ValueError or RuntimeError).
// The COSMOLIKE_PIP_* macros attach the pip thread guard, and for the
// grid setter also the renewal of the table tags after a successful
// call. Survey builds define them empty.
// ---------------------------------------------------------------------------
void bind_pt_cfastpt(py::module_& module, bool interactive)
{
  // Notebook users may inspect these tables before constructing a model.
  // Catch setup errors here so a missing input cannot close their session.
  const auto snapshot = [interactive](auto read) {
    return [interactive, read]() {
      if (interactive) {
        check_fastpt_inputs(true);
      }
      return read();
    };
  };
  module.def("init_cfastpt_diagnostic_grid",
      &init_cfastpt_diagnostic_grid,
      "Set the FAST-PT diagnostic grid using a literal internal fraction, "
      "integer output refinement and integer output boost. The setup "
      "fraction is preserved for subsequent global boosts. Refinement "
      "persists until initial_setup or an explicit refinement change "
      "(init_fastpt_refinement(1) where available). DESI global boosts "
      "do not change its FAST-PT grid.",
      py::arg("internal_boost").none(false),
      py::arg("refinement").none(false).noconvert(),
      py::arg("fpt_boost").none(false).noconvert() = 0
    COSMOLIKE_PIP_MUTATOR);
  module.def("get_cfastpt_IA_table",
      snapshot(&get_cfastpt_IA_table_cpp),
      "Native IA output table at a = 1, in h/Mpc and (Mpc/h)^3. "
      "Copies all ten spectra, k, P_lin and grid metadata. "
      "May replace an installed Python IA table; resend with set_IA_PS "
      "before using IA_code = 1 again."
    COSMOLIKE_PIP_TEAM_GUARD);
  module.def("get_cfastpt_bias_table",
      snapshot(&get_cfastpt_bias_table_cpp),
      "Native galaxy-bias output table at a = 1, in h/Mpc and (Mpc/h)^3. "
      "Copies all six raw templates, sigma4, k, P_lin and grid metadata. "
      "P_d1p3 is a fixed precomputed spectrum. May replace an installed "
      "Python bias table; resend with set_bias_PS before IA_code = 1."
    COSMOLIKE_PIP_TEAM_GUARD);
  module.def("get_cfastpt_kaiser_table",
      snapshot(&get_cfastpt_kaiser_table_cpp),
      "Native Kaiser output table at a = 1, in h/Mpc and (Mpc/h)^3."
    COSMOLIKE_PIP_TEAM_GUARD);
  module.def("get_cfastpt_IA_kernels",
      [interactive](int n, double dx) {
        if (interactive && (2 > n || INT_MAX/3 < n || !(0.0 < dx) ||
            3.0/dx > n-1 || (n-1)*dx > 700.0)) {
          throw py::value_error("Invalid log-k grid for IA kernels");
        }
        return get_cfastpt_IA_kernels_cpp(n, dx);
      },
      "Raw IA P13 radial kernels delta_e2 and mix_b before the FFT tilt, "
      "on 2*Nk-1 offsets k_ratio = q/k.",
      py::arg("Nk").none(false).noconvert(),
      py::arg("dlnk").none(false)
    COSMOLIKE_PIP_TEAM_GUARD);
  const auto bind_templates = [&](const char* name, auto read,
                                  auto installed, const char* doc) {
    if (!interactive) {
      module.def(name, read, doc, py::arg("k").none(false),
                 py::arg("a").none(false)
          COSMOLIKE_PIP_TEAM_GUARD);
      return;
    }
    module.def(name, [read, installed](py::handle k, double a) {
      check_fastpt_inputs(!nuisance.IA_code);
      arma::Col<double> x = owned_column(k, "k");
      if (0.0 >= x.min() || !(0 < a && 1 >= a) || !std::isfinite(1.0/a)) {
        throw py::value_error("Expected positive k and 0 < a <= 1");
      }
      if (!cosmology.G || (nuisance.IA_code && !installed())) {
        throw std::runtime_error(
            "Install growth and the selected FAST-PT inputs first");
      }
      return read(std::move(x), a);
    }, doc, py::arg("k"), py::arg("a")
        COSMOLIKE_PIP_TEAM_GUARD);
  };
  bind_templates("FPT_IA_templates", &FPT_IA_templates_cpp,
      &is_FPT_IA_from_python,
      "Ten IA templates from the active backend at many k, one a; "
      "scaled by D(a)^4, k in (c/H0)^-1 and P in (c/H0)^3. "
      "Linear interpolation in ln k, zero outside the table range. Each P "
      "has shape (n, 1): use np.ravel(P) with a k of shape (n,).");
  bind_templates("FPT_bias_templates", &FPT_bias_templates_cpp,
      &is_FPT_bias_from_python,
      "One-loop galaxy-bias templates that the likelihood reads, from the "
      "active backend (IA_code), at many k, one a: dict with P_d1d2, "
      "P_d2d2, P_d1s2, P_d2s2, P_s2s2, P_d1p3 and sigma4, unsubtracted, "
      "scaled by D(a)^4; k in (c/H0)^-1, P in (c/H0)^3; zero outside the "
      "table k range. Each P has shape (n, 1): use np.ravel(P) with a k of "
      "shape (n,).");
}

}  // namespace cosmolike_interface
