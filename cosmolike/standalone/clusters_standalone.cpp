#include <string_view>
#include "cosmolike/standalone/bindings_standalone.hpp"
#include "cosmolike/standalone/checks_standalone.hpp"
#include "cosmolike/basics.h"
#include "cosmolike/IA.h"
#include "cosmolike/bias.h"
#include "cosmolike/structs.h"
#include "cosmolike/cluster_data_vector/generic_interface_cluster.hpp"
#include "cosmolike/cluster_data_vector/halo_wrapper_cluster.hpp"
#include "cosmolike/cluster_data_vector/cosmo2D_wrapper_cluster.hpp"
#include "cosmolike/cluster_data_vector/cosmo2D_cluster.h"
#include "cosmolike/cluster_data_vector/halo_cluster.h"
#include "cosmolike/cluster_data_vector/redshift_spline_cluster.h"
#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>

namespace py = pybind11;
// ---------------------------------------------------------------------------
// Cluster functions of the pip module _cosmolike_core: part of the pip
// equivalent of a survey project's interface/interface.cpp (see
// module_standalone.cpp). No survey project compiles this file.
//
// A cluster project's interface.cpp binds the cluster data vector of its
// likelihood. Here a notebook sets the cluster model step by step and
// evaluates single quantities: selection functions, abundances, lensing
// kernels, angular spectra and correlations, and counts. The module has no
// cluster data vector, so w_cc_tomo and w_cg_tomo take limber as an
// argument.
//
// Units: a is the scale factor, k in (c/H0)^-1, masses in M_sun/h with
// lnM = ln M, abundances in (c/H0)^-3. Array results follow the axis order
// of each docstring, for example [theta, richness, cluster bin, source
// bin]. Each function checks the tables it reads before the C call.
// ---------------------------------------------------------------------------
namespace cosmolike_interface
{
namespace
{
// ---------------------------------------------------------------------------
// Refuse an integer option outside [lo, hi]. Throws ValueError.
// ---------------------------------------------------------------------------
void choice(
    int value,                     // option from Python
    int lo,                        // smallest allowed value
    int hi,                        // largest allowed value
    const std::string_view name)   // option name in the error message
{
  if (value < lo || value > hi) {
    throw py::value_error(std::string(name) + " is outside the supported range");
  }
}

// ---------------------------------------------------------------------------
// Require a model setup and the cluster redshift selection of
// set_cluster_zdist. Throws std::runtime_error.
// ---------------------------------------------------------------------------
void cluster_zdist()
{
  standalone::accuracy();
  if (1 > Ntable.nz_fine_sampling_factor) {
    throw std::runtime_error("Initialize the redshift grid first");
  }
  if (0 >= cluster.zdist_nbin || !cluster.zdist_table) {
    throw std::runtime_error("Install the cluster redshift selection first");
  }
}

// ---------------------------------------------------------------------------
// Require the richness bins and a mass-observable relation with a
// positive intrinsic scatter, mor[2] = sigma_int. Throws
// std::runtime_error.
// ---------------------------------------------------------------------------
void cluster_mor()
{
  if (0 >= cluster.richness_nbin || !(0.0 < cluster.mor[2])) {
    throw std::runtime_error("Initialize cluster richness bins and mass-observable relation first");
  }
}

// ---------------------------------------------------------------------------
// Inputs of every cluster calculation: the redshift selection, the
// richness bins and MOR, the background tables through the largest
// cluster redshift, and the inputs of the cold-matter variance at a = 1.
// ---------------------------------------------------------------------------
void cluster_projection()
{
  cluster_zdist();
  cluster_mor();
  standalone::projection();
  standalone::projection_redshift(cluster.zdist_zall[RANGE_MAX]);
  standalone::variance(1.0, 1);
}

// ---------------------------------------------------------------------------
// Inputs of cluster lensing: cluster_projection and the source sample
// with tables through its support. With include_ia = CLUSTER_IA_MATCH the
// IA model must reduce to the NLA amplitude A1: halo-model IA, and TATT
// with a nonzero A2 or B_TA, raise ValueError (include_ia = 2 uses A1
// explicitly). Real space also needs angular bins: five when the Y
// transform is on and the caller applies it.
// ---------------------------------------------------------------------------
void cluster_shear(
    bool realspace = false,   // also check the angular binning
    bool ytransform = false)  // the caller applies the Y transform
{
  cluster_projection();
  standalone::source();
  standalone::projection_redshift(zmax_source_photoz());
  if (CLUSTER_IA_MATCH == cluster.include_ia) {
    if (get_include_halo_IA()) {
      throw py::value_error("Cluster shear does not support halo-model IA");
    }
    if (IA_MODEL_TATT == nuisance.IA_MODEL) {
      const int n = IA_REDSHIFT_EVOLUTION == nuisance.IA
          ? 1 : redshift.shear_nbin;
      for (int i = 0; i < n; ++i) {
        if (0.0 != nuisance.ia[1][i] || 0.0 != nuisance.ia[2][i]) {
          throw py::value_error("Cluster shear has only the NLA A1 term. "
              "Set A2 and B_TA to zero or use include_ia=2");
        }
      }
    }
  }
  if (realspace) {
    check_theta(ytransform && cluster.ytransform ? 5 : 1);
  }
}

// ---------------------------------------------------------------------------
// Inputs of cluster-galaxy clustering: cluster_projection, the lens
// sample with tables through its support, perturbative bias without the
// terms that unsupported_cg_bias names and without a selection bias
// A_sel, and the pairs of init_cluster_pairs (lens indices below the lens
// bin count, at least one cluster bin paired). Real space also needs
// angular bins. Throws ValueError or std::runtime_error.
//
// Parameters:
//   realspace - true for the angular correlation w_cg_tomo
// ---------------------------------------------------------------------------
void cluster_galaxy(bool realspace = false)
{
  cluster_projection();
  standalone::lens();
  standalone::projection_redshift(zmax_lens_photoz());
  if (get_include_HOD_GX()) {
    throw py::value_error("Cluster-galaxy clustering needs perturbative bias");
  }
  for (int i = 0; i < redshift.clustering_nbin; ++i) {
    const char* unsupported = unsupported_cg_bias(i);
    if (nullptr != unsupported) {
      throw py::value_error("Cluster-galaxy clustering does not support " +
          std::string(unsupported) + " in lens bin " + std::to_string(i));
    }
    if (0.0 != nuisance.gb[GB_ASEL][i]) {
      throw py::value_error("Cluster-galaxy clustering has no selection term");
    }
  }
  const int* paired = cluster.cg_lens_bin;
  const int* end = paired + cluster.zdist_nbin;
  if (std::any_of(paired, end, [](int lens) { return lens >= redshift.clustering_nbin; }) ||
      std::all_of(paired, end, [](int lens) { return 0 > lens; })) {
    throw std::runtime_error("Call init_cluster_pairs after the cluster and lens samples");
  }
  if (realspace) {
    check_theta();
  }
}

// ---------------------------------------------------------------------------
// Refuse a cluster redshift bin or richness bin index out of range.
// ---------------------------------------------------------------------------
void cluster_bin(
    int ni,   // cluster redshift bin
    int nl)   // richness bin
{
  standalone::bin(ni, cluster.zdist_nbin);
  standalone::bin(nl, cluster.richness_nbin);
}

// ---------------------------------------------------------------------------
// Refuse a scale factor outside 0 < a <= 1; strict also refuses a = 1.
// Throws ValueError.
// ---------------------------------------------------------------------------
void valid_scales(
    const arma::Col<double>& a,   // scale factors
    bool strict = false)          // true for kernels that need a < 1
{
  for (double value : a) {
    standalone::scale(value);
    if (strict && 1.0 == value) {
      throw py::value_error("a must satisfy 0 < a < 1");
    }
  }
}

// ---------------------------------------------------------------------------
// Refuse a redshift that is not finite or is negative. Throws ValueError.
//
// Parameters:
//   z - redshift
// ---------------------------------------------------------------------------
void valid_redshift(double z)
{
  standalone::finite(z, "z");
  if (0.0 > z) {
    throw py::value_error("z must be nonnegative");
  }
}

// ---------------------------------------------------------------------------
// Check column 0 (z) of a selection table: 2 to INT_MAX rows, z >= 0 and
// strictly increasing. Throws ValueError.
//
// Parameters:
//   table - selection table, z followed by one column per cluster bin
// ---------------------------------------------------------------------------
void increasing_redshift(const arma::Mat<double>& table)
{
  if (2 > table.n_rows || INT_MAX < table.n_rows ||
      0.0 > table.col(0).min() || arma::any(arma::diff(table.col(0)) <= 0.0)) {
    throw py::value_error("The redshift column must be nonnegative and strictly increasing");
  }
}

}

// ---------------------------------------------------------------------------
// Register the cluster functions, in three groups:
//   1. the model and its inputs, all mutators: the cluster model and
//      probes, richness bins, the redshift selection (set_cluster_zdist),
//      the MOR and selection-bias parameters, the area table and the
//      cluster-lens pairs. init_cluster_pairs needs the redshift
//      selection, the richness bins and the lens sample first;
//   2. readers, with def: selection, richness probabilities, abundance,
//      bias, one-halo power, n(z), kernels and pair lists;
//   3. observables, with def: w_gammat_cluster_tomo,
//      w_sigma_cluster_tomo, w_cc_tomo, w_cg_tomo, N_cluster_tomo and the
//      C_cs, C_cc and C_cg Limber spectra (a scalar form with bin indices
//      and an array form over l).
// Rejected inputs raise ValueError; missing setup steps raise
// RuntimeError.
//
// Parameters:
//   target - the pip module
// ---------------------------------------------------------------------------
void bind_standalone_clusters(py::module_& target)
{
  standalone::guarded_scope m{target};
  // Cluster configuration and array-valued selection functions.
  m.mutate("reset_cluster", &reset_cluster_struct, "Reset cluster model and caches.");
  m.mutate("init_accuracy_boost_cluster", &init_accuracy_boost_cluster,
     py::kw_only(),
      py::arg("integration_accuracy_cg")=1.0, py::arg("integration_accuracy_cc")=1.0,
     py::arg("integration_accuracy_cs")=1.0, py::arg("integration_accuracy_n")=1.0);
  m.mutate("init_probes_cluster", &init_probes_cluster,
           py::arg("possible_probes"));
  m.mutate("init_cluster_probes", &init_cluster_probes,
     py::kw_only(),
      py::arg("N"), py::arg("cs"), py::arg("cc"), py::arg("cg"));
  m.mutate("init_cluster_model", &init_cluster_model,
     py::kw_only(),
      py::arg("mor_model"), py::arg("kernel_mode"), py::arg("selection_model"),
     py::arg("ytransform"), py::arg("include_ia"), py::arg("magnification"));
  m.mutate("init_cluster_hmf_alpha_mode", &init_cluster_hmf_alpha_mode,
           py::arg("hmf_alpha_mode"));
  m.mutate("init_cluster_adopt_limber", &init_cluster_adopt_limber,
     py::arg("adopt_limber_cc"), py::arg("adopt_limber_cg"),
     "No effect in this module, which has no cluster data vector: pass "
     "limber to w_cc_tomo and w_cg_tomo.");
  m.mutate("init_cluster_richness_bins", [](py::object lower, py::object upper) {
    arma::Col<double> lo = owned_column(lower,"lambda_min");
    arma::Col<double> hi = owned_column(upper,"lambda_max");
    if (lo.n_elem > INT_MAX || hi.n_elem > INT_MAX) {
      throw py::value_error("Richness edge array exceeds the supported length");
    }
    init_cluster_richness_bins(lo,hi);
  }, py::arg("lambda_min"), py::arg("lambda_max"));
  // nofz has shape (z rows, 1 + cluster bins): z, then the selection
  // probability of each bin. zmid_convention 1 (CLUSTER_ZDIST_ZMID) reads
  // z as sample points; 0 (CLUSTER_ZDIST_ZLOW) reads left cell edges,
  // which the support check below shifts to cell centers. Each bin needs
  // zbin_min < zbin_max, and at most MAX_SIZE_ARRAYS bins are allowed.
  m.mutate("set_cluster_zdist", [](py::object nofz, py::object lower,
      py::object upper, int convention) {
    standalone::accuracy();
    if (1 > Ntable.nz_fine_sampling_factor) {
      throw std::runtime_error("Initialize the redshift grid first");
    }
    const arma::Mat<double> table = owned_matrix(nofz,"nofz");
    const arma::Col<double> lo = owned_column(lower,"zbin_min");
    const arma::Col<double> hi = owned_column(upper,"zbin_max");
    choice(convention,0,1,"zmid_convention");
    if (table.n_cols != lo.n_elem+1 || lo.n_elem != hi.n_elem ||
        MAX_SIZE_ARRAYS < lo.n_elem || 0.0 > lo.min() || arma::any(hi <= lo)) {
      throw py::value_error("Require z and selection columns matching the cluster redshift edges");
    }
    increasing_redshift(table);
    arma::Col<double> z = table.col(0);
    if (convention == CLUSTER_ZDIST_ZLOW) {
      for (arma::uword i=0; i+1<z.n_elem; ++i) {
        z(i) += 0.5*(table(i+1,0)-table(i,0));
      }
      z(z.n_elem-1) += 0.5*(table(z.n_elem-1,0)-table(z.n_elem-2,0));
      if (!z.is_finite() || arma::any(arma::diff(z) <= 0.0)) {
        throw py::value_error("Invalid converted redshift cell centers");
      }
    }
    for (arma::uword col=1; col<table.n_cols; ++col) {
      const arma::uvec positive = arma::find(table.col(col) > 0.0);
      if (0.0 > table.col(col).min() || positive.is_empty() ||
          z(std::min(positive(positive.n_elem-1)+1,z.n_elem-1)) <= std::max(z(0),1e-5)) {
        throw py::value_error("Each cluster selection kernel needs nonnegative values and positive support");
      }
    }
    set_cluster_zdist(table,lo,hi,convention);
  }, py::kw_only(),
      py::arg("nofz"), py::arg("zbin_min"), py::arg("zbin_max"),
     py::arg("zmid_convention")=1,
     "Install selection probabilities versus redshift; columns are z followed by each cluster bin.");
  m.mutate("set_cluster_area", [](py::object area) {
    if (area.is_none()) {
      set_cluster_area(arma::Mat<double>());
      return;
    }
    const arma::Mat<double> values = owned_matrix(area,"area");
    if (values.n_rows > INT_MAX || values.n_cols > INT_MAX) {
      throw py::value_error("Area table dimensions exceed the supported range");
    }
    set_cluster_area(values);
  }, py::arg("area")=py::none());
  m.mutate("init_cluster_pairs", [](py::object cg) {
    cluster_zdist();
    if (0 >= cluster.richness_nbin) {
      throw std::runtime_error("Initialize richness bins first");
    }
    const arma::Col<double> values = owned_column(cg,"cg_lens_bin");
    if (values.n_elem != static_cast<arma::uword>(cluster.zdist_nbin) ||
        arma::any(values < -1) || arma::any(values >= redshift.clustering_nbin) ||
        arma::any(values != arma::floor(values))) {
      throw py::value_error("Provide one lens-bin index per cluster bin (-1 for no matching lens)");
    }
    init_cluster_pairs(arma::conv_to<arma::Col<int>>::from(values));
  }, py::arg("cg_lens_bin"));
  m.mutate("set_nuisance_cluster_mor", [](py::object mor) {
    const arma::Col<double> values = owned_column(mor,"MOR");
    if (values.n_elem > INT_MAX) {
      throw py::value_error("MOR array exceeds the supported length");
    }
    set_nuisance_cluster_mor(values);
  }, py::arg("MOR"));
  m.mutate("set_nuisance_cluster_selection", [](py::object sel) {
    const arma::Col<double> values = owned_column(sel,"SEL");
    if (values.n_elem > INT_MAX) {
      throw py::value_error("Selection array exceeds the supported length");
    }
    set_nuisance_cluster_selection(values);
  }, py::arg("SEL"));
  m.def("get_cluster_ytransform_matrix", []() {
    check_theta(5);
    return compute_cluster_ytransform_matrix();
  }, "Angular-bin Y-transform matrix.");
  m.def("get_cluster_selection_factor", []() {
    cluster_zdist();
    check_theta();
    standalone::distance();
    if (cluster.selection_model == CLUSTER_SELECTION_Y6) {
      standalone::positive(cluster.selection[2],"r0");
    }
    return compute_cluster_selection_factor();
  }, "Scale-dependent selection factor [cluster redshift bin, theta bin].");
  m.def("cluster_warmup", []() {
    cluster_projection();
    cluster_warmup();
  });
  m.def("amin_cluster", [](int ni) {
    cluster_zdist();
    standalone::bin(ni,cluster.zdist_nbin);
    return amin_cluster(ni);
  }, py::arg("ni"));
  m.def("amax_cluster", [](int ni) {
    cluster_zdist();
    standalone::bin(ni,cluster.zdist_nbin);
    return amax_cluster(ni);
  }, py::arg("ni"));
  m.def("zmid_cluster", [](int ni) {
    cluster_zdist();
    standalone::bin(ni,cluster.zdist_nbin);
    return zmid_cluster(ni);
  }, py::arg("ni"));
  m.def("phi_cluster", [](double z, int ni) {
    cluster_zdist();
    valid_redshift(z);
    standalone::bin(ni,cluster.zdist_nbin);
    return phi_cluster_cpp(z,ni);
  }, py::arg("z"), py::arg("ni"));
  m.def("phi_cluster", [](py::object z) {
    cluster_zdist();
    const arma::Col<double> values = owned_column(z,"z");
    valid_redshift(values.min());
    return phi_cluster_cpp(values);
  }, py::arg("z"), "Cluster selection probabilities [z, cluster bin].");
  m.def("prob_richness_bin_given_m", [](double lnM, double z, int nl) {
    cluster_mor();
    standalone::bin(nl,cluster.richness_nbin);
    standalone::finite(lnM,"lnM");
    valid_redshift(z);
    return prob_richness_bin_given_m_cpp(lnM,z,nl);
  }, py::arg("lnM"), py::arg("z"), py::arg("nl"));
  m.def("prob_richness_bin_given_m", [](py::object lnM, py::object z) {
    cluster_mor();
    const arma::Col<double> redshifts = owned_column(z,"z");
    valid_redshift(redshifts.min());
    return prob_richness_bin_given_m_cpp(owned_column(lnM,"lnM"),redshifts);
  }, py::arg("lnM"), py::arg("z"), "Richness probabilities [lnM, z, richness bin]; M in Msun/h.");
  m.def("ncl_richness", [](double a, int nl) {
    cluster_projection();
    standalone::bin(nl,cluster.richness_nbin);
    standalone::scale(a);
    return ncl_richness_cpp(a,nl);
  }, py::arg("a"), py::arg("nl"));
  m.def("ncl_richness", [](py::object a) {
    cluster_projection();
    const arma::Col<double> values = owned_column(a,"a");
    valid_scales(values);
    return ncl_richness_cpp(values);
  }, py::arg("a"), "Cluster abundance [(c/H0)^-3], rows a and richness bins.");
  m.def("bcl_richness", [](double a, int nl) {
    cluster_projection();
    standalone::bin(nl,cluster.richness_nbin);
    standalone::scale(a);
    return bcl_richness_cpp(a,nl);
  }, py::arg("a"), py::arg("nl"));
  m.def("bcl_richness", [](py::object a) {
    cluster_projection();
    const arma::Col<double> values = owned_column(a,"a");
    valid_scales(values);
    return bcl_richness_cpp(values);
  }, py::arg("a"));
  m.def("pcm_1h_richness", [](double k, double a, int nl) {
    cluster_projection();
    standalone::bin(nl,cluster.richness_nbin);
    standalone::wavenumber(k);
    standalone::scale(a);
    return pcm_1h_richness_cpp(k,a,nl);
  }, py::arg("k"), py::arg("a"), py::arg("nl"));
  m.def("pcm_1h_richness", [](py::object k, py::object a) {
    cluster_projection();
    const arma::Col<double> scales = owned_column(a,"a");
    const arma::Col<double> waves = positive_column(k,"k");
    valid_scales(scales);
    return pcm_1h_richness_cpp(waves,scales);
  }, py::arg("k"), py::arg("a"), "One-halo cluster-matter power [k, a, richness bin], k in (c/H0)^-1.");
  m.def("nz_cluster", [](double z, int ni, int nl) {
    cluster_projection();
    cluster_bin(ni,nl);
    valid_redshift(z);
    return nz_cluster_cpp(z,ni,nl);
  }, py::arg("z"), py::arg("ni"), py::arg("nl"));
  m.def("nz_cluster", [](py::object z) {
    cluster_projection();
    const arma::Col<double> values = owned_column(z,"z");
    valid_redshift(values.min());
    return nz_cluster_cpp(values);
  }, py::arg("z"), "Normalized n(z) [z, cluster bin, richness bin].");
  m.def("g_cluster", [](double a, int ni, int nl) {
    cluster_projection();
    cluster_bin(ni,nl);
    standalone::scale(a);
    return g_cluster_cpp(a,ni,nl);
  }, py::arg("a"), py::arg("ni"), py::arg("nl"));
  m.def("g_cluster", [](py::object a) {
    cluster_projection();
    const arma::Col<double> values = owned_column(a,"a");
    valid_scales(values,false);
    return g_cluster_cpp(values);
  }, py::arg("a"));
  m.def("W_cluster", [](double a, int ni, int nl) {
    cluster_projection();
    cluster_bin(ni,nl);
    standalone::scale(a);
    if (1.0 == a) {
      throw py::value_error("a must be less than 1");
    }
    return W_cluster_cpp(a,ni,nl);
  }, py::arg("a"), py::arg("ni"), py::arg("nl"));
  m.def("W_cluster", [](py::object a) {
    cluster_projection();
    const arma::Col<double> values = owned_column(a,"a");
    valid_scales(values,true);
    return W_cluster_cpp(values);
  }, py::arg("a"));
  m.def("W_mag_cluster", [](double a, int ni, int nl) {
    cluster_projection();
    cluster_bin(ni,nl);
    standalone::scale(a);
    if (1.0 == a) {
      throw py::value_error("a must be less than 1");
    }
    return W_mag_cluster_cpp(a,ni,nl);
  }, py::arg("a"), py::arg("ni"), py::arg("nl"));
  m.def("W_mag_cluster", [](py::object a) {
    cluster_projection();
    const arma::Col<double> values = owned_column(a,"a");
    valid_scales(values,true);
    return W_mag_cluster_cpp(values);
  }, py::arg("a"));
  m.def("get_cs_redshift_bins", []() {
    cluster_zdist();
    if (0 >= cluster.richness_nbin) {
      throw std::runtime_error("Initialize cluster richness bins first");
    }
    return cs_bins();
  });
  m.def("get_cg_redshift_bins", []() {
    cluster_zdist();
    if (0 >= cluster.richness_nbin) {
      throw std::runtime_error("Initialize cluster richness bins first");
    }
    return cg_bins();
  });
  m.def("get_cc_richness_bins", []() {
    cluster_zdist();
    if (0 >= cluster.richness_nbin) {
      throw std::runtime_error("Initialize cluster richness bins first");
    }
    return cc_richness_bins();
  });
  m.def("w_gammat_cluster_tomo", []() {
    cluster_shear(true);
    return w_gammat_cluster_tomo_cpp();
  }, "Cluster shear [theta, richness, cluster bin, source bin].");
  m.def("w_sigma_cluster_tomo", []() {
    cluster_shear(true,true);
    if (cluster.selection_model == CLUSTER_SELECTION_Y6) {
      standalone::positive(cluster.selection[2],"r0");
    }
    return w_sigma_cluster_tomo_cpp();
  }, "Cluster shear with configured Y transform, selection and shear calibration.");
  m.def("w_cc_tomo", [](int limber) {
    cluster_projection();
    check_theta();
    choice(limber,0,1,"limber");
    return w_cc_tomo_cpp(limber);
  }, py::arg("limber")=1);
  m.def("w_cg_tomo", [](int limber) {
    cluster_galaxy(true);
    choice(limber,0,1,"limber");
    return w_cg_tomo_cpp(limber);
  }, py::arg("limber")=1);
  m.def("N_cluster_tomo", []() {
    cluster_projection();
    if (0 == cluster.area_nz) {
      standalone::positive(survey.area,"survey area");
    } else if (cluster.area_table[0][0] > cluster.zdist_zall[RANGE_MIN] ||
               cluster.area_table[0][cluster.area_nz-1] < cluster.zdist_zall[RANGE_MAX]) {
      throw py::value_error("The area table must cover the cluster sample");
    }
    return N_cluster_tomo_cpp();
  }, "Expected cluster counts [richness bin, cluster redshift bin].");
  m.def("C_cs_tomo_limber", [](double l, int nl, int ni, int ns) {
    cluster_shear();
    standalone::positive(l,"l");
    cluster_bin(ni,nl);
    standalone::bin(ns,redshift.shear_nbin);
    return C_cs_tomo_limber_cpp(l,nl,ni,ns);
  }, py::kw_only(),
      py::arg("l"), py::arg("nl"), py::arg("ni"), py::arg("ns"));
  m.def("C_cs_tomo_limber", [](py::object l) {
    cluster_shear();
    arma::Col<double> ell = owned_column(l,"l");
    standalone::multipoles(ell);
    return C_cs_tomo_limber_cpp(ell);
  }, py::arg("l"));
  m.def("C_cc_tomo_limber", [](double l, int nl1, int nl2, int ni) {
    cluster_projection();
    standalone::positive(l,"l");
    cluster_bin(ni,nl1);
    standalone::bin(nl2,cluster.richness_nbin);
    return C_cc_tomo_limber_cpp(l,nl1,nl2,ni);
  }, py::kw_only(),
      py::arg("l"), py::arg("nl1"), py::arg("nl2"), py::arg("ni"));
  m.def("C_cc_tomo_limber", [](py::object l) {
    cluster_projection();
    arma::Col<double> ell = owned_column(l,"l");
    standalone::multipoles(ell);
    return C_cc_tomo_limber_cpp(ell);
  }, py::arg("l"));
  m.def("C_cg_tomo_limber", [](double l, int nl, int ni, int ng) {
    cluster_galaxy();
    standalone::positive(l,"l");
    cluster_bin(ni,nl);
    standalone::bin(ng,redshift.clustering_nbin);
    return C_cg_tomo_limber_cpp(l,nl,ni,ng);
  }, py::kw_only(),
      py::arg("l"), py::arg("nl"), py::arg("ni"), py::arg("ng"));
  m.def("C_cg_tomo_limber", [](py::object l) {
    cluster_galaxy();
    arma::Col<double> ell = owned_column(l,"l");
    standalone::multipoles(ell);
    return C_cg_tomo_limber_cpp(ell);
  }, py::arg("l"));
}
}
