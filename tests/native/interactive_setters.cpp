// Link with the standalone wheel's C++ and C objects and libpython.
// Build with the wheel's defines, including COSMOLIKE_STANDALONE_EXCEPTIONS.
// These calls bypass the Python input checks so that a late failure in a
// setter must leave the previous model, its cache tags and bin lists intact.
#ifndef COSMOLIKE_STANDALONE_EXCEPTIONS
#error "Link this probe with the standalone bindings, which throw on invalid inputs"
#endif
#include "cosmolike/generic_interface.hpp"
#include "cosmolike/halo_model/halo_wrapper.hpp"
#include <pybind11/embed.h>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdio>
#include <limits>

namespace ci = cosmolike_interface;

static std::vector<unsigned char> model_state()
{
  std::vector<unsigned char> bytes;
  auto append = [&](const auto& data) {
    const auto* p = reinterpret_cast<const unsigned char*>(&data);
    bytes.insert(bytes.end(), p, p + sizeof(data));
  };
  append(like);
  append(nuisance);
  append(redshift);
  append(Ntable);
  append(gg_kwin);
  append(gg_cross_npairs);
  append(gg_cross_i);
  append(gg_cross_j);
  append(use_lowrank_DD_GG);
  append(lowrank_DD_GG_nrank);
  append(lowrank_DD_GG_lmax);
  append(include_HOD_GX);
  append(use_nonlinear_kaiser_GG);
  return bytes;
}

static int run_checks()
{
  ci::initial_setup();
  int checks = 0;
  auto reject = [&](const char* tag, auto operation) {
    auto initial = model_state();
    try { operation(); }
    catch (const std::invalid_argument& error) {
      if (initial != model_state()) throw std::runtime_error(std::string(tag)+" wrote state");
      std::printf("PASS %s %s\n", tag, error.what());
      ++checks;
      return;
    }
    throw std::runtime_error(std::string(tag)+" was accepted");
  };
  using V = arma::Col<double>;
  using I = arma::Col<int>;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const V bad={9.,nan}, valid={2.,1.}, z={0.,0.};
  ci::set_lens_sample_size(2);
  ci::set_source_sample_size(2);
  ci::init_IA_fastpt(0,2,0);
  ci::set_nuisance_IA(valid,z,z);
  reject("late IA code",[]{ci::init_IA_fastpt(1,3,3);});
  reject("IA LF",[]{ci::init_IA_fastpt(1,1,0);});
  reject("IA unknown law",[]{ci::init_IA_fastpt(1,9,1);});
  reject("bin IA",[&]{ci::set_nuisance_IA(valid,valid,bad);});
  ci::init_IA_fastpt(1,3,0);
  reject("power IA",[&]{ci::set_nuisance_IA(bad,valid,z);});
  reject("short IA",[&]{ci::set_nuisance_IA(valid,V{1.},z);});
  reject("late bias row",[]{ci::init_bias(V{1.,0.,0.,0.,0.,-1.});});
  ci::init_bias(V{0.,0.,0.,0.,0.,0.});
  ci::set_nuisance_bias_fastpt(valid,z,z,z,z);
  reject("bias b2",[&]{ci::set_nuisance_bias_fastpt(z,bad,z,z,z);});
  reject("bias mag",[&]{ci::set_nuisance_bias_fastpt(z,z,bad,z,z);});
  reject("bias nonlocal",[&]{ci::set_nuisance_bias_fastpt(z,z,valid,z,bad);});
  reject("tidal bs2",[&]{ci::set_nuisance_bias_fastpt_tidal(z,z,valid,z,z,z);});
  reject("tidal nonlocal",[&]{ci::set_nuisance_bias_fastpt_tidal(z,valid,z,z,z,bad);});
  reject("bias alpha",[&]{ci::set_nuisance_bias_alpha2(bad);});
  reject("bias selection",[&]{ci::set_nuisance_bias_selection(bad);});
  reject("shear m",[&]{ci::set_nuisance_shear_calib(bad);});
  reject("source z",[&]{ci::set_nuisance_shear_photoz(bad);});
  reject("lens z",[&]{ci::set_nuisance_clustering_photoz(bad);});
  reject("NL init",[]{ci::init_nonlimber_accuracy_boost(2048.);});
  reject("NL apply",[]{ci::apply_nonlimber_accuracy_boost(2048.);});
  reject("NL small",[]{ci::init_nonlimber_accuracy_boost(.01);});
  reject("low rank switch",[]{ci::init_lowrank_nonlimber_gg(2,5,150);});
  reject("rank with switch off",[]{ci::init_lowrank_nonlimber_gg(0,0,150);});
  reject("rank 17",[]{ci::init_lowrank_nonlimber_gg(1,17,150);});
  reject("low lmax",[]{ci::init_lowrank_nonlimber_gg(0,5,31);});
  ci::init_lowrank_nonlimber_gg(1,5,150);
  reject("low-rank + HOD",[]{ci::init_include_HOD_GX(1);});
  ci::init_lowrank_nonlimber_gg(0,5,150);
  set_nonlinear_kaiser_GG(1);
  reject("Kaiser + HOD",[]{ci::init_include_HOD_GX(1);});
  set_nonlinear_kaiser_GG(0);
  ci::init_gg_cross_pairs(I{0,1,0,1});
  if (gg_cross_npairs != 2) throw std::runtime_error("valid duplicate dropped");
  reject("invalid late pair",[]{ci::init_gg_cross_pairs(I{0,1,1,0});});
  reject("bad pair index",[]{ci::init_gg_cross_pairs(I{0,2});});
  reject("too many pairs",[]{ci::init_gg_cross_pairs(I(2*(GG_CROSS_MAX_PAIRS+1),arma::fill::zeros));});
  gg_kwin.active=1;
  reject("clear under window",[]{ci::init_gg_cross_pairs(I{});});
  gg_kwin.active=0;
  ci::init_gg_cross_pairs(I{});
  if (gg_cross_npairs!=0) throw std::runtime_error("clear failed");
  ci::set_lens_sample_size(6);
  reject("HOD 5",[]{ci::set_HOD_cpp(5);});
  const int saved=Ntable.photoz_interpolation_type;
  // Simulate a new source bin count declared before loading the new n(z).
  // The check must stop before touching the existing table or its metadata.
  double* rows[1]={nullptr};
  redshift.shear_zdist_table=rows;
  redshift.shear_zdist_table_nbin=1;
  reject("stored bins",[&]{ci::init_photoz_conventions(saved+1,0);});
  redshift.shear_zdist_table=nullptr;
  redshift.shear_zdist_table_nbin=0;
  // With an invalid computed row count the requested refinement must
  // leave both N_a and its multiplier unchanged.
  Ntable.accuracy_boost=1.e-9;
  reject("N_a fails before refinement write",[]{ci::init_lensing_efficiency_refinement(2);});
  ci::initial_setup();
  return checks;
}

int main()
{
  try {
    // CARMA uses the NumPy allocator when a vector outgrows inline storage.
    pybind11::scoped_interpreter python;
    const int count = run_checks();
    if (33 != count) {
      std::fprintf(stderr, "Expected 33 input refusals, got %d\n", count);
      return 2;
    }
    std::printf("All %d setter refusals preserved model state.\n", count);
    return 0;
  }
  catch (const std::exception& error) {
    std::fprintf(stderr, "Setter check failed: %s\n", error.what());
    return 2;
  }
}
