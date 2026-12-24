// Link against one freshly compiled survey interface. With no arguments,
// check the default state, setters and both reset paths. An invalid input
// must be tested in a fresh process because the native API calls exit(1).
#include "cosmolike/generic_interface.hpp"

#include <cstdlib>
#include <iostream>
#include <string_view>

namespace ci = cosmolike_interface;

static void check(bool ok, const char* message)
{
  if (!ok) {
    std::cerr << message << '\n';
    std::exit(2);
  }
}

static void check_defaults()
{
  check(0 == like.adopt_limber[0] && 1 == like.adopt_limber[1],
        "changed galaxy projection defaults");
  check(1 == get_adopt_limber_ss(), "shear must start in Limber");
  check(0 == get_use_lowrank_SS() && 8 == get_lowrank_SS_nrank(),
        "wrong shear engine or rank after reset");
  check(0.0 == Ntable.NL_tol_ss && 0.0 == ci::get_nonlimber_tolerance_ss(),
        "shear early exit must be off after reset");
}

static void change_shear()
{
  const auto tag = Ntable.random;
  const int cap = Ntable.LMAX_NOLIMBER;
  ci::init_adopt_limber_ss(0);
  ci::init_lowrank_nonlimber_ss(0, 1);
  check(1 == get_lowrank_SS_nrank(), "minimum rank was lost");
  ci::init_lowrank_nonlimber_ss(1, 16);
  ci::init_lowrank_nonlimber_ss(1, 16);
  ci::init_nonlimber_tolerance_ss(0.015);
  check(0 == get_adopt_limber_ss() && 1 == get_use_lowrank_SS() &&
        16 == get_lowrank_SS_nrank(), "shear switches did not stick");
  check(tag == Ntable.random && cap == Ntable.LMAX_NOLIMBER,
        "a shear-only change altered the grid or the shared cap");
}

int main(int argc, char** argv)
{
  ci::initial_setup();
  check_defaults();
  if (argc > 1) {
    const std::string_view mode = argv[1];
    if ("limber" == mode && 3 == argc) {
      ci::init_adopt_limber_ss(std::atoi(argv[2]));
    } else if ("tolerance" == mode && 3 == argc) {
      ci::init_nonlimber_tolerance_ss(std::strtod(argv[2], nullptr));
    } else if ("rank" == mode && 4 == argc) {
      ci::init_lowrank_nonlimber_ss(std::atoi(argv[2]), std::atoi(argv[3]));
    } else if ("c-rank" == mode && 4 == argc) {
      set_lowrank_SS(std::atoi(argv[2]), std::atoi(argv[3]));
    } else if ("xi" == mode && 2 == argc) {
      ci::init_adopt_limber_ss(0);
      (void) xi_pm_tomo(1, 0, 0, 0, get_adopt_limber_ss());
    } else {
      return 2;
    }
    return 0;
  }

  // The order of the two switches must not constrain model setup.
  ci::init_include_halo_IA(1);
  change_shear();
  reset_core_structs();
  check_defaults();
  change_shear();
  ci::init_include_halo_IA(1);
  ci::initial_setup();
  check_defaults();

  // The legacy pair remains independent of the new shear tolerance.
  ci::init_nonlimber_tolerance(0.006, 0.009);
  for (int boost : {1, 2, 3}) {
    ci::apply_nonlimber_accuracy_boost(boost);
    ci::init_nonlimber_tolerance_ss(0.0);
    check(0.0 == ci::get_nonlimber_tolerance_ss(), "zero changed on boost");
    ci::init_nonlimber_tolerance_ss(0.015);
    const double divisor = 1.0 + 2.0 * (boost - 1.0);
    check(0.015 / divisor == ci::get_nonlimber_tolerance_ss(),
          "incorrect boosted shear tolerance");
    const auto [gg, gs] = ci::get_nonlimber_tolerance();
    check(0.006 / divisor == gg && 0.009 / divisor == gs,
          "shear changed the galaxy tolerances");
  }
  return 0;
}
