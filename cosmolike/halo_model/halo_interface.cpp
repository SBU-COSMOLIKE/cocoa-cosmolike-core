#include "cosmolike/interactive_failure.hpp"
#include "cosmolike/basics_interface.hpp"
#include "cosmolike/halo_model/halo_interface.hpp"
#include "cosmolike/structs.h"

#include <cmath>
#include <cstdlib>

// "..."sv (std::literals) makes a std::string_view of a string literal,
// with no copy or allocation. [[unlikely]] (C++20) marks an error branch
// as rare: an optimizer hint that changes no result.
using namespace std::literals;
using spdlog::critical;
using spdlog::debug;

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// Highest multipole of the halo-model IA satellite-alignment profile
// (halo_ia.c ia_tables; Fortuna et al. 2021 use l <= 6): 2, 4 or 6.
//
// Cache invalidation:
// redraws Ntable.random, so every Ntable-keyed table rebuilds.
//
// Parameters:
//   halo_ia_lmax - 2, 4 or 6 (anything else: critical() + exit(1))
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_ntable_halo_ia_lmax(const int halo_ia_lmax) {
  static constexpr std::string_view fname = "init_ntable_halo_ia_lmax"sv;
  debug("{}: {}", fname, errbegins);
  if (2 != halo_ia_lmax && 4 != halo_ia_lmax && 6 != halo_ia_lmax) {
    fail_interactive("{}: halo_ia_lmax = {} (allowed: 2, 4, 6)", fname, halo_ia_lmax);
  }
  Ntable.halo_ia_lmax = halo_ia_lmax;
  // A new stamp invalidates tables keyed by Ntable.random.
  Ntable.random = RandomNumber::get_instance().get();
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Scale the halo grids from the unboosted sizes of this setup:
// size = ceil(base * accuracy_boost), at least 4 nodes. Scaling from the
// captured base, not from the current size, keeps repeated calls from
// compounding.
//
// The bases are the sizes found at the first call after
// reset_Ntable_struct advances ntable_reset_epoch.
//
// The caller (the init_accuracy_boost binding of the project) validates
// the boost first (validate_accuracy_boost) and bumps Ntable.random last,
// so the tables rebuild once.
//
// Validation: accuracy_boost finite and > 0, and every new size in
// [4, INT_MAX] (checked_grid_nodes); else critical() + exit(1).
//
// Parameters:
//   accuracy_boost - finite, positive scale factor of the grid sizes
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void apply_halo_accuracy_boost(const double accuracy_boost)
{
  if (!std::isfinite(accuracy_boost) || accuracy_boost <= 0.0) {
    fail_interactive("Invalid accuracy boost {}", accuracy_boost);
  }

  // A setup captures these sizes once, before scaling any of them: the
  // first call after reset_Ntable_struct finds a new ntable_reset_epoch.
  static uint64_t seen_epoch = 0;
  static int base_uks_lnc = 0;     // halo_uks_n[UKS_N_LNC]
  static int base_uks_lnz = 0;     // halo_uks_n[UKS_N_LNZ]
  static int base_nfw = 0;         // halo_nfw_n
  static int base_na_lens = 0;     // halo_na_lens
  static int base_ia_na = 0;       // halo_ia_na
  if (seen_epoch != ntable_reset_epoch) {
    base_uks_lnc = Ntable.halo_uks_n[UKS_N_LNC];
    base_uks_lnz = Ntable.halo_uks_n[UKS_N_LNZ];
    base_nfw = Ntable.halo_nfw_n;
    base_na_lens = Ntable.halo_na_lens;
    base_ia_na = Ntable.halo_ia_na;
    seen_epoch = ntable_reset_epoch;
  }

  // u_KS is not compiled, so no calculation reads either boosted size.
  Ntable.halo_uks_n[UKS_N_LNC] =
      checked_grid_nodes(base_uks_lnc*accuracy_boost, 4);

  Ntable.halo_uks_n[UKS_N_LNZ] =
      checked_grid_nodes(base_uks_lnz*accuracy_boost, 4);

  Ntable.halo_nfw_n =
      checked_grid_nodes(base_nfw*accuracy_boost, 4);

  Ntable.halo_na_lens =
      checked_grid_nodes(base_na_lens*accuracy_boost, 4);

  Ntable.halo_ia_na =
      checked_grid_nodes(base_ia_na*accuracy_boost, 4);
}

} // namespace cosmolike_interface
