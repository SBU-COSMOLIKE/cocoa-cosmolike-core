#pragma once

#include <string_view>

// ---------------------------------------------------------------------------
// cosmo2D_interface: the setters of the angular projections (cosmo2D.c)
// ---------------------------------------------------------------------------
// Multipole grids, the Limber or non-Limber choice of gg, gs and ss, the RSD
// switch of gg and the cosmo2D step of the accuracy boost.
// generic_interface.hpp includes this header; the bodies, with full
// headers, are in cosmo2D_interface.cpp.
// ---------------------------------------------------------------------------

namespace cosmolike_interface
{
// Ntable.LMAX, the highest multipole of the 2D projection tables; above
// Ntable.LMIN_tab and at least every active non-Limber cap
void init_ntable_lmax(
    const int lmax
  );

// coarse ell grid of the Limber C_l tables (Ntable.N_ell[NODES_COARSE]):
// 4 <= n <= Ntable.N_ell[NODES_DENSE], or 0 for exact quadrature
void init_ntable_ell_internal(const int nell_internal);

// coarse ln k grid of the dC_X/dlnk scale-cut tables
// (Ntable.dCX_dlnk_nlnk[NODES_COARSE]): 4 <= n <=
// Ntable.dCX_dlnk_nlnk[NODES_DENSE], or 0 for exact quadrature
void init_ntable_dcx_dlnk_nlnk_internal(const int nlnk_internal);

// like.adopt_limber[1]: 1 = Limber, 0 = non-Limber at low ell
void init_adopt_limber_gs(
    const int adopt_limber_gs
  );

// like.adopt_limber[0]: 0 = non-Limber at low ell, 1 = Limber
void init_adopt_limber_gg(
    const int adopt_limber_gg
  );

// like.adopt_limber[2]: 1 = Limber (default), 0 = non-Limber shear
void init_adopt_limber_ss(const int adopt_limber_ss);

// include_RSD_GG (structs.h): 1 = the redshift-space distortion term in
// galaxy clustering, autos and cross pairs (default); 0 = without it.
// Galaxy-shear RSD stays off either way. Any other value, or 0 while the
// nonlinear Kaiser rows are on, goes to fail_interactive
// (interactive_failure.hpp): the pip module raises ValueError, and a
// survey module logs the message and exits with status 1.
void init_include_RSD_GG(const int include_RSD_GG);

// Check the total node count before any probe stores its new multiplier.
void require_quadrature_factor(
    const double factor,             // requested nodes relative to the base rule
    const int max_panels,            // most panels in a single integral
    const std::string_view probe,    // suffix of integration_accuracy
    const std::string_view caller    // setter refusing this setting
  );

// Step 2 of the init_accuracy_boost binding: check the boost and the
// probe factors, then scale the angular grids from the sizes of this
// setup and store the quadrature settings.
void apply_cosmo2D_accuracy_boost(
    const double accuracy_boost,          // global grid-size multiplier
    const int integration_accuracy,       // global quadrature order
    const double integration_accuracy_ss, // shear quadrature factor
    const double integration_accuracy_gs, // galaxy-shear quadrature factor
    const double integration_accuracy_gg  // galaxy-clustering quadrature factor
  );

} // namespace cosmolike_interface
