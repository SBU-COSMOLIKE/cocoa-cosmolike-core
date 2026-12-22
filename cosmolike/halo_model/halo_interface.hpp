#pragma once

namespace cosmolike_interface
{
// Highest multipole (2, 4 or 6) of the halo-model IA satellite profile;
// bumps Ntable.random.
void init_ntable_halo_ia_lmax(const int halo_ia_lmax);

// Scale the halo grid sizes from the unboosted sizes of this setup (the
// sizes at its first call after reset_Ntable_struct); each new size has at
// least 4 nodes.
void apply_halo_accuracy_boost(const double accuracy_boost);

} // namespace cosmolike_interface
