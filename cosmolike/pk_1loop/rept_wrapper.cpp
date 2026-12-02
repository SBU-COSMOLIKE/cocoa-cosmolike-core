#include "rept_wrapper.hpp"

namespace cosmolike_interface {

std::map<std::string, arma::mat>
rept_spectra_wrapper(const arma::vec& redshifts,
                     const arma::vec& k_velocity_h,
                     const arma::mat& p_velocity,
                     const arma::vec& k_observed_h,
                     double spectral_index,
                     double rdrag_mpc)
{
  auto anchor = prepare_rept_interface(redshifts, k_velocity_h, p_velocity,
                                       k_observed_h, spectral_index, rdrag_mpc);
  return {{"k", std::move(anchor.k)},
          {"pcb", std::move(anchor.pcb)},
          {"smooth", std::move(anchor.smooth)},
          {"growth_rate", std::move(anchor.growth_rate)},
          {"growth_squared", std::move(anchor.growth_squared)},
          {"sigma8", std::move(anchor.sigma8)},
          {"fsigma8", std::move(anchor.fsigma8)},
          {"full_moments", std::move(anchor.full_moments)},
          {"smooth_moments", std::move(anchor.smooth_moments)},
          {"displacement",
           arma::mat(1, 1, arma::fill::value(anchor.displacement))}};
}

} // namespace cosmolike_interface
