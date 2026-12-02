# Redshift-space galaxy power at one loop

The DESI DR1 full-shape likelihood predicts galaxy power multipoles from the
shared linear density power of cold dark matter and baryons, $P_{cb}(k,z)$.
The theory interface takes the corresponding velocity-divergence auto power,
the drag sound horizon in Mpc, and the parallel and transverse
Alcock–Paczyński dilations for each tracer. Wavenumbers at this interface
use $h/\mathrm{Mpc}$ and powers use $(\mathrm{Mpc}/h)^3$.
The density read goes through the core's existing `p_lin_cb` with the unit
conversion at that boundary. [Theory interface](rept_interface.cpp)

## From linear power to observed multipoles

| Calculation | Implementation |
|---|---|
| Compute the smooth density spectrum at each tracer redshift, continue the anchor power beyond the input grid, and normalize density and velocity with the spherical top-hat at $8\,\mathrm{Mpc}/h$. | [Linear preparation](prepare_pk.c) |
| Evaluate 31 density and velocity moments for each of the full and smooth spectra at the first tracer redshift. Compute the BAO displacement variance from the smooth spectrum. | [One-loop moments and array units](pt_rept.h) |
| Evolve the anchor loops with $D^4$, using $D^2=P_{cb}(1,z)/P_{cb}(1,z_\mathrm{anchor})$ with $k=1\,h/\mathrm{Mpc}$. Remap each observed angle and wavenumber to true coordinates before integrating the 19 power coefficients against the observed Legendre multipoles $\ell=0,2,4$. | [Multipole projection and coefficient order](multipoles_pk.h) |

The notebook wrapper returns the actual full and smooth spectra, moments,
growth rates, normalizations and displacement used in the prediction. Each
survey measurement owns its window, covariance and projected basis.
Changing tracer amplitudes reuses these basis columns. [Notebook wrapper](rept_wrapper.cpp) · [Survey measurement](likelihood_interface.hpp)

## Accuracy and state

The existing global sampling boost multiplies a local factor for each of
the input, smoothing, top-hat normalization, loop and output tables. The
global integration level and the local angular multiplier set the
Gauss–Legendre rule. Above unit boost the endpoint-inclusive grids refine
their intervals. The periodic normalization transform refines its sample
count. The smoothing grid can be refined while retaining the acoustic
extrema of the fixed DESI fiducial spectrum. [Numerical settings](accuracy_pk.cpp)

The loop workspace retains its grids, Mellin kernels, aligned scratch and
serial FFTW plans while its input length, endpoints and OpenMP team size
match. OpenMP distributes independent transforms over worker-owned arrays.
Every invocation refills the cosmology-dependent rows. The normalization
transform has its own geometry and plans. A project reset releases both
workspaces and restores the local accuracy factors. Callers serialize
calculation and reset, as the DESI binding does. [Loop workspace](pt_rept.c) · [Normalization workspace](prepare_pk.c)

## Numerical sources

The density, velocity moments, spherical transforms and redshift-space
projection follow the pinned velocileptors Eulerian perturbation theory
implementation. Its endpoint continuation uses a spline in power against
log wavenumber. [Density and velocity moments](https://github.com/sfschen/velocileptors/tree/83d82aec331fc2e19ffac3891e2f2bf27927a722/velocileptors/EPT) · [Spherical transforms and continuation](https://github.com/sfschen/velocileptors/tree/83d82aec331fc2e19ffac3891e2f2bf27927a722/velocileptors/Utils) · [MIT notice](LICENSE.velocileptors)

The peak-average envelopes, Eisenstein–Hu broadband, padded log-power
interpolation and squared top-hat transform follow the pinned cosmoprimo
calculations. The DESI wrapper specifies the tracer conventions and
anchor-redshift prescription. [Peak-average filter](https://github.com/cosmodesi/cosmoprimo/blob/fec335417f23d43e87be54aded6cc50a4c43f382/cosmoprimo/bao_filter.py#L519) · [Eisenstein–Hu spectrum](https://github.com/cosmodesi/cosmoprimo/blob/fec335417f23d43e87be54aded6cc50a4c43f382/cosmoprimo/eisenstein_hu_nowiggle.py) · [Spectrum interpolation](https://github.com/cosmodesi/cosmoprimo/blob/fec335417f23d43e87be54aded6cc50a4c43f382/cosmoprimo/interpolator.py) · [Top-hat transform](https://github.com/cosmodesi/cosmoprimo/blob/fec335417f23d43e87be54aded6cc50a4c43f382/cosmoprimo/fftlog.py#L381) · [BSD 3-Clause notice](LICENSE.cosmoprimo) · [DESI DR1 theory wrapper](https://github.com/cosmodesi/desi-kp-cosmological-likelihoods/blob/7d51f4f86dc3bee6bf10f1a684913c943a89a844/dr1/cobaya/reptvelocileptors.py)
