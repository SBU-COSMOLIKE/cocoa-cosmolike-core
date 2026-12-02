#ifndef COSMOLIKE_PT_REPT_H
#define COSMOLIKE_PT_REPT_H

#ifdef __cplusplus
extern "C" {
#endif

// Compute the full and smooth one-loop EPT moments at one anchor redshift.
// The spectra are in (Mpc/h)^3. The caller supplies the smooth spectrum and
// the exterior linear interpolation used to subtract the four tree terms.
// Rows in each output are contiguous on the requested k grid, in the order
// density(7), velocity(7), s0(5), s2(5), g1(2), g3(2), kappa(3).
//
// The likelihood serializes compute and reset. FFT geometry and aligned
// scratch persist between calls. All physics rows are refilled on every call.
void pt_rept_moments(
    int n,                         // number of uniformly spaced ln(k) samples
    double kmin,                   // first input k [h/Mpc]
    double kmax,                   // last input k [h/Mpc]
    const double* p_full,          // nonnegative full input power [n]
    const double* p_smooth,        // nonnegative smooth input power [n]
    int nk,                        // number of requested moment-table nodes
    const double* kout,            // increasing output k [nk], in h/Mpc
    const double* plin_full_out,   // full linear power evaluated at kout
    const double* plin_smooth_out, // smooth linear power evaluated at kout
    double cutoff,                 // exp[-(k/cutoff)^2] regulator scale [h/Mpc]
    double rbao,                   // BAO separation at the anchor [Mpc/h]
    double* out_full,              // full loop-only moments [31][nk]
    double* out_smooth,            // smooth loop-only moments [31][nk]
    double* sigma2_bao             // X(rbao) + Y(rbao)/3 [(Mpc/h)^2]
);

// Release FFTW plans, aligned scratch and the saved FFT geometry.
void reset_pt_rept(void);

#ifdef __cplusplus
}
#endif
#endif
