#ifndef COSMOLIKE_BIHALOFIT_TABLE_H
#define COSMOLIKE_BIHALOFIT_TABLE_H

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// Native table builder of the BiHalofit matter bispectrum: the fit of
// Takahashi et al. (arXiv:1911.07886, Appendix B) evaluated on a grid of
// triangles. Python (model.py) computes the fit coefficients; this C
// function evaluates B on every triangle and stores ln B.
// ---------------------------------------------------------------------------

// Columns of the redshift-dependent fit. The corresponding tuple is in
// BiHalofitProducer._native_table. All fitted functions use q = k R_nl
// and the numerical units of the appendix fit of Takahashi et al.
// Each comment names the term of B that the coefficient enters: the
// one-halo term, the effective power P_eff of the three-halo term, or the
// three-halo damping and gravity correction.
enum {
  BH_GROWTH2, // D(z)^2, linear growth squared (dimensionless)
  BH_RADIUS,  // R_nl, nonlinear radius where sigma_G^2(R) = 1, in Mpc/h
  BH_B,       // b, second one-halo amplitude in (h/Mpc)^2
  BH_C,       // c, one-halo low-q suppression scale (dimensionless)
  BH_F,       // f, quadratic numerator of P_eff (dimensionless)
  BH_G,       // g, linear denominator of P_eff (dimensionless)
  BH_H,       // h, quadratic denominator of P_eff (dimensionless)
  BH_M,       // m, first additive amplitude of P_eff in (h/Mpc)^3
  BH_N,       // n, second additive amplitude of P_eff in (h/Mpc)^3
  BH_MU,      // mu, exponent of the m term of P_eff (dimensionless)
  BH_NU,      // nu, exponent of the n term of P_eff (dimensionless)
  BH_P,       // p, additive low-q suppression of P_eff (dimensionless)
  BH_E,       // e, three-halo damping (dimensionless)
  BH_D,       // d, cyclic gravity correction of the three-halo F2 term
  BH_NCOEFF   // number of redshift-dependent coefficients
};

// Each side table stores k in h/Mpc and P_lin(k,0) in (Mpc/h)^3 in
// successive planes, ordered s <= k <= l <= k + s. The first three
// shape planes are the one-halo shape terms A in (h/Mpc)^2, alpha and
// beta. The four optional planes store A*u^alpha, b*u^beta,
// A*(1+u*v)^alpha and b*(1+u*v)^beta, where u = s/k and v = (l-k)/s.
// All arrays are contiguous in C order. A zero return means success;
// the caller discards the output on a nonzero return.
//
// Names of the three triangle sides, sorted: s = short, k = middle,
// l = long, all in h/Mpc. The grid axes are z, ln k, ln u and v. The
// function reads only its arguments and writes only output (and
// team_size); it keeps no state between calls.
int bihalofit_fill_baseline_table(
    int nz,                     // redshift rows
    int nk,                     // middle-side samples
    int nu,                     // short/middle ratios
    int nv,                     // long-side gaps per ratio
    const double* middle,       // [2,nk]
    const double* small,        // [2,nk,nu]
    const double* large,        // [2,nk,nu,nv]
    const double* shape,        // [3 or 7,nz,nu,nv], see model.py
    int planes,                 // three fit parameters, optionally four factors
    const double* coefficients, // [nz,BH_NCOEFF]
    int nthreads,               // requested team, 0 uses the OpenMP default
    int* team_size,             // optional, actual workers in the fill region
    double* output              // [nz,nk,nu,nv] ln B, B in (Mpc/h)^6
  );

#ifdef __cplusplus
}
#endif
#endif
