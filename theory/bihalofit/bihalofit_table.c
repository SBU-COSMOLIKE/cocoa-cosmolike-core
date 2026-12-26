// Takahashi et al. (2019, arXiv:1911.07886), Appendix B; numerical
// conventions in model.py.
//
// The matter bispectrum B(k1, k2, k3, z) is the three-point correlation of
// the matter density in Fourier space: the three wavevectors close a
// triangle, so B depends on the three side lengths and the redshift.
// BiHalofit is a fitting formula calibrated on N-body simulations of
// dark matter only.
//
// The matter bispectrum B = B_1h + B_3h combines a small-scale one-halo
// fit with a three-halo term based on the large-scale tree-level F2 kernel
// (the second-order perturbation-theory kernel), fitted effective powers
// P_eff, damping and cyclic d*q corrections.
// For sides s <= k <= l we tabulate ln B on (z, ln k, ln u, v), where
// u = s/k and v = (l-k)/s. A SIMDe v4d packs four 64-bit doubles in one
// AVX2 register (x86-64) or two NEON registers (arm64). Each lane evaluates
// a triangle at a different v and the same z, k, u. The per-triangle
// arithmetic is in bihalofit_kernel.h; this file holds the OpenMP driver.
#include <omp.h>
#include "bihalofit_kernel.h"

// ---------------------------------------------------------------------------
// Fill the table ln B[iz][ik][iu][iv] of the BiHalofit bispectrum.
//
// Steps:
// - check every input: the axis sizes, finite fit coefficients with a
//   positive R_nl and c, finite shape planes, and positive factored
//   planes when planes = 7;
// - prepare the binomial coefficients of the squeezed-triangle expansion
//   once per redshift;
// - per middle side k (one OpenMP worker each): compute the F2 weights of
//   every (u, v) triangle once, then for each redshift evaluate the
//   one-halo and three-halo terms row by row (bihalofit_row).
//
// Parameters: see bihalofit_table.h. Sides in h/Mpc, P_lin(k, 0) in
// (Mpc/h)^3, output ln B with B in (Mpc/h)^6.
//
// Returns:
//   0 on success; 1 on an invalid input, a failed allocation or a
//   nonfinite or nonpositive B (the output is then not usable)
// ---------------------------------------------------------------------------
int bihalofit_fill_baseline_table(
    int nz,                     // redshift rows
    int nk,                     // middle-side samples
    int nu,                     // short/middle ratios
    int nv,                     // long-side gaps per ratio
    const double* middle,       // [2,nk], k and its linear power
    const double* small,        // [2,nk,nu], s and its linear power
    const double* large,        // [2,nk,nu,nv], l and its linear power
    const double* shape,        // [planes,nz,nu,nv], fixed across k
    int planes,                 // original 3 or factored 7
    const double* coefficients, // [nz,BH_NCOEFF]
    int nthreads,               // requested team, 0 uses the OpenMP default
    int* team_size,             // optional, actual workers in the fill region
    double* output              // [nz,nk,nu,nv], ln B
  )
{
  if (nthreads < 0 || nz < 4 || nk < 4 || nu < 4 || nv < 4 || (planes != 3 && planes != 7) ||
      !middle || !small || !large || !shape || !coefficients || !output ||
      SIZE_MAX/sizeof(double)/nz/nk/nu < (size_t)nv ||
      SIZE_MAX/sizeof(double)/nz/planes/nu < (size_t)nv) {
    return 1;
  }
  const size_t shapes = (size_t)nu*nv;
  const size_t nsmall = (size_t)nk*nu;
  const size_t nlarge = (size_t)nk*shapes;
  const size_t stride = (size_t)nz*shapes;

  // Check the fitted coefficients before evaluating products or reciprocals.
  // A negative radius and a negative wavenumber could give a positive q.
  for (int iz=0; iz<nz; iz++) {
    const double* c = coefficients+(size_t)iz*BH_NCOEFF;
    for (int i=0; i<BH_NCOEFF; i++) {
      if (!isfinite(c[i])) return 1;
    }
    if (!(c[BH_RADIUS] > 0.0 && c[BH_C] > 0.0)) return 1;
  }
  // Require finite amplitude, alpha and beta in either layout.
  for (size_t i=0; i<3*stride; i++) {
    if (!isfinite(shape[i])) return 1;
  }
  // These four planes must contain normal positive factors. The scalar
  // fallback reads only planes 0..2 and would hide malformed factored input.
  if (planes == 7) {
    for (size_t i=3*stride; i<7*stride; i++) {
      if (!(shape[i] >= DBL_MIN && isfinite(shape[i]))) return 1;
    }
  }

  // The binomial coefficients depend only on z and are read-only
  // throughout the OpenMP loop.
  binomial_row* binomial = malloc((size_t)nz*sizeof(*binomial));
  if (!binomial) return 1;
  for (int iz = 0; iz < nz; iz++) {
    const double* c = coefficients+(size_t)iz*BH_NCOEFF;
    binomial[iz].mu = prepare_binomial(c[BH_MU]);
    binomial[iz].nu = prepare_binomial(c[BH_NU]);
  }

  // One worker owns an entire k slice. Its five 97 by 33 weight rows
  // occupy about 125 KiB and serve all 49 redshifts of the default grid.
  // Slices write disjoint output cells, so worker order cannot change B.
  int invalid = 0;
  // A library loaded earlier can have set this runtime's default team
  // to one. Request workers here without changing that library's setting.
  if (nthreads == 0) nthreads = omp_get_max_threads();
  if (nthreads > nk) nthreads = nk;
  #pragma omp parallel num_threads(nthreads) if(nthreads > 1) reduction(|:invalid)
  {
    // Only the primary worker reports the team. The caller reads it
    // after the parallel region has completed.
    if (team_size && omp_get_thread_num() == 0) {
      *team_size = omp_get_num_threads();
    }
    double* weights = malloc(NWEIGHT*shapes*sizeof(double));
    if (!weights) invalid = 1;
    #pragma omp for schedule(static)
    // Loop over k first to reuse all five weight rows at every redshift.
    for (int ik=0; ik<nk; ik++) {
      if (invalid) continue;
      const double k = middle[ik];
      const size_t start = (size_t)ik*shapes;
      if (!(k > 0.0 && isfinite(k))) {
        invalid = 1;
        continue;
      }
      for (int iu=0; iu<nu; iu++) {
        const double s = small[(size_t)ik*nu+iu];
        if (!(s > 0.0 && isfinite(s))) {
          invalid = 1;
          break;
        }
        for (int iv=0; iv<nv; iv++) {
          const size_t j = (size_t)iu*nv+iv;
          const double l = large[start+j];
          if (!(l > 0.0 && isfinite(l))) {
            invalid = 1;
            break;
          }
          // Precompute the stable F2 weights for this triangle.
          triangle_weights(s,k,l,shapes,weights+j);
        }
        if (invalid) break;
      }
      if (invalid) continue;

      for (int iz=0; iz<nz; iz++) {
        const double* c = coefficients+(size_t)iz*BH_NCOEFF;
        const size_t row = (size_t)iz*nlarge+start;
        fixed_legs f = prepare_middle(c, k, middle[(size_t)nk+ik]);
        const double factor1 = 1.0+1.0/(c[BH_C]*f.q1);

        for (int iu=0; iu<nu; iu++) {
          const size_t is = (size_t)ik*nu+iu;
          f.q0 = small[is]*c[BH_RADIUS];
          // P_eff on the short leg is shared by all v in this row.
          f.p0 = effective(f.q0,small[nsmall+is],c);
          // Precompute the one-halo suppression and three-halo damping
          // of the fixed pair once, leaving only the long leg inside v.
          f.inv01 = 1.0/((1.0+1.0/(c[BH_C]*f.q0))*factor1);
          f.damping = 1.0/(1.0+c[BH_E]*f.q0)/(1.0+c[BH_E]*f.q1);
          // At k/s > 100 the difference P(k)-P(l) is cancellation-sensitive.
          const int squeezed = small[is] < 0.01*k;

          const size_t off = (size_t)iu*nv;
          const double* wave = large+start+off;
          invalid |= bihalofit_row(f, c, binomial+iz, wave, wave+nlarge,
              shape+(size_t)iz*shapes+off, stride, planes, weights+off,
              shapes, squeezed, nv, 1, output+row+off);
        }
      }
    }
    free(weights);
  }
  free(binomial);
  return invalid;
}
