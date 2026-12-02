// REPT one-loop density and velocity moments, following the Eulerian
// implementation of Chen, Vlah and White. See LICENSE.velocileptors.
#include <complex.h>
#include <fftw3.h>
#include <gsl/gsl_sf_gamma.h>
#include <limits.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "cosmolike/basics.h"
#include "log.c/src/log.h"
#include "pt_rept.h"

enum rept_correlation {
  XI00,
  XI20,
  XI40,
  XI0M2,
  XI2M2,
  XI1M1,
  XI3M1,
  XI11,
  XI31,
  REPT_NXI
};
enum rept_term {
  B2B2,
  B2BS,
  BSBS,
  Q1,
  Q2,
  Q5,
  R10,
  R12,
  R14,
  R21,
  R23,
  P1_B1B2,
  P1_B1BS,
  P2_0,
  P2_2,
  P3_1,
  P3_3,
  P4_0,
  P4_2,
  P4_4,
  Q8,
  QS2,
  U2_0,
  U2_2,
  SHEAR_0,
  SHEAR_2,
  GAMMA_TRACE_U1,
  KAPPA_A0,
  KAPPA_B0,
  KAPPA_B2,
  REPT_NTERM
};

typedef struct {
  int n;
  int padded;
  int pad_left;
  int workers;
  size_t complex_stride;
  size_t row_stride;
  double kmin;
  double kmax;
  double* k;
  double* q;
  double* real;
  fftw_complex* freq;
  fftw_complex* kernel;
  // For each Bessel order, the low-ringing dual grid differs by one
  // constant log shift. These maps interpolate linearly in physical q/k.
  int offset[5];
  double fraction[5];
  double shift[5];
  double* fields;   // [full/smooth][correlation][n]
  double* products; // [full/smooth][inverse Hankel term][n]
  double* moments;  // [full/smooth][31][n], before exterior interpolation
  double* weights;  // [k/q][three tilts][input/output][n]
  double* preg;     // both regulated spectra on the internal k grid
  fftw_plan forward;
  fftw_plan inverse;
} rept_workspace;

static rept_workspace rept;

void reset_pt_rept(void)
{
  if (rept.forward != NULL) {
    fftw_destroy_plan(rept.forward);
  }
  if (rept.inverse != NULL) {
    fftw_destroy_plan(rept.inverse);
  }
  fftw_free(rept.freq);
  fftw_free(rept.real);
  fftw_free(rept.kernel);
  free(rept.k);
  free(rept.q);
  free(rept.moments);
  free(rept.weights);
  free(rept.preg);
  free(rept.fields);
  free(rept.products);
  rept = (rept_workspace){0};
}

// The Fourier modes in ln k require the spherical-Bessel Mellin transform
// U_l(z) = sqrt(pi) 2^(z-2) Gamma[(l+z)/2] / Gamma[(3+l-z)/2],
// with z = tilt + i omega. The gamma phases determine the low-ringing grid.
static double complex rept_mellin(int ell, double tilt, double omega)
{
  gsl_sf_result a;
  gsl_sf_result b;
  gsl_sf_result phase_a;
  gsl_sf_result phase_b;
  if (gsl_sf_lngamma_complex_e((ell + tilt) * 0.5, omega * 0.5, &a, &phase_a)
      || gsl_sf_lngamma_complex_e((3 + ell - tilt) * 0.5, -omega * 0.5, &b,
                                  &phase_b)) {
    log_fatal("pt_rept: invalid Mellin coefficient at ell=%d frequency=%g", ell,
              omega);
    exit(EXIT_FAILURE);
  }
  const double phase = omega * log(2.0) + phase_a.val - phase_b.val;
  const double norm = sqrt(M_PI) * exp((tilt - 2.0) * log(2.0) + a.val - b.val);
  return norm * (cos(phase) + I * sin(phase));
}

// Geometry depends only on the two endpoints, logical length and team size.
// A change rebuilds grids, kernels and aligned scratch. Every spectrum call
// overwrites the physical rows, including calls with the same geometry.
static void rept_prepare(int n, double kmin, double kmax, int workers)
{
  if (rept.n == n && rept.kmin == kmin && rept.kmax == kmax
      && rept.workers == workers) {
    return;
  }
  reset_pt_rept();
  int half = 1;
  while (half < n) {
    if (half > INT_MAX / 4) {
      log_fatal("pt_rept: %d samples exceed FFTW's 1d length", n);
      exit(EXIT_FAILURE);
    }
    half *= 2;
  }
  const int padded = 2 * half;
  // Each complex slice holds the Hermitian half-spectrum. Preserve FFTW's
  // alignment when a different OpenMP worker executes the shared plan.
  const size_t stride = ((size_t)half + 1 + 3) / 4 * 4;
  // One cache line holds eight doubles. Rounding the physical row stride
  // separates adjacent workers even when the logical grid has 7999 points.
  const size_t row_stride = ((size_t)n + 7) / 8 * 8;
  if ((size_t)workers > SIZE_MAX / sizeof(fftw_complex) / stride
      || row_stride > SIZE_MAX / sizeof(double) / 62
      || stride > SIZE_MAX / sizeof(fftw_complex) / 5) {
    log_fatal("pt_rept: workspace size overflow for %d samples, %d workers", n,
              workers);
    exit(EXIT_FAILURE);
  }
  rept.n = n;
  rept.padded = padded;
  rept.pad_left = padded - n - (padded - n) / 2;
  rept.workers = workers;
  rept.complex_stride = stride;
  rept.row_stride = row_stride;
  rept.kmin = kmin;
  rept.kmax = kmax;
  rept.real = fftw_alloc_real((size_t)workers * padded);
  rept.freq = fftw_alloc_complex((size_t)workers * stride);
  rept.kernel = fftw_alloc_complex(5 * stride);
  rept.k = malloc1d(n);
  rept.q = malloc1d(n);
  rept.moments = malloc1d_generic(62 * row_stride, sizeof(double));
  rept.weights = malloc1d_generic(12 * row_stride, sizeof(double));
  rept.preg = malloc1d_generic(2 * row_stride, sizeof(double));
  rept.fields = malloc1d_generic(2 * REPT_NXI * row_stride, sizeof(double));
  rept.products = malloc1d_generic(2 * REPT_NTERM * row_stride, sizeof(double));
  if (!rept.real || !rept.freq || !rept.kernel) {
    log_fatal("pt_rept: unable to allocate %d samples and %d worker slices", n,
              workers);
    exit(EXIT_FAILURE);
  }
  // As in non-Limber FFTLog, planning is serial. The plans describe a single
  // real transform and its inverse. Workers later supply their own aligned
  // arrays to FFTW's new-array execute functions.
  rept.forward =
      fftw_plan_dft_r2c_1d(padded, rept.real, rept.freq, FFTW_ESTIMATE);
  rept.inverse =
      fftw_plan_dft_c2r_1d(padded, rept.freq, rept.real, FFTW_ESTIMATE);
  if (!rept.forward || !rept.inverse) {
    log_fatal("pt_rept: FFTW failed to plan %d samples", padded);
    exit(EXIT_FAILURE);
  }
  for (int t = 1; t < workers; t++) {
    if (fftw_alignment_of(rept.real + (size_t)t * padded)
            != fftw_alignment_of(rept.real)
        || fftw_alignment_of((double*)(rept.freq + (size_t)t * stride))
               != fftw_alignment_of((double*)rept.freq)) {
      log_fatal("pt_rept: incompatible FFTW new-array alignment in worker %d",
                t);
      exit(EXIT_FAILURE);
    }
  }
  const double lnkmin = log(kmin);
  const double lnkmax = log(kmax);
  const double delta = (lnkmax - lnkmin) / (n - 1);
  if (!isfinite(M_PI / delta) || !(delta > 0)) {
    log_fatal("pt_rept: endpoints do not define a resolvable log grid");
    exit(EXIT_FAILURE);
  }
  for (int i = 0; i < n; i++) {
    rept.k[i] = exp(lnkmin + delta * i);
    rept.q[i] = exp(-lnkmax + delta * i);
  }
  rept.k[0] = kmin;
  rept.k[n - 1] = kmax;
  rept.q[0] = 1.0 / kmax;
  rept.q[n - 1] = 1.0 / kmin;
  for (int ell = 0; ell < 5; ell++) {
    const double tilt = fmax(1.5 - ell, 0.0);
    const double lnxy =
        delta / M_PI * carg(rept_mellin(ell, tilt, M_PI / delta));
    const double steps = fmax(0.0, 1.0 - lnxy / delta);
    rept.offset[ell] = (int)floor(steps);
    rept.fraction[ell] =
        expm1((steps - rept.offset[ell]) * delta) / expm1(delta);
    rept.shift[ell] = exp(lnxy - delta);
    fftw_complex* kernel = rept.kernel + (size_t)ell * stride;
    for (int m = 0; m <= half; m++) {
      const double omega = (2.0 * M_PI / padded / delta) * m;
      kernel[m] = rept_mellin(ell, tilt, omega) * cexp(-I * omega * lnxy);
    }
    kernel[half] = creal(kernel[half]);
  }
  for (int from_k = 0; from_k < 2; from_k++) {
    const double* axis = from_k ? rept.k : rept.q;
    const double* dual = from_k ? rept.q : rept.k;
    const double norm =
        (from_k ? 1.0 / (2.0 * M_PI * M_PI) : 4.0 * M_PI) / padded;
    for (int ell = 0; ell < 3; ell++) {
      double* in = rept.weights + (size_t)(from_k * 3 + ell) * 2 * row_stride;
      double* out = in + row_stride;
      for (int i = 0; i < n; i++) {
        const double x = axis[i];
        const double y = dual[i] * rept.shift[ell];
        in[i] =
            ell == 0 ? x * sqrt(x) : (ell == 1 ? x * x * sqrt(x) : x * x * x);
        out[i] = ell == 0 ? norm / (y * sqrt(y))
                          : (ell == 1 ? norm / sqrt(y) : norm);
      }
    }
  }
}

// Input is on k or q; output on the reciprocal endpoint-inclusive grid.
// The reference uses the Hermitian (forward-sign) FFT on the product,
// equivalent to taking its conjugate before a c2r inverse.
static void
rept_hankel(int ell, int from_k, const double* input, double* output)
{
  const int n = rept.n;
  const size_t row_stride = rept.row_stride;
  const int padded = rept.padded;
#ifdef _OPENMP
  const int t = omp_get_thread_num();
#else
  const int t = 0;
#endif
  double* real = rept.real + (size_t)t * padded;
  fftw_complex* freq = rept.freq + (size_t)t * rept.complex_stride;
  const fftw_complex* kernel = rept.kernel + (size_t)ell * rept.complex_stride;
  const int tilt_row = ell < 2 ? ell : 2;
  const double* restrict in_weight =
      rept.weights + (size_t)(from_k * 3 + tilt_row) * 2 * row_stride;
  const double* restrict out_weight = in_weight + row_stride;
  memset(real, 0, (size_t)rept.pad_left * sizeof(double));
  memset(real + rept.pad_left + n, 0,
         (size_t)(padded - rept.pad_left - n) * sizeof(double));
  double* restrict physical = real + rept.pad_left;
#pragma omp simd
  for (int i = 0; i < n; i++) {
    physical[i] = in_weight[i] * input[i];
  }
  fftw_execute_dft_r2c(rept.forward, real, freq);
  for (int m = 0; m <= padded / 2; m++) {
    freq[m] = conj(freq[m] * kernel[m]);
  }
  fftw_execute_dft_c2r(rept.inverse, freq, real);
  // Conjugating the Fourier product reflects the centered input buffer.
  // Crop its inverse at the right input padding (one cell less for odd n).
  physical = real + (padded - n - rept.pad_left);
#pragma omp simd
  for (int i = 0; i < n; i++) {
    physical[i] *= out_weight[i];
  }
  const int offset = rept.offset[ell];
  const double w = rept.fraction[ell];
  for (int i = 0; i < n; i++) {
    const int j = i + offset;
    output[i] = j < n - 1 ? physical[j] + w * (physical[j + 1] - physical[j])
                          : physical[n - 1];
  }
}

// xi_l^m(q) = integral dk k^(2+m) P_reg(k) j_l(kq)/(2 pi^2).
// Products of these correlations at one separation q supply the bias,
// density and velocity loop integrands. Their inverse Hankel transforms
// produce the k-dependent loop contractions used in all 31 moment rows.
static void rept_integrands(int shape)
{
  const int n = rept.n;
  const size_t row_stride = rept.row_stride;
  const double* xi = rept.fields + (size_t)shape * REPT_NXI * row_stride;
  double* rows[REPT_NTERM];
  for (int term = 0; term < REPT_NTERM; term++) {
    rows[term] =
        rept.products + ((size_t)shape * REPT_NTERM + term) * row_stride;
  }
  for (int i = 0; i < n; i++) {
    const double xi00 = xi[XI00 * row_stride + i];
    const double xi20 = xi[XI20 * row_stride + i];
    const double xi40 = xi[XI40 * row_stride + i];
    // Wick contractions of the quadratic density and tidal operators.
    rows[B2B2][i] = 0.5 * xi00 * xi00;
    rows[B2BS][i] = (4.0 / 3.0) * xi20 * xi20;
    rows[BSBS][i] = 2.0
                    * ((4.0 / 45.0) * xi00 * xi00 + (8.0 / 63.0) * xi20 * xi20
                       + (8.0 / 35.0) * xi40 * xi40);
    const double xi1m1 = xi[XI1M1 * row_stride + i];
    const double xi3m1 = xi[XI3M1 * row_stride + i];
    const double xi11 = xi[XI11 * row_stride + i];
    const double xi31 = xi[XI31 * row_stride + i];
    // The displacement covariance is X(q) delta_ij + Y(q) qhat_i qhat_j.
    // U(q) is the density-displacement cross-correlation.
    const double Y = 2.0 * xi[XI2M2 * row_stride + i];
    const double X =
        (2.0 / 3.0)
        * (xi[XI0M2 * row_stride] - xi[XI0M2 * row_stride + i] - 0.5 * Y);
    const double U = -xi1m1;
    const double q = rept.q[i];
    // R integrals exclude the 4 pi in the other inverse transforms.
    rows[Q1][i] = 8.0 / 15 * xi00 * xi00 - 16.0 / 21 * xi20 * xi20
                  + 8.0 / 35 * xi40 * xi40;
    rows[Q2][i] = 4.0 / 5 * xi00 * xi00 - 4.0 / 7 * xi20 * xi20
                  - 8.0 / 35 * xi40 * xi40 - 4.0 / 5 * xi11 * xi1m1
                  + 4.0 / 5 * xi31 * xi3m1;
    rows[Q5][i] = 2.0 / 3 * (xi00 * xi00 - xi20 * xi20)
                  - 2.0 / 5 * (xi11 * xi1m1 - xi31 * xi3m1);
    rows[R10][i] = xi00 / (4.0 * M_PI * q);
    rows[R12][i] = xi20 / (4.0 * M_PI * q);
    rows[R14][i] = xi40 / (4.0 * M_PI * q);
    rows[R21][i] = xi1m1 / (4.0 * M_PI * q);
    rows[R23][i] = xi3m1 / (4.0 * M_PI * q);
    rows[P1_B1B2][i] = -2.0 * U * xi00;
    rows[P1_B1BS][i] = -8.0 * (2.0 * xi1m1 / 15 - xi3m1 / 5) * xi20;
    rows[P2_0][i] = -0.5 * X * xi00 + (-0.5 * Y * xi00 - U * U) / 3;
    rows[P2_2][i] = (-2.0 / 3.0) * (-0.5 * Y * xi00 - U * U);
    rows[P3_1][i] = U * (X + 0.6 * Y);
    rows[P3_3][i] = -0.4 * U * Y;
    rows[P4_0][i] = X * X / 8 + X * Y / 12 + Y * Y / 40;
    rows[P4_2][i] = -X * Y / 6 - Y * Y / 14;
    rows[P4_4][i] = Y * Y / 35;
    rows[Q8][i] = (2.0 / 3.0) * (xi00 * xi00 - xi20 * xi20);
    rows[QS2][i] = (-4.0 / 15.0) * xi00 * xi00 + (20.0 / 21.0) * xi20 * xi20
                   - (24.0 / 35.0) * xi40 * xi40;
    rows[U2_0][i] = (2.0 / 3.0) * U * U;
    rows[U2_2][i] = (-4.0 / 3.0) * U * U;
    rows[GAMMA_TRACE_U1][i] = 2 * U * (5 * X + 3 * Y);
    rows[KAPPA_A0][i] = 15 * X * X + 10 * X * Y + 3 * Y * Y;
    rows[KAPPA_B0][i] = 5 * X * X + X * Y + (7 * X * Y + 3 * Y * Y) / 3;
    rows[KAPPA_B2][i] = (-2.0 / 3.0) * (7 * X * Y + 3 * Y * Y);
    const double j2 = 2 * xi1m1 / 15 - xi3m1 / 5;
    const double j3 = -(xi1m1 + xi3m1) / 5;
    const double j4 = xi3m1;
    const double xs2 = 4 * j3 * j3;
    const double ys2 = 6 * j2 * j2 + 8 * j2 * j3 + 4 * j2 * j4 + 4 * j3 * j3
                       + 8 * j3 * j4 + 2 * j4 * j4;
    rows[SHEAR_0][i] = 2 * xs2 + (2.0 / 3.0) * ys2;
    rows[SHEAR_2][i] = (-4.0 / 3.0) * ys2;
  }
}

static void rept_transform_term(int shape, int term)
{
  const int n = rept.n;
  const size_t row_stride = rept.row_stride;
  double* data =
      rept.products + ((size_t)shape * REPT_NTERM + term) * row_stride;
  static const int ell[REPT_NTERM] = {0, 0, 0, 0, 0, 0, 0, 2, 4, 1,
                                      3, 1, 1, 0, 2, 1, 3, 0, 2, 4,
                                      0, 0, 0, 2, 0, 2, 1, 0, 0, 2};
  // The disconnected correlators approach a constant at large q. Subtract
  // the sampled endpoint before the inverse transform, as in the EPT tables.
  if (term <= BSBS || (term >= P1_B1B2 && term <= P4_4) || term >= U2_0) {
    const double endpoint = data[n - 1];
    for (int i = 0; i < n; i++) {
      data[i] -= endpoint;
    }
  }
  rept_hankel(ell[term], 0, data, data);
}

static void rept_assemble_moments(int shape)
{
  const int n = rept.n;
  const size_t row_stride = rept.row_stride;
  double* rows[REPT_NTERM];
  for (int term = 0; term < REPT_NTERM; term++) {
    rows[term] =
        rept.products + ((size_t)shape * REPT_NTERM + term) * row_stride;
  }
  for (int i = 0; i < n; i++) {
    const double k = rept.k[i];
    const double k2 = k * k;
    const double p = rept.preg[(size_t)shape * row_stride + i];
    const double r1 = k2 * p
                      * (8.0 / 15 * rows[R10][i] - 16.0 / 21 * rows[R12][i]
                         + 8.0 / 35 * rows[R14][i]);
    const double r2 =
        k2 * p
        * (-2.0 / 15 * rows[R10][i] - 2.0 / 21 * rows[R12][i]
           + 8.0 / 35 * rows[R14][i] + k * 0.4 * (rows[R21][i] - rows[R23][i]));
    // The common linear piece cancels analytically from the cubic bias row.
    const double matter =
        p + 9.0 / 98 * rows[Q1][i] + 10.0 / 21 * r1
        + 3.0 / 7 * (2 * r2 + rows[Q2][i])
        + k2 * k2 * (rows[P4_0][i] + rows[P4_2][i] + rows[P4_4][i]);
    const double lag_b1_loop = 10.0 / 21 * r1
                               + (6 * r1 + 12 * r2 + 6 * rows[Q5][i]) / 7
                               + k * k2 * (rows[P3_1][i] + rows[P3_3][i]);
    const double lag_b1sq_loop =
        6.0 / 7 * (r1 + r2) + k2 * (rows[P2_0][i] + rows[P2_2][i]);
    const double lag_b1b2 = k * rows[P1_B1B2][i];
    const double lag_b1bs = k * rows[P1_B1BS][i];
    const double b2b2 = rows[B2B2][i];
    const double b2bs = rows[B2BS][i];
    const double bsbs = rows[BSBS][i];
    // One, two and three time derivatives of the disconnected terms reuse
    // the same Hankel products: Xdot=Xddot=X, Ydot=Yddot=Y and Udot=U.
    double* out = rept.moments + (size_t)shape * 31 * row_stride + i;
    const double q1 = rows[Q1][i];
    const double q2 = rows[Q2][i];
    const double q5 = rows[Q5][i];
    const double p2 = rows[P2_0][i] + rows[P2_2][i];
    const double p3 = rows[P3_1][i] + rows[P3_3][i];
    const double p4 = rows[P4_0][i] + rows[P4_2][i] + rows[P4_4][i];
    const double u2 = rows[U2_0][i] + rows[U2_2][i];
    const double shear = rows[SHEAR_0][i] + rows[SHEAR_2][i];
    const double k3 = k * k2;
    const double v0 = (-2 * p - 2 * (18.0 / 98 * q1 + 20.0 / 21 * r1)
                       - 12.0 / 7 * (q2 + 2 * r2))
                          / k
                      - 4 * k3 * p4;
    const double v1 =
        (-2 * p - 3 * (12 * r2 + 6 * q5 + 6 * r1) / 7 - 30.0 / 21 * r1) / k
        - 3 * k2 * p3;
    const double v2 = -12.0 / 7 * (r1 + r2) / k - 2 * k * p2;
    const double v3 = -6.0 / 7 * rows[Q8][i] / k + k * u2;
    const double v4 = -rows[P1_B1B2][i];
    const double vs = -4.0 / 7 * rows[QS2][i] / k + k * shear;
    const double vbs = -rows[P1_B1BS][i];
    out[7 * row_stride] = v0 - v2 + 8.0 / 21 * v4 - 2.0 / 7 * vbs;
    out[8 * row_stride] = v2 - 8.0 / 21 * v4 + 2.0 / 7 * vbs;
    out[9 * row_stride] = v3 - v4;
    out[10 * row_stride] = v4;
    out[11 * row_stride] = vs - vbs;
    out[12 * row_stride] = vbs;
    out[13 * row_stride] =
        v1 - v0 - v2 - 8.0 / 21 * (v3 - v4) + 2.0 / 7 * (vs - vbs);

    // Project the trace and line-of-sight contractions of the velocity
    // dispersion tensor onto its monopole and quadrupole in the k direction.
    const double common = -2 * p - 2 * (36.0 / 98 * q1 + 30.0 / 21 * r1);
    const double kap_b = rows[KAPPA_B0][i] + rows[KAPPA_B2][i];
    const double kap_c = 24 * p4;
    const double trace_u = rows[GAMMA_TRACE_U1][i];
    const double longitudinal[5] = {
        (common - 30.0 / 7 * (q2 + 2 * r2)) / k2 - 12 * k2 * p4,
        -4 * (12 * r2 + 6 * q5 + 6 * r1) / (7 * k2) - 6 * k * p3, -2 * p2, u2,
        shear};
    const double trace[5] = {
        (common + 6.0 / 7 * (q1 - 5 * q2 + 4 * r1 - 10 * r2)) / k2
            - 0.5 * k2 * kap_b,
        -12.0 / 7 * (4 * r2 + 2 * q5) / k2 - k * trace_u, -6 * rows[P2_0][i],
        3 * rows[U2_0][i], 3 * rows[SHEAR_0][i]};
    for (int multipole = 0; multipole < 2; multipole++) {
      double raw[5];
      for (int b = 0; b < 5; b++) {
        const double monopole = trace[b] / 3;
        raw[b] = multipole == 0 ? monopole : longitudinal[b] - monopole;
      }
      double* dispersion = out + (size_t)(14 + 5 * multipole) * row_stride;
      dispersion[0] =
          raw[0] - raw[1] + raw[2] + 8.0 / 21 * raw[3] - 2.0 / 7 * raw[4];
      dispersion[row_stride] =
          raw[1] - 2 * raw[2] - 8.0 / 21 * raw[3] + 2.0 / 7 * raw[4];
      dispersion[2 * row_stride] = raw[2];
      dispersion[3 * row_stride] = raw[3];
      dispersion[4 * row_stride] = raw[4];
    }
    // Rank-three moments have two angular components and rank four has
    // three. These coefficients reconstruct their line-of-sight powers.
    const double gamma1 = 36.0 / 7 * (q2 + 2 * r2) / k3 + k * kap_c;
    const double gamma2 =
        -12.0 / 7 * (2 * r1 - 6 * r2 + q1 - 3 * q2) / k3 + k * kap_b;
    const double gamma1_bias = 6 * p3;
    const double g1_bias = 1.5 * (trace_u - gamma1_bias);
    const double g3_bias = 2.5 * gamma1_bias - 1.5 * trace_u;
    out[24 * row_stride] = 1.5 * (gamma2 - gamma1) - g1_bias;
    out[25 * row_stride] = g1_bias;
    out[26 * row_stride] = 2.5 * gamma1 - 1.5 * gamma2 - g3_bias;
    out[27 * row_stride] = g3_bias;
    const double kap_a = rows[KAPPA_A0][i];
    out[28 * row_stride] = (3.0 / 8.0) * (kap_a - 2 * kap_b + kap_c);
    out[29 * row_stride] = (3.0 / 4.0) * (-kap_a + 6 * kap_b - 5 * kap_c);
    out[30 * row_stride] = (3 * kap_a - 30 * kap_b + 35 * kap_c) / 8;
    // Eulerian density coefficients in order b1², b1*b2, b1*bs, b2²,
    // b2*bs, bs² and b1*b3. The first includes its exterior tree here.
    out[0] = matter;
    out[row_stride] = lag_b1b2 - 16.0 / 21 * b2b2 + 2.0 / 7 * b2bs;
    out[2 * row_stride] = lag_b1bs + 4.0 / 7 * bsbs - 8.0 / 21 * b2bs;
    out[3 * row_stride] = b2b2;
    out[4 * row_stride] = b2bs;
    out[5 * row_stride] = bsbs;
    out[6 * row_stride] = 2.0 * lag_b1sq_loop - lag_b1_loop
                          - 8.0 / 21 * lag_b1b2 + 2.0 / 7 * lag_b1bs;
  }
}

void pt_rept_moments(int n,
                     double kmin,
                     double kmax,
                     const double* p_full,
                     const double* p_smooth,
                     int nk,
                     const double* kout,
                     const double* plin_full_out,
                     const double* plin_smooth_out,
                     double cutoff,
                     double rbao,
                     double* out_full,
                     double* out_smooth,
                     double* sigma2_bao)
{
#ifdef _OPENMP
  const int workers = omp_get_max_threads();
  const int inside_parallel = omp_in_parallel();
#else
  const int workers = 1;
  const int inside_parallel = 0;
#endif
  if (inside_parallel || n < 4 || nk < 1 || !isfinite(kmin) || !isfinite(kmax)
      || !(kmin > 0.0 && kmin < kmax) || !isfinite(1.0 / kmin)
      || !isfinite(cutoff) || cutoff <= 0.0
      || !(rbao >= 1.0 / kmax && rbao <= 1.0 / kmin) || !p_full || !p_smooth
      || !kout || !out_full || !out_smooth || !sigma2_bao || !plin_full_out
      || !plin_smooth_out) {
    log_fatal("pt_rept: invalid grid, cutoff, BAO radius, buffers or parallel "
              "caller");
    exit(EXIT_FAILURE);
  }
  for (int i = 0; i < n; i++) {
    if (!isfinite(p_full[i]) || !isfinite(p_smooth[i]) || p_full[i] < 0.0
        || p_smooth[i] < 0.0) {
      log_fatal("pt_rept: invalid density power at index %d", i);
      exit(EXIT_FAILURE);
    }
  }
  rept_prepare(n, kmin, kmax, workers);
  const size_t row_stride = rept.row_stride;
  double last_k = kmax;
  for (int ell = 0; ell < 5; ell++) {
    last_k = fmin(
        last_k, rept.k[n - 1 - rept.offset[ell] - (rept.fraction[ell] > 0.0)]);
  }
  for (int i = 0; i < nk; i++) {
    if (!(kout[i] >= kmin && kout[i] <= last_k) || (i && kout[i] <= kout[i - 1])
        || !(plin_full_out[i] >= 0.0) || !isfinite(plin_full_out[i])
        || !(plin_smooth_out[i] >= 0.0) || !isfinite(plin_smooth_out[i])) {
      log_fatal("pt_rept: invalid exterior power or output k[%d]=%g; required "
                "increasing k in [%g,%g]",
                i, kout[i], kmin, last_k);
      exit(EXIT_FAILURE);
    }
  }
  for (int i = 0; i < n; i++) {
    const double x = rept.k[i] / cutoff;
    const double damp = exp(-x * x);
    rept.preg[i] = p_full[i] * damp;
    rept.preg[row_stride + i] = p_smooth[i] * damp;
  }
  static const int ell[REPT_NXI] = {0, 2, 4, 0, 2, 1, 3, 1, 3};
#pragma omp parallel for collapse(2) schedule(static)
  for (int shape = 0; shape < 2; shape++) {
    for (int row = 0; row < REPT_NXI; row++) {
      double* field =
          rept.fields + ((size_t)shape * REPT_NXI + row) * row_stride;
      const double* power = rept.preg + (size_t)shape * row_stride;
      for (int i = 0; i < n; i++) {
        const double k = rept.k[i];
        if (row <= XI40) {
          field[i] = power[i];
        } else if (row <= XI2M2) {
          field[i] = power[i] / (k * k);
        } else if (row <= XI3M1) {
          field[i] = power[i] / k;
        } else {
          field[i] = power[i] * k;
        }
      }
      rept_hankel(ell[row], 1, field, field);
    }
  }
  // The smooth anchor supplies Sigma_BAO^2 = X(rbao) + Y(rbao)/3.
  // In this combination the xi_2^-2 terms cancel. The release evaluates
  // the zero-lag xi_0^-2 term at the first sampled separation.
  const double* xi0m2 = rept.fields + (size_t)(REPT_NXI + XI0M2) * row_stride;
  int i_bao = 0;
  while (i_bao + 2 < n && rept.q[i_bao + 1] < rbao) {
    i_bao++;
  }
  const double w_bao =
      (rbao - rept.q[i_bao]) / (rept.q[i_bao + 1] - rept.q[i_bao]);
  *sigma2_bao =
      (2.0 / 3.0)
      * (xi0m2[0] - (xi0m2[i_bao] + w_bao * (xi0m2[i_bao + 1] - xi0m2[i_bao])));

  if (!isfinite(*sigma2_bao)) {
    log_fatal("pt_rept: nonfinite BAO displacement at r=%g", rbao);
    exit(EXIT_FAILURE);
  }

#pragma omp parallel for schedule(static)
  for (int shape = 0; shape < 2; shape++) {
    rept_integrands(shape);
  }

#pragma omp parallel for collapse(2) schedule(static)
  for (int shape = 0; shape < 2; shape++) {
    for (int term = 0; term < REPT_NTERM; term++) {
      rept_transform_term(shape, term);
    }
  }
#pragma omp parallel for schedule(static)
  for (int shape = 0; shape < 2; shape++) {
    rept_assemble_moments(shape);
    // Match EPT's exterior subtraction at exactly the requested k. The
    // four tree-bearing rows use the caller's input interpolation there.
    const double* plin = shape == 0 ? plin_full_out : plin_smooth_out;
    double* output = shape == 0 ? out_full : out_smooth;
    int j = 0;
    for (int i = 0; i < nk; i++) {
      while (j + 2 < n && rept.k[j + 1] < kout[i]) {
        j++;
      }
      const double w = (kout[i] - rept.k[j]) / (rept.k[j + 1] - rept.k[j]);
      for (int row = 0; row < 31; row++) {
        const double* data =
            rept.moments + ((size_t)shape * 31 + row) * row_stride;
        double value = data[j] + w * (data[j + 1] - data[j]);
        if (row == 0) {
          value -= plin[i];
        }
        if (row == 7) {
          value += 2 * plin[i] / kout[i];
        }
        if (row == 14) {
          value += (2.0 / 3.0) * plin[i] / (kout[i] * kout[i]);
        }
        if (row == 19) {
          value += (4.0 / 3.0) * plin[i] / (kout[i] * kout[i]);
        }
        if (!isfinite(value)) {
          log_fatal("pt_rept: nonfinite loop moment at k=%g row=%d", kout[i],
                    row);
          exit(EXIT_FAILURE);
        }
        output[(size_t)row * nk + i] = value;
      }
    }
  }
}
