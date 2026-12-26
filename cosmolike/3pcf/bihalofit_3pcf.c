// Direct evaluation of Takahashi et al. (2019), Appendix B. The table
// producer and this reader share one guarded implementation of B4-B6.
#include <limits.h>
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "bihalofit_3pcf.h"
#include "physics_grid_3pcf.h"
#include "theory/bihalofit/bihalofit_kernel.h"
#include "cosmolike/basics.h"
#include "log.c/src/log.h"

struct bihalofit_row_3pcf {
  double c[BH_NCOEFF];
  double loga, gamma, logalpha, alpha_shape, logbeta;
  binomial_row binomial;
};

static int uniform_axis(const double* x, int n)
{
  if (!x || n < 2 || !isfinite(x[0])) return 0;
  const double step = (x[n-1]-x[0])/(n-1);
  if (!(step > 0.0 && isfinite(step) && isfinite(1.0/step))) return 0;
  const double scale = fmax(1.0, fmax(fabs(x[0]), fabs(x[n-1])));
  for (int i=1; i<n; i++) {
    if (!(isfinite(x[i]) && x[i] > x[i-1]
          && fabs(x[i]-(x[0]+i*step)) <= 256.0*DBL_EPSILON*scale)) {
      return 0;
    }
  }
  return 1;
}

const char* bihalofit_input_error_3pcf(
  const bihalofit_input_3pcf* fit, double z_min, double z_max)
{
  if (!fit || !fit->growth || !fit->radius || !fit->neff || !fit->sigma8
      || !fit->omega_m || !fit->linear_logp
      || !uniform_axis(fit->fit_z, fit->nfit)
      || !uniform_axis(fit->growth_z, fit->ngrowth)
      || !uniform_axis(fit->linear_logk, fit->nlinear)) {
    return "BiHalofit needs finite, increasing uniform axes and complete curves";
  }
  if (!(0.0 == fit->fit_z[0] && 0.0 == fit->growth_z[0]
        && z_min >= 0.0 && z_max > z_min
        && z_max <= fit->fit_z[fit->nfit-1]
        && z_max <= fit->growth_z[fit->ngrowth-1])) {
    return "BiHalofit curves do not cover the redshift domain";
  }
  if (!(isfinite(fit->low_slope) && isfinite(fit->high_slope)
        && isfinite(fit->ns))) {
    return "BiHalofit slopes and spectral index must be finite";
  }
  for (int i=0; i<fit->nfit; i++) {
    if (!(fit->radius[i] > 0.0 && isfinite(fit->radius[i])
          && fit->sigma8[i] > 0.0 && isfinite(fit->sigma8[i])
          && fit->omega_m[i] > 0.0 && isfinite(fit->omega_m[i])
          && isfinite(fit->neff[i]))) {
      return "BiHalofit requires positive radius, sigma8 and Omega_m, and finite neff";
    }
  }
  for (int i=0; i<fit->ngrowth; i++) {
    if (!(fit->growth[i] > 0.0 && isfinite(fit->growth[i]))) {
      return "BiHalofit growth must be finite and positive";
    }
  }
  for (int i=0; i<fit->nlinear; i++) {
    if (!isfinite(fit->linear_logp[i])) return "Nonfinite BiHalofit ln P";
  }
  return NULL;
}

static const double* copy_curve(double** dst, const double* src, int n)
{
  const double* row = memcpy(*dst, src, (size_t)n*sizeof(double));
  *dst += n;
  return row;
}

// One allocation owns the descriptor and all nine arrays, including
// the independent redshift grids of the growth and variance fits.
bihalofit_input_3pcf* bihalofit_copy_3pcf(const bihalofit_input_3pcf* f)
{
  if (!f) return NULL;
  const uint64_t size = 5ULL*f->nfit + 2ULL*f->ngrowth + 2ULL*f->nlinear;
  if (size > (SIZE_MAX-sizeof(*f))/sizeof(double)) {
    log_fatal("BiHalofit: input size overflow");
    exit(1);
  }
  bihalofit_input_3pcf* out = calloc1d_generic(1,
      sizeof(*f)+(size_t)size*sizeof(double));
  double* dst = (double*) (out+1);
  *out = *f;
  out->fit_z = copy_curve(&dst, f->fit_z, f->nfit);
  out->radius = copy_curve(&dst, f->radius, f->nfit);
  out->neff = copy_curve(&dst, f->neff, f->nfit);
  out->sigma8 = copy_curve(&dst, f->sigma8, f->nfit);
  out->omega_m = copy_curve(&dst, f->omega_m, f->nfit);
  out->growth_z = copy_curve(&dst, f->growth_z, f->ngrowth);
  out->growth = copy_curve(&dst, f->growth, f->ngrowth);
  out->linear_logk = copy_curve(&dst, f->linear_logk, f->nlinear);
  out->linear_logp = copy_curve(&dst, f->linear_logp, f->nlinear);
  return out;
}

int bihalofit_equal_3pcf(
  const bihalofit_input_3pcf* a, const bihalofit_input_3pcf* b)
{
  if (!a || !b) return a == b;
  const size_t z = (size_t)a->nfit*sizeof(double);
  const size_t g = (size_t)a->ngrowth*sizeof(double);
  const size_t k = (size_t)a->nlinear*sizeof(double);
  return a->nfit == b->nfit && a->ngrowth == b->ngrowth
    && a->nlinear == b->nlinear && a->ns == b->ns
    && a->low_slope == b->low_slope && a->high_slope == b->high_slope
    && !memcmp(a->fit_z, b->fit_z, z) && !memcmp(a->radius, b->radius, z)
    && !memcmp(a->neff, b->neff, z) && !memcmp(a->sigma8, b->sigma8, z)
    && !memcmp(a->omega_m, b->omega_m, z)
    && !memcmp(a->growth_z, b->growth_z, g) && !memcmp(a->growth, b->growth, g)
    && !memcmp(a->linear_logk, b->linear_logk, k)
    && !memcmp(a->linear_logp, b->linear_logp, k);
}

static double curve(const double* x, const double* y, int n, double value)
{
  const double q = (value-x[0])*((n-1)/(x[n-1]-x[0]));
  const int i = (int)fmin(n-2, fmax(0.0, floor(q)));
  return y[i]+(q-i)*(y[i+1]-y[i]);
}

static double linear_power(const bihalofit_input_3pcf* fit, double x)
{
  const int n = fit->nlinear;
  const double* k = fit->linear_logk;
  const double* p = fit->linear_logp;
  if (x < k[0]) return exp(p[0]+(x-k[0])*fit->low_slope);
  if (x > k[n-1]) return exp(p[n-1]+(x-k[n-1])*fit->high_slope);
  return exp(curve(k, p, n, x));
}

// Evaluate x-log(k) at a crossed knot x. On a tiny interval, subtracting
// log(k) directly loses the fraction of the gap on each side of the knot.
// Instead form exp(x) in units of the binary exponent of k. Keep the
// rounding residual of 1 + r*y/i in the Taylor recurrence for exp(r).
// After reduction |r| < 0.35, so the term of degree 21 is below 1e-29.
static double knot_distance(double x, double k)
{
  const double ln2 = 0x1.62e42fefa39efp-1;
  const double tail = 2.3190468138462995584e-17;
  const double n = nearbyint(x/ln2);
  const double r = fma(-n, ln2, x);
  // x-r may round. Recover the full product residual before the
  // small residual is used in the exponential.
  const double residual = fma(-n, ln2, x-r)+(x-(x-r)-r)-n*tail;
  double y = 1.0, correction = 0.0;
  for (int i=20; i>0; i--) {
    const double product = r*y;
    const double term = product/i;
    const double extra = (fma(r, y, -product)+fma(-term, i, product)
        + r*correction)/i;
    y = 1.0+term;
    correction = ((1.0-y)+term)+extra;
  }
  const double scaled = ldexp(k, -(int)n);
  return log1p(((y-scaled)+(correction+y*residual))/scaled);
}

// Integrate the slope of ln P over the small physical gap. The
// end slopes belong to the original knots, not the refined interior.
// A crossing uses the remaining length on each side of the knot.
static double linear_difference(
  const bihalofit_input_3pcf* f, double k, double l, double power)
{
  if (k == l) return 0.0;
  const double* x = f->linear_logk;
  const double* y = f->linear_logp;
  const int n = f->nlinear;
  const double length = log1p((l-k)/k);
  const double start = log(k);
  int i = (int)fmax(-1.0, fmin(n-1.0,
      floor((start-x[0])*((n-1)/(x[n-1]-x[0])))));
  const double margin = 4.0*DBL_EPSILON*fmax(1.0, fabs(start));
  while (i >= 0 && start-margin <= x[i]) i--;
  while (i+1 < n && start-margin > x[i+1]) i++;
  double change = 0.0;
  double at = 0.0;
  for (; i<n; i++) {
    const double slope = i < 0 ? f->low_slope : i == n-1 ? f->high_slope :
        (y[i+1]-y[i])/(x[i+1]-x[i]);
    double end = length;
    if (i < n-1 && x[i+1]-start < length+margin) {
      const double cut = length < 1.e-5 ? knot_distance(x[i+1], k)
          : x[i+1]-start;
      end = fmax(at, fmin(length, cut));
    }
    change += (end-at)*slope;
    if (end >= length) break;
    at = end;
  }
  return -power*expm1(change);
}

// The polynomial coefficients depend on z, never on the triangle.
// Interpolate the inputs to B8 and B10 before evaluating the polynomials.
static int redshift_fit(const bihalofit_input_3pcf* f, double z,
    bihalofit_row_3pcf* row)
{
  const double* x = f->fit_z;
  const int n = f->nfit;
  const double t = curve(x, f->neff, n, z);
  const double t2 = t*t, t3 = t2*t;
  const double s = log10(curve(x, f->sigma8, n, z));
  const double s2 = s*s, s3 = s2*s;
  const double om = curve(x, f->omega_m, n, z);
  const double growth = curve(f->growth_z, f->growth, f->ngrowth, z);
  double* c = row->c;
  c[BH_GROWTH2] = growth*growth;
  c[BH_RADIUS] = curve(x, f->radius, n, z);
  row->loga = -2.167-2.944*s-1.106*s2-2.865*s3;
  c[BH_B] = pow(10.0, -3.428-2.681*s+1.624*s2-0.095*s3);
  c[BH_C] = pow(10.0, 0.159-1.107*t);
  row->logalpha = -4.348-3.006*t-0.5745*t2;
  row->alpha_shape = pow(10.0, -0.9+0.2*t);
  row->logbeta = -1.731-2.845*t-1.4995*t2-0.2811*t3;
  row->gamma = pow(10.0, 0.182+0.57*t);
  c[BH_F] = pow(10.0, -10.533-16.838*t-9.3048*t2-1.8263*t3);
  c[BH_G] = pow(10.0, 2.787+2.405*t+0.4577*t2);
  c[BH_H] = pow(10.0, -1.118-0.394*t);
  c[BH_M] = pow(10.0, -2.605-2.434*s+5.71*s2);
  c[BH_N] = pow(10.0, -4.468-3.08*s+1.035*s2);
  c[BH_MU] = pow(10.0, 15.312+22.977*t+10.9579*t2+1.6586*t3);
  c[BH_NU] = pow(10.0, 1.347+1.246*t+0.4525*t2);
  c[BH_P] = pow(10.0, 0.071-0.433*t);
  c[BH_E] = pow(10.0, -0.632+0.646*t);
  c[BH_D] = pow(10.0, -0.483+0.892*s-0.086*om);
  for (int j=0; j<BH_NCOEFF; j++) {
    if (!(isfinite(c[j]) && c[j] > 0.0)) return 0;
  }
  row->binomial.mu = prepare_binomial(c[BH_MU]);
  row->binomial.nu = prepare_binomial(c[BH_NU]);
  return isfinite(row->loga) && isfinite(row->logalpha)
    && isfinite(row->logbeta) && isfinite(row->gamma) && isfinite(row->alpha_shape);
}

bihalofit_row_3pcf* bihalofit_prepare_3pcf(
  const bihalofit_input_3pcf* fit, int nz, const double* z,
  const double* lower, const double* upper)
{
  bihalofit_row_3pcf* rows = calloc1d_generic(nz, sizeof(*rows));
  for (int i=0; i<nz; i++) {
    if (!redshift_fit(fit, fmin(upper[0], fmax(lower[0], z[i])), rows+i)) {
      free(rows);
      return NULL;
    }
  }
  return rows;
}

static void triangle_shape(const bihalofit_row_3pcf* r, double cap,
  double ratio1, double ratio2, double* a, size_t stride)
{
  a[0] = pow(10.0, r->loga-0.310*pow(ratio1, r->gamma));
  a[stride] = fmin(pow(10.0, r->logalpha+
      r->alpha_shape*(ratio2*ratio2)), cap);
  a[2*stride] = pow(10.0, r->logbeta+0.007*ratio2);
}

static void short_leg(fixed_legs* f, const double* c, double s, double power)
{
  f->q0 = s*c[BH_RADIUS];
  f->p0 = effective(f->q0, power, c);
  f->inv01 = 1.0/((1.0+1.0/(c[BH_C]*f->q0))*(1.0+1.0/(c[BH_C]*f->q1)));
  f->damping = 1.0/(1.0+c[BH_E]*f->q0)/(1.0+c[BH_E]*f->q1);
}

static int projection_status(int result)
{
  if (result & BIHALOFIT_NONFINITE) return PHYSICS_GRID_FAILED_3PCF;
  if (result & BIHALOFIT_NONPOSITIVE) return PHYSICS_GRID_NONPOSITIVE_BASELINE_3PCF;
  return PHYSICS_GRID_SUCCESS_3PCF;
}

int bihalofit_point_3pcf(
  const bihalofit_input_3pcf* fit, double z, double s, double k, double l,
  double* output)
{
  bihalofit_row_3pcf row;
  if (!redshift_fit(fit, z, &row)) return PHYSICS_GRID_FAILED_3PCF;
  fixed_legs f = prepare_middle(row.c, k, linear_power(fit, log(k)));
  short_leg(&f, row.c, s, linear_power(fit, log(s)));
  double a[3], w[NWEIGHT];
  triangle_weights(s, k, l, 1, w);
  triangle_shape(&row, 1.0-2.0*fit->ns/3.0, s/l, (s-(l-k))/l, a, 1);
  const double power = linear_power(fit, log(l));
  const double increment = s < 0.01*k
      ? linear_difference(fit, k, l, f.linear1) : 0.0;
  f.increments = &increment;
  return projection_status(bihalofit_row(f, row.c, &row.binomial, &l, &power,
      a, 1, 3, w, 1, s < 0.01*k, 1, 0, output));
}

static double bounded(double x, double low, double high)
{
  return fmin(high, fmax(low, x));
}

// Each worker builds the seven one-halo planes once per redshift.
// Reuse them across all r, including on non-uniform log r grids.
int bihalofit_project_3pcf(
  const bihalofit_input_3pcf* fit, const bihalofit_row_3pcf* rows,
  const double* lower, const double* upper, int nz, const double* chi,
  int nr, const double* logr, int nu, const double* logu, int nv,
  const double* v, double* output)
{
  if (nz < 1 || nr < 1 || nu < 1 || nv < 1 || !rows || !output
      || (size_t)nu > SIZE_MAX/(size_t)nv) return PHYSICS_GRID_FAILED_3PCF;
  const size_t count = (size_t)nu*nv;
  if (count > SIZE_MAX/(10*sizeof(double))
      || count > SIZE_MAX/sizeof(double)/(size_t)nr/(size_t)nz) {
    return PHYSICS_GRID_FAILED_3PCF;
  }
  int result = 0;
  const double cap = 1.0-2.0*fit->ns/3.0;
#ifdef _OPENMP
  #pragma omp parallel if(!omp_in_parallel()) reduction(|:result)
#endif
  {
    double* a = calloc1d_generic(count, 7*sizeof(double));
    double* waves = calloc1d_generic(nv, (4+NWEIGHT)*sizeof(double));
    double* power = waves+nv;
    double* values = power+nv;
    double* increments = values+nv;
    double* weights = increments+nv;
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (int iz=0; iz<nz; iz++) {
      if (!(chi[iz] > 0.0 && isfinite(chi[iz]))) {
        result |= BIHALOFIT_NONFINITE;
        continue;
      }
      const bihalofit_row_3pcf* row = rows+iz;
      const double* c = row->c;
      const double logchi = log(chi[iz]);
      int planes = 7;
      for (int iu=0; iu<nu; iu++) {
        const double lu = bounded(logu[iu], lower[2], upper[2]);
        const double u = exp(lu);
        for (int iv=0; iv<nv; iv++) {
          const size_t j = (size_t)iu*nv+iv;
          const double gap = u*bounded(v[iv], lower[3], upper[3]);
          const double ls = log1p(gap);
          const double scale = 1.0+gap;
          triangle_shape(row, cap, u/scale, (u-gap)/scale, a+j, count);
          const double alpha = a[count+j], beta = a[2*count+j];
          a[3*count+j] = a[j]*exp(alpha*lu);
          a[4*count+j] = c[BH_B]*exp(beta*lu);
          a[5*count+j] = a[j]*exp(alpha*ls);
          a[6*count+j] = c[BH_B]*exp(beta*ls);
          for (int p=3; p<7; p++) {
            const double factor = a[p*count+j];
            if (!(factor >= DBL_MIN && isfinite(factor))) planes = 3;
          }
        }
      }

      for (int ir=0; ir<nr; ir++) {
        const double lk = bounded(logr[ir]-logchi, lower[1], upper[1]);
        const double k = exp(lk);
        if (!(k > 0.0 && isfinite(k))) {
          result |= BIHALOFIT_NONFINITE;
          continue;
        }
        fixed_legs f = prepare_middle(c, k, linear_power(fit, log(k)));
        for (int iu=0; iu<nu; iu++) {
          const double u = exp(bounded(logu[iu], lower[2], upper[2]));
          const double s = k*u;
          if (!(s > 0.0 && isfinite(s))) {
            result |= BIHALOFIT_NONFINITE;
            continue;
          }
          short_leg(&f, c, s, linear_power(fit, log(s)));
          f.increments = s < 0.01*k ? increments : NULL;
          for (int iv=0; iv<nv; iv++) {
            const double ratio = 1.0+u*bounded(v[iv], lower[3], upper[3]);
            const double l = k*ratio;
            waves[iv] = l;
            power[iv] = l == k ? f.linear1 : linear_power(fit, log(l));
            if (f.increments) {
              increments[iv] = linear_difference(fit, k, l, f.linear1);
            }
            triangle_weights(s, k, l, nv, weights+iv);
          }
          const size_t j = (size_t)iu*nv;
          const int row_result = bihalofit_row(f, c, &row->binomial, waves,
              power, a+j, count, planes, weights, nv, s < 0.01*k, nv, 0, values);
          if (row_result) {
            result |= row_result;
            continue;
          }
          const size_t offset = (size_t)ir*count+j;
          for (int iv=0; iv<nv; iv++) {
            output[(offset+iv)*nz+iz] = values[iv];
          }
        }
      }
    }
    free(waves);
    free(a);
  }
  return projection_status(result);
}
