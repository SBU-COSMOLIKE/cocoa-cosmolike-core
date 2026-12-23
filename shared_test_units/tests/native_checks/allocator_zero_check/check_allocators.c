// Check empty allocations, logical row access and positive-size layouts.
// Link this file with the actual basics.c, structs.c and log.c objects.
// No allocation implementation is copied into this test. Empty extents
// still need an aligned owner that can be freed, but offer no readable data.
#include "cosmolike/basics.h"
// The assertions are this standalone probe's numerical checks.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <complex.h>
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef CHECK_CANDIDATE_ONLY
#include <gsl/gsl_errno.h>
#include <gsl/gsl_sf_gamma.h>
#endif

static void check_owner(
  const void* owner // one block returned by a core allocator
)
{
  assert(NULL != owner);
  assert(0 == (uintptr_t)owner % 64);
}

// Character access is valid for every object representation. Row patterns
// detect overlaps between logical rows without reading padding or treating
// a multidimensional allocation as one flat data block.
static void write_row(
  void* row, // start of a logical data row
  const size_t bytes, // logical bytes, excluding alignment padding
  const int pattern // distinct byte value for this row
)
{
  memset(row, pattern, bytes);
}

static void check_row(
  const void* row, // row whose pattern was written before other rows
  const size_t bytes, // logical bytes, excluding padding
  const int pattern // expected byte value
)
{
  const unsigned char* values = row;
  for (size_t i=0; i<bytes; i++) {
    assert((unsigned char)pattern == values[i]);
  }
}

// Report offsets, never absolute addresses. Comparing this output between
// builds checks allocation layout independently of process memory placement.
static void report_row(
  const char* name, // allocator and dimension label
  const void* owner, // start of the allocation
  const void* row // an existing row or an empty row's end pointer
)
{
  printf("%s %td\n", name,
    (const unsigned char*)row - (const unsigned char*)owner);
}

static void check_one_dimension(
  const int n // zero or a positive logical count
)
{
  int* integers = malloc1d_int(n);
  double* values = malloc1d(n);
  double* zeros = calloc1d(n);
  check_owner(integers);
  check_owner(values);
  check_owner(zeros);
  write_row(integers, sizeof(int)*(size_t)n, 17);
  write_row(values, sizeof(double)*(size_t)n, 31);
  check_row(integers, sizeof(int)*(size_t)n, 17);
  check_row(values, sizeof(double)*(size_t)n, 31);
  check_row(zeros, sizeof(double)*(size_t)n, 0);
  printf("one_dimension %d\n", n);
  free(integers);
  free(values);
  free(zeros);
}

static void check_two_dimensions(
  const int nx, // row count, including zero
  const int ny // logical entries per row, including zero
)
{
  double** values = (double**)malloc2d(nx, ny);
  int** integers = (int**)malloc2d_int(nx, ny);
  fftw_complex** fourier = (fftw_complex**)malloc2d_fftwc(nx, ny);
  fftw_plan** plans = (fftw_plan**)malloc2d_fftwp(nx, ny);
  double*** pointers = (double***)malloc2d_ptr(nx, ny);
  check_owner(values);
  check_owner(integers);
  check_owner(fourier);
  check_owner(plans);
  check_owner(pointers);
  printf("two_dimensions %d %d\n", nx, ny);
  for (int i=0; i<nx; i++) {
    assert(0 == (uintptr_t)values[i] % 64);
    assert(0 == (uintptr_t)integers[i] % 64);
    assert(0 == (uintptr_t)fourier[i] % 64);
    write_row(values[i], sizeof(double)*(size_t)ny, 1+i);
    write_row(integers[i], sizeof(int)*(size_t)ny, 1+i);
    write_row(fourier[i], sizeof(fftw_complex)*(size_t)ny, 1+i);
    for (int j=0; j<ny; j++) {
      plans[i][j] = NULL;
      pointers[i][j] = &values[i][j];
    }
    report_row("double", values, values[i]);
    report_row("int", integers, integers[i]);
    report_row("fftw_complex", fourier, fourier[i]);
    report_row("fftw_plan", plans, plans[i]);
    report_row("double_pointer", pointers, pointers[i]);
  }
  for (int i=0; i<nx; i++) {
    check_row(values[i], sizeof(double)*(size_t)ny, 1+i);
    check_row(integers[i], sizeof(int)*(size_t)ny, 1+i);
    check_row(fourier[i], sizeof(fftw_complex)*(size_t)ny, 1+i);
    for (int j=0; j<ny; j++) {
      assert(NULL == plans[i][j]);
      assert(&values[i][j] == pointers[i][j]);
    }
  }
  free(values);
  free(integers);
  free(fourier);
  free(plans);
  free(pointers);
}

static void check_three_dimensions(
  const int nx, // first extent, including zero
  const int ny, // second extent, including zero
  const int nz // final extent, including zero
)
{
  double*** values = (double***)malloc3d(nx, ny, nz);
  double complex*** complex_values =
    (double complex***)malloc3d_complex(nx, ny, nz);
  double**** pointers = (double****)malloc3d_ptr(nx, ny, nz);
  check_owner(values);
  check_owner(complex_values);
  check_owner(pointers);
  printf("three_dimensions %d %d %d\n", nx, ny, nz);
  for (int i=0; i<nx; i++) {
    report_row("double_level2", values, values[i]);
    report_row("complex_level2", complex_values, complex_values[i]);
    report_row("pointer_level2", pointers, pointers[i]);
    for (int j=0; j<ny; j++) {
      assert(0 == (uintptr_t)values[i][j] % 64);
      assert(0 == (uintptr_t)complex_values[i][j] % 64);
      const int pattern = 1+i*ny+j;
      write_row(values[i][j], sizeof(double)*(size_t)nz, pattern);
      write_row(complex_values[i][j],
        sizeof(double complex)*(size_t)nz, pattern);
      for (int k=0; k<nz; k++) {
        pointers[i][j][k] = &values[i][j][k];
      }
      report_row("double", values, values[i][j]);
      report_row("complex", complex_values, complex_values[i][j]);
      report_row("pointer", pointers, pointers[i][j]);
    }
  }
  for (int i=0; i<nx; i++) {
    for (int j=0; j<ny; j++) {
      const int pattern = 1+i*ny+j;
      check_row(values[i][j], sizeof(double)*(size_t)nz, pattern);
      check_row(complex_values[i][j],
        sizeof(double complex)*(size_t)nz, pattern);
      for (int k=0; k<nz; k++) {
        assert(&values[i][j][k] == pointers[i][j][k]);
      }
    }
  }
  free(values);
  free(complex_values);
  free(pointers);
}

static void check_four_dimensions(
  const int nx, // first extent, including zero
  const int ny, // second extent, including zero
  const int nz, // third extent, including zero
  const int nw // final extent, including zero
)
{
  double**** values = (double****)malloc4d(nx, ny, nz, nw);
  check_owner(values);
  printf("four_dimensions %d %d %d %d\n", nx, ny, nz, nw);
  for (int i=0; i<nx; i++) {
    report_row("level3", values, values[i]);
    for (int j=0; j<ny; j++) {
      report_row("level2", values, values[i][j]);
      for (int k=0; k<nz; k++) {
        assert(0 == (uintptr_t)values[i][j][k] % 64);
        const int pattern = 1+(i*ny+j)*nz+k;
        write_row(values[i][j][k], sizeof(double)*(size_t)nw, pattern);
        report_row("double", values, values[i][j][k]);
      }
    }
  }
  for (int i=0; i<nx; i++) {
    for (int j=0; j<ny; j++) {
      for (int k=0; k<nz; k++) {
        const int pattern = 1+(i*ny+j)*nz+k;
        check_row(values[i][j][k], sizeof(double)*(size_t)nw, pattern);
      }
    }
  }
  free(values);
}

#ifdef CHECK_CANDIDATE_ONLY
// Verify the row stride of pad_row_bytes in cosmolike/basics.c. The
// allocators pad every data row to a 64-byte boundary; when the padded
// row fills a whole number of 4096-byte pages, they add 128 more bytes
// so consecutive rows do not start at the same page offset (128 is a
// multiple of 64, so the alignment survives). The pointer tables and
// the number of samples per row do not change. The row sizes below
// (512, 1024 and 2048 doubles) fill exactly 1, 2 and 4 pages, so each
// stride must be the page total plus 128 bytes.
static void check_page_stride(void)
{
  double** a2 = (double**) malloc2d(3, 512);
  double*** a3 = (double***) malloc3d(2, 2, 1024);
  double**** a4 = (double****) malloc4d(2, 2, 2, 2048);
  assert(4096+128 == (unsigned char*)a2[1]-(unsigned char*)a2[0]);
  assert(8192+128 ==
         (unsigned char*)a3[0][1]-(unsigned char*)a3[0][0]);
  assert(16384+128 ==
         (unsigned char*)a4[0][0][1]-(unsigned char*)a4[0][0][0]);
  for (int i=0; i<3; i++) {
    assert(0 == (uintptr_t)a2[i] % 64);
    write_row(a2[i], 512*sizeof(double), i+1);
  }
  for (int i=0; i<3; i++) {
    check_row(a2[i], 512*sizeof(double), i+1);
  }
  write_row(a3[0][0], 1024*sizeof(double), 5);
  write_row(a3[0][1], 1024*sizeof(double), 6);
  check_row(a3[0][0], 1024*sizeof(double), 5);
  check_row(a3[0][1], 1024*sizeof(double), 6);
  write_row(a4[0][0][0], 2048*sizeof(double), 7);
  write_row(a4[0][0][1], 2048*sizeof(double), 8);
  check_row(a4[0][0][0], 2048*sizeof(double), 7);
  check_row(a4[0][0][1], 2048*sizeof(double), 8);
  free(a4);
  free(a3);
  free(a2);
}

// xorshift64* has defined unsigned wraparound and gives the same test
// coordinates on macOS and Linux. Use the upper 53 bits for doubles.
static double gamma_unit_coordinate(uint64_t* state)
{
  *state ^= *state >> 12;
  *state ^= *state << 25;
  *state ^= *state >> 27;
  const uint64_t bits = (*state * UINT64_C(2685821657736338717)) >> 11;
  return (double)bits * 0x1.0p-53;
}

static void check_gamma_point(const double re, const double im,
                              const double limit)
{
  fftw_complex z = {re, im}, g;
  gsl_sf_result ln, phase;
  const int status = gsl_sf_lngamma_complex_e(re, im, &ln, &phase);
  assert(GSL_SUCCESS == status);
  cdgamma(z, &g);
  assert(isfinite(g[0]) && isfinite(g[1]));
  assert(isfinite(ln.val) && isfinite(phase.val));
  const double scale = exp(-ln.val);
  const double c = cos(phase.val), s = sin(phase.val);
  const double d = hypot((g[0]*c + g[1]*s)*scale - 1.0,
                         (g[1]*c - g[0]*s)*scale);
  assert(isfinite(d) && d < limit);
}

static void check_hankel_point(const double x, const double q,
                               const double mu)
{
  double args[2] = {q, mu};
  fftw_complex kernel;
  hankel_kernel_FT_3D(x, &kernel, args, 2);
  assert(isfinite(kernel[0]) && isfinite(kernel[1]));
  gsl_sf_result ln1, ln2, phase1, phase2;
  const int first = gsl_sf_lngamma_complex_e(
    0.5*(1.0 + mu + q), 0.5*x, &ln1, &phase1);
  const int second = gsl_sf_lngamma_complex_e(
    0.5*(1.0 + mu - q), -0.5*x, &ln2, &phase2);
  assert(GSL_SUCCESS == first && GSL_SUCCESS == second);
  assert(isfinite(ln1.val) && isfinite(ln2.val));
  assert(isfinite(phase1.val) && isfinite(phase2.val));
  const double magnitude = exp(ln1.val - ln2.val + q*M_LN2);
  const double phase = x*M_LN2 + phase1.val - phase2.val;
  assert(isfinite(magnitude) && magnitude > 0.0 && isfinite(phase));
  const double d = hypot(kernel[0]/magnitude - cos(phase),
                         kernel[1]/magnitude - sin(phase));
  assert(isfinite(d) && d < 3.e-12);
}

static void check_equal_hankel_bits(const double x, const double q,
                                    const int mu)
{
  double args[2] = {q, (double)mu};
  fftw_complex k2, k3;
  hankel_kernel_FT(x, &k2, args, 2);
  hankel_kernel_FT_3D(x, &k3, args, 2);
  assert(isfinite(k2[0]) && isfinite(k2[1]));
  assert(isfinite(k3[0]) && isfinite(k3[1]));
  assert(0 == memcmp(&k2, &k3, sizeof(k2)));
}

static void check_cdgamma(void)
{
  gsl_error_handler_t* previous = gsl_set_error_handler_off();
  uint64_t state = UINT64_C(20261222);

  // Direct branch near the positive real axis, including both Im signs.
  check_gamma_point(0.02, 0.0, 5.e-14);
  check_gamma_point(6.0, 0.0, 5.e-14);
  check_gamma_point(0.02, 0.999, 5.e-14);
  check_gamma_point(0.02, -0.999, 5.e-14);
  for (int i=0; i<2048; i++) {
    const double re = 0.02 + 5.98*gamma_unit_coordinate(&state);
    const double im = (i % 2 ? 1.0 : -1.0)*gamma_unit_coordinate(&state);
    check_gamma_point(re, im, 5.e-14);
  }

  // Direct branch through the largest imaginary argument used by Hankel.
  for (int sign=-1; sign<=1; sign+=2) {
    check_gamma_point(0.02, sign*200.0, 2.e-12);
    check_gamma_point(6.0, sign*200.0, 2.e-12);
  }
  for (int i=0; i<2048; i++) {
    const double re = 0.02 + 5.98*gamma_unit_coordinate(&state);
    const double im = (i % 2 ? 1.0 : -1.0)*
      (1.0 + 199.0*gamma_unit_coordinate(&state));
    check_gamma_point(re, im, 2.e-12);
  }

  // Reflection branch, away from the poles at negative integers.
  for (int sign=-1; sign<=1; sign+=2) {
    check_gamma_point(-8.0, sign*100.0, 2.e-12);
    check_gamma_point(-1.0, sign*0.5, 2.e-12);
    check_gamma_point(-0.1, sign*0.5, 2.e-12);
  }
  for (int i=0; i<2048; i++) {
    const double re = -8.0 + 7.9*gamma_unit_coordinate(&state);
    const double im = (i % 2 ? 1.0 : -1.0)*
      (0.5 + 99.5*gamma_unit_coordinate(&state));
    check_gamma_point(re, im, 2.e-12);
  }

  // The 3D kernel uses cdgamma through |x| = 400, including that edge.
  for (int sign=-1; sign<=1; sign+=2) {
    for (int qsign=-1; qsign<=1; qsign+=2) {
      check_hankel_point(sign*400.0, qsign*0.95, 0.0);
      check_hankel_point(sign*400.0, qsign*0.95, 5.0);
    }
  }
  for (int i=0; i<2048; i++) {
    const double x = -400.0 + 800.0*gamma_unit_coordinate(&state);
    const double q = -0.95 + 1.9*gamma_unit_coordinate(&state);
    const double mu = 5.0*gamma_unit_coordinate(&state);
    check_hankel_point(x, q, mu);
  }

  // Integer orders must select the same helper on both sides of the switch.
  const double edges[] = {0.0, -400.0, 400.0, -400.1, 400.1,
                          -500.0, 500.0};
  for (int mu=0; mu<=4; mu++) {
    for (size_t i=0; i<sizeof(edges)/sizeof(edges[0]); i++) {
      check_equal_hankel_bits(edges[i], 0.5, mu);
    }
  }
  for (int i=0; i<3000; i++) {
    const double x = -600.0 + 1200.0*gamma_unit_coordinate(&state);
    const double q = -0.95 + 1.9*gamma_unit_coordinate(&state);
    check_equal_hankel_bits(x, q, i % 5);
  }
  gsl_set_error_handler(previous);
}
#endif

int main(
  const int argc, // optional --positive excludes empty allocations
  char** argv // command-line arguments
)
{
  assert(1 == argc || 2 == argc);
  const int positive = 2 == argc;
  if (positive) assert(0 == strcmp(argv[1], "--positive"));
#ifdef CHECK_CANDIDATE_ONLY
  if (!positive) {
    // These numerical edges run only on the candidate. The reference
    // comparison concerns positive array layouts, which are portable.
    // At the last x node the y extrapolation must use only the last
    // row. Reading another row would cross the allocation boundary.
    double left[2] = {1., 2.};
    double right[2] = {3., 4.};
    double* grid[2] = {left, right};
    assert(2.5 == interpol2d(grid, 2, 0., 1., 1., 1., 2, 0., 1., 1., -0.5));
    assert(4.5 == interpol2d(grid, 2, 0., 1., 1., 1., 2, 0., 1., 1., 1.5));
    volatile double missing = NAN;
    assert(2. == fmin(2., missing));
    assert(2. == fmax(2., missing));

    // A query just below a grid break must still use the finer cell.
    double axis[57], xmin[2], inv_dx[2];
    int start[2], len[2];
    for (int i=0; i<56; i++) axis[i] = 3.0*i/55.0;
    axis[56] = 4.0;
    const int pieces = detect_uniform_segments(axis, 57, 1.e-8, 2, start,
                                                len, xmin, inv_dx, "z");
    assert(2 == pieces);
    assert(54 == piecewise_index(nextafter(3., 0.), pieces, start, len,
                                 xmin, inv_dx, 57));
    assert(55 == piecewise_index(3., pieces, start, len, xmin, inv_dx, 57));

    // 4.2/(4.2/7) rounds just above 7. A constant edge stays constant.
    double edge[8] = {0};
    edge[7] = 1.;
    double* rows[] = {edge, edge};
    assert(1. == interpol2d(rows, 2, 0., 1., 1., 1., 8, 0., 4.2,
                            4.2/7., 4.2));

    // For zero tilt the two Gamma arguments are conjugates. Their ratio
    // therefore has unit modulus, even when the phase is nonzero.
    double args[] = {0., 0.};
    fftw_complex kernel;
    hankel_kernel_FT(500., &kernel, args, 2);
    assert(fabs(hypot(kernel[0], kernel[1]) - 1.) < 1.e-12);
    check_cdgamma();
  }
#endif
#ifdef CHECK_CANDIDATE_ONLY
  if (!positive) {
    check_page_stride();
  }
#endif
  const int dimensions[3] = {0, 1, 9};
  const int first = positive ? 1 : 0;
  for (int a=first; a<3; a++) {
    check_one_dimension(dimensions[a]);
    for (int b=first; b<3; b++) {
      check_two_dimensions(dimensions[a], dimensions[b]);
      for (int c=first; c<3; c++) {
        check_three_dimensions(dimensions[a], dimensions[b], dimensions[c]);
        // Keep the upper three dimensions small; the last extent of nine
        // still crosses a cache-line padding boundary for doubles.
        for (int d=first; d<3; d++) {
          check_four_dimensions(a, b, c, dimensions[d]);
        }
      }
    }
  }
  puts("allocator checks passed");
  return 0;
}
