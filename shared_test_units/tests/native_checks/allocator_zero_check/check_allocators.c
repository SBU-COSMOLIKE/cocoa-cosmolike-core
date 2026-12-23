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

static double complex gamma_value(const double re, const double im)
{
  fftw_complex z = {re, im}, g;
  cdgamma(z, &g);
  assert(isfinite(g[0]) && isfinite(g[1]));
  return g[0] + I*g[1];
}

static double complex kernel_value(const double x, const double q,
                                   const double mu)
{
  double args[2] = {q, mu};
  fftw_complex kernel;
  hankel_kernel_FT_3D(x, &kernel, args, 2);
  assert(isfinite(kernel[0]) && isfinite(kernel[1]));
  return kernel[0] + I*kernel[1];
}

static void check_relative(const double complex actual,
                           const double complex expected, const double limit)
{
  assert(isfinite(creal(actual)) && isfinite(cimag(actual)));
  assert(isfinite(creal(expected)) && isfinite(cimag(expected)));
  const double scale = cabs(expected);
  assert(isfinite(scale) && scale > 0.0);
  const double error = cabs(actual - expected)/scale;
  assert(isfinite(error) && error <= limit);
}

static void check_modulus_point(const double y)
{
  const double absolute_y = fabs(y);
  const double complex one = gamma_value(1.0, y);
  const double complex half = gamma_value(0.5, y);
  const double one_expected = M_PI*absolute_y/sinh(M_PI*absolute_y);
  const double half_expected = M_PI/cosh(M_PI*absolute_y);
  const double one_actual = creal(one)*creal(one) + cimag(one)*cimag(one);
  const double half_actual = creal(half)*creal(half) + cimag(half)*cimag(half);
  assert(isfinite(one_expected) && one_expected > 0.0);
  assert(isfinite(half_expected) && half_expected > 0.0);
  const double one_error = fabs(one_actual/one_expected - 1.0);
  const double half_error = fabs(half_actual/half_expected - 1.0);
  assert(isfinite(one_error) && one_error <= 2.e-12);
  assert(isfinite(half_error) && half_error <= 2.e-12);
}

static void check_recurrence_point(const double re, const double im)
{
  const double complex z = re + I*im;
  const double complex g = gamma_value(re, im);
  check_relative(gamma_value(re + 1.0, im), z*g, 2.e-12);
  check_relative(gamma_value(re, -im), conj(g), 1.e-13);
}

static void check_reflection_point(const double re, const double im)
{
  const double complex sine = sin(M_PI*re)*cosh(M_PI*im)
    + I*cos(M_PI*re)*sinh(M_PI*im);
  const double complex result = gamma_value(re, im)
    * gamma_value(1.0 - re, -im) * sine;
  check_relative(result, M_PI, 2.e-12);
}

static void check_duplication_point(const double re, const double im,
                                    const double limit)
{
  const double complex left = gamma_value(re, im)
    * gamma_value(re + 0.5, im);
  const double phase = -2.0*im*M_LN2;
  const double complex factor = exp2(1.0 - 2.0*re)*sqrt(M_PI)
    * (cos(phase) + I*sin(phase));
  const double complex right = factor*gamma_value(2.0*re, 2.0*im);
  check_relative(left, right, limit);
}

static void check_hankel_identities(const double x, const double q,
                                    const double mu)
{
  const double complex u = kernel_value(x, q, mu);
  const double complex zero_tilt = kernel_value(x, 0.0, mu);
  const double modulus_error = fabs(cabs(zero_tilt) - 1.0);
  assert(isfinite(modulus_error) && modulus_error <= 2.e-12);
  check_relative(kernel_value(-x, q, mu), conj(u), 2.e-12);
  check_relative(u*kernel_value(-x, -q, mu), 1.0, 2.e-12);
  const double complex left = (1.0 + mu - q - I*x)
    * kernel_value(x, q, mu + 2.0);
  const double complex right = (1.0 + mu + q + I*x)*u;
  check_relative(left, right, 5.e-12);
}

static void check_hankel_bridge(const double x, const double q)
{
  const double complex left = kernel_value(x, q, -0.5)
    * kernel_value(x, q, 0.5) * gamma_value(0.5 - q, -x);
  check_relative(left, gamma_value(0.5 + q, x), 5.e-12);
}

static void check_equal_hankel_bits(const double x, const double q,
                                    const int mu)
{
  double args[2] = {q, (double) mu};
  fftw_complex k2, k3;
  hankel_kernel_FT(x, &k2, args, 2);
  hankel_kernel_FT_3D(x, &k3, args, 2);
  assert(isfinite(k2[0]) && isfinite(k2[1]));
  assert(isfinite(k3[0]) && isfinite(k3[1]));
  assert(0 == memcmp(&k2, &k3, sizeof(k2)));
}

static void check_cdgamma(void)
{
  uint64_t state = UINT64_C(20261222);
  double factorial = 1.0;
  for (int n=1; n<=170; n++) {
    if (n <= 12) {
      check_relative(gamma_value((double) n, 0.0), factorial, 1.e-13);
    }
    factorial *= (double) n;
  }
  check_relative(gamma_value(171.0, 0.0), factorial, 5.e-12);
  const double root_pi = sqrt(M_PI);
  check_relative(gamma_value(0.5, 0.0), root_pi, 1.e-13);
  check_relative(gamma_value(-0.5, 0.0), -2.0*root_pi, 1.e-13);
  check_relative(gamma_value(1.5, 0.0), 0.5*root_pi, 1.e-13);
  check_relative(gamma_value(-1.5, 0.0), 4.0*root_pi/3.0, 1.e-13);

  fftw_complex underflow = {0.5, 500.0}, zero;
  cdgamma(underflow, &zero);
  assert(0.0 == zero[0] && 0.0 == zero[1]);
  fftw_complex alias = {0.5, 1.0}, separate;
  cdgamma(alias, &separate);
  cdgamma(alias, &alias);
  assert(0 == memcmp(&alias, &separate, sizeof(alias)));

  for (int sign=-1; sign<=1; sign+=2) {
    check_modulus_point(sign*0.05);
    check_modulus_point(sign*80.0);
  }
  for (int i=0; i<512; i++) {
    const double y = 0.05 + 79.95*gamma_unit_coordinate(&state);
    check_modulus_point((i % 2 ? 1.0 : -1.0)*y);
  }

  for (int sign=-1; sign<=1; sign+=2) {
    check_recurrence_point(0.02, sign*200.0);
    check_recurrence_point(6.0, sign*200.0);
  }
  check_recurrence_point(0.02, 0.0);
  check_recurrence_point(6.0, 0.0);
  for (int i=0; i<2048; i++) {
    const double re = 0.02 + 5.98*gamma_unit_coordinate(&state);
    const double im = (i % 2 ? 1.0 : -1.0)*
      200.0*gamma_unit_coordinate(&state);
    check_recurrence_point(re, im);
  }

  for (int sign=-1; sign<=1; sign+=2) {
    check_recurrence_point(-8.0, sign*100.0);
    check_recurrence_point(-1.0, sign*0.5);
    check_recurrence_point(-0.1, sign*0.5);
    check_reflection_point(-8.0, sign*100.0);
    check_reflection_point(-1.0, sign*0.5);
    check_reflection_point(-0.1, sign*0.5);
  }
  for (int i=0; i<2048; i++) {
    const double re = -8.0 + 7.9*gamma_unit_coordinate(&state);
    const double im = (i % 2 ? 1.0 : -1.0)*
      (0.5 + 99.5*gamma_unit_coordinate(&state));
    check_recurrence_point(re, im);
    check_reflection_point(re, im);
  }

  for (int sign=-1; sign<=1; sign+=2) {
    check_duplication_point(-4.0, sign*50.0, 2.e-12);
    check_duplication_point(4.0, sign*50.0, 2.e-12);
    check_duplication_point(-4.0, sign*0.5, 2.e-12);
    check_duplication_point(4.0, sign*0.5, 2.e-12);
  }
  for (int i=0; i<2048; i++) {
    const double re = -4.0 + 8.0*gamma_unit_coordinate(&state);
    const double im = (i % 2 ? 1.0 : -1.0)*
      (0.5 + 49.5*gamma_unit_coordinate(&state));
    check_duplication_point(re, im, 2.e-12);
  }
  check_duplication_point(0.25, 0.0, 1.e-13);
  check_duplication_point(6.0, 0.0, 1.e-13);
  for (int i=0; i<256; i++) {
    const double re = 0.25 + 5.75*gamma_unit_coordinate(&state);
    check_duplication_point(re, 0.0, 1.e-13);
  }

  const struct {
    double re, im, expected_re, expected_im, limit;
  } gamma_refs[] = {
    { 0.5,    1.0,  3.00694617260655828e-01, -4.24967879433123807e-01, 1.e-13},
    { 1.0,    1.0,  4.98015668118356070e-01, -1.54949828301810671e-01, 1.e-13},
    { 2.5,   -3.0, -2.18118971081122909e-01, -7.20347634071750315e-02, 1.e-13},
    {-0.5,    1.0, -4.60252150450761399e-01, -7.05685420352751280e-02, 1.e-13},
    {-2.5,    3.0,  4.79788410841896996e-04,  2.98855711144858872e-04, 1.e-13},
    { 0.5,   50.0,  9.03320435260061913e-35,  1.72636225226909385e-34, 5.e-12},
    { 3.5, -100.0,  1.09816545203509415e-62, -1.04392605019459418e-62, 5.e-12},
    {-3.5,   50.0,  1.85869734538012586e-41,  2.48649641747153357e-41, 5.e-12},
    { 0.25, 200.0,  1.10034514286134191e-138,-2.43081913045396104e-137, 5.e-12},
    {171.0,   0.0,  7.25741561530799904e+306, 0.00000000000000000e+00, 5.e-12},
  };
  for (size_t i=0; i<sizeof(gamma_refs)/sizeof(gamma_refs[0]); i++) {
    const double complex expected = gamma_refs[i].expected_re
      + I*gamma_refs[i].expected_im;
    check_relative(gamma_value(gamma_refs[i].re, gamma_refs[i].im),
                   expected, gamma_refs[i].limit);
  }

  const double exact_orders[] = {0.5, 1.0, 2.0, 3.5};
  for (size_t i=0; i<sizeof(exact_orders)/sizeof(exact_orders[0]); i++) {
    check_relative(kernel_value(0.0, 1.0, exact_orders[i]),
                   exact_orders[i], 1.e-13);
  }

  const struct {
    double x, q, mu, expected_re, expected_im, limit;
  } kernel_refs[] = {
    {   0.0,  0.5,  0.0,  4.77988797486124994e-01,  0.00000000000000000e+00, 1.e-12},
    {   1.0,  0.5,  0.0,  5.39750217201361293e-01, -7.62822119388976261e-01, 1.e-12},
    {  10.0, -0.5,  1.5, -2.85496960788808374e-01,  1.32292805437246419e-01, 1.e-12},
    { -50.0,  0.75, 2.0, -9.43278523797082968e+00,  1.62783511828895868e+01, 1.e-12},
    { 400.0,  0.5,  0.0,  2.07210721223370786e+00, -1.98923618306100209e+01, 5.e-12},
    { 500.0,  0.0,  0.0,  9.76435671236073888e-01, -2.15808665112774772e-01, 5.e-12},
    {-500.0, -0.75, 2.5, -8.00741224896347505e-03,  5.03213973260438659e-03, 5.e-12},
    { 600.0,  0.95, 3.0,  3.22210315292937821e+02,  2.93374454705492212e+02, 5.e-12},
  };
  for (size_t i=0; i<sizeof(kernel_refs)/sizeof(kernel_refs[0]); i++) {
    const double complex expected = kernel_refs[i].expected_re
      + I*kernel_refs[i].expected_im;
    check_relative(kernel_value(kernel_refs[i].x, kernel_refs[i].q,
                                kernel_refs[i].mu), expected,
                   kernel_refs[i].limit);
  }

  const double kernel_edges[] = {0.0, -400.0, 400.0, -400.1, 400.1,
                                 -500.0, 500.0, -600.0, 600.0};
  const double edge_q[] = {-0.95, 0.0, 0.95};
  for (size_t i=0; i<sizeof(kernel_edges)/sizeof(kernel_edges[0]); i++) {
    for (size_t j=0; j<sizeof(edge_q)/sizeof(edge_q[0]); j++) {
      check_hankel_identities(kernel_edges[i], edge_q[j], 0.0);
      check_hankel_identities(kernel_edges[i], edge_q[j], 5.0);
    }
  }
  for (int i=0; i<2048; i++) {
    const double x = -600.0 + 1200.0*gamma_unit_coordinate(&state);
    const double q = -0.95 + 1.9*gamma_unit_coordinate(&state);
    const double mu = 5.0*gamma_unit_coordinate(&state);
    check_hankel_identities(x, q, mu);
  }

  const double bridge_edges[] = {0.0, -100.0, 100.0};
  const double bridge_q[] = {-0.45, 0.0, 0.45};
  for (size_t i=0; i<sizeof(bridge_edges)/sizeof(bridge_edges[0]); i++) {
    for (size_t j=0; j<sizeof(bridge_q)/sizeof(bridge_q[0]); j++) {
      check_hankel_bridge(bridge_edges[i], bridge_q[j]);
    }
  }
  for (int i=0; i<512; i++) {
    const double x = -100.0 + 200.0*gamma_unit_coordinate(&state);
    const double q = -0.45 + 0.9*gamma_unit_coordinate(&state);
    check_hankel_bridge(x, q);
  }

  for (int mu=0; mu<=4; mu++) {
    for (size_t i=0; i<sizeof(kernel_edges)/sizeof(kernel_edges[0]); i++) {
      check_equal_hankel_bits(kernel_edges[i], 0.5, mu);
    }
  }
  for (int i=0; i<3000; i++) {
    const double x = -600.0 + 1200.0*gamma_unit_coordinate(&state);
    const double q = -0.95 + 1.9*gamma_unit_coordinate(&state);
    check_equal_hankel_bits(x, q, i % 5);
  }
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
