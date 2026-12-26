#ifndef COSMOLIKE_BIHALOFIT_3PCF_H
#define COSMOLIKE_BIHALOFIT_3PCF_H

#include "physics_3pcf.h"

typedef struct bihalofit_row_3pcf bihalofit_row_3pcf;

bihalofit_input_3pcf* bihalofit_copy_3pcf(
  const bihalofit_input_3pcf* input);
int bihalofit_equal_3pcf(
  const bihalofit_input_3pcf* a, const bihalofit_input_3pcf* b);
bihalofit_row_3pcf* bihalofit_prepare_3pcf(
  const bihalofit_input_3pcf* fit, int nz, const double* z,
  const double* lower, const double* upper);
int bihalofit_point_3pcf(
  const bihalofit_input_3pcf* fit, double z, double s, double k, double l,
  double* output);
int bihalofit_project_3pcf(
  const bihalofit_input_3pcf* fit, const bihalofit_row_3pcf* rows,
  const double* lower, const double* upper, int nz, const double* chi,
  int nr, const double* logr, int nu, const double* logu, int nv,
  const double* v, double* output);

#endif
