"""Check the fixed C-FAST-PT density/third-order bias row with the native toolchain."""

import pytest

from shared_test_units.worker_process import run_worker
from shared_test_units.tests.native_checks.fft_parity_check.check_fft_parity import (
    build_kernel_probe,
    locate_repository,
    locate_toolchain,
)


PROBE = r"""
#define J_abl probe_convolution
#include "cosmolike/pt_cfastpt.c"
#undef J_abl

enum { NQUERIES = 4 };
static double queries[NQUERIES];

// The scalar convolution and its input power do not contribute to the fixed row.
double p_lin(const double k, const double a)
{
  (void)k;
  (void)a;
  return 1.;
}

void probe_convolution(
    const double *x, const double *power, long n,
    const int *alpha, const int *beta, const int *ell, const int *p13,
    int terms, const fastpt_config *config, double **outputs)
{
  (void)power;
  (void)alpha;
  (void)beta;
  (void)ell;
  (void)p13;
  (void)config;
  double *output_k = FPTbias.tab[FPTBIAS_K];
  if (x != output_k || n < NQUERIES) {
    fprintf(stderr, "The fixed-row probe requires a shared input and output grid.\n");
    exit(EXIT_FAILURE);
  }
  for (int term = 0; term < terms; ++term) {
    memset(outputs[term], 0, n * sizeof(double));
  }
  // Supply the input coordinates directly to the production density-bias row.
  for (int i = 0; i < NQUERIES; ++i) {
    output_k[i] = exp(queries[i]);
  }
  if (log(output_k[0]) != queries[0] || log(output_k[3]) != queries[3]) {
    fprintf(stderr, "The endpoint coordinates did not round-trip through k.\n");
    exit(EXIT_FAILURE);
  }
}

int main(void)
{
  const double step = log(10.) / 100.;
  queries[0] = tab_d1d3_lnkmin;
  queries[1] = tab_d1d3_lnkmin + step;
  queries[2] = tab_d1d3_lnkmax - 0.5 * step;
  queries[3] = tab_d1d3_lnkmax;
  Ntable.FPTboost = 0;
  Ntable.FPT_refinement = 1;
  Ntable.FPT_internal_accuracy_boost = 1.;
  get_FPT_bias();
  const double expected[NQUERIES] = {
    tab_d1d3[0], tab_d1d3[1], 0.5 * (tab_d1d3[798] + tab_d1d3[799]), tab_d1d3[799]
  };
  for (int i = 0; i < NQUERIES; ++i) {
    printf("%a %a\n", FPTbias.tab[FPTBIAS_D1P3][i], expected[i]);
  }
  return 0;
}
"""


def test_fastpt_d1d3_grid(tmp_path):
    paths = locate_repository()
    probe = tmp_path / "d1d3_grid_probe.c"
    probe.write_text(PROBE)
    paths["kernel_probe"] = str(probe)
    executable = build_kernel_probe(paths, locate_toolchain(), tmp_path)
    result = run_worker([executable], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr

    first, second, final_midpoint, last = [
        tuple(map(float.fromhex, line.split())) for line in result.stdout.splitlines()
    ]
    assert first[0] == first[1]
    slope = (second[0] - first[0]) / 0.01
    expected_slope = (second[1] - first[1]) / 0.01
    assert slope == pytest.approx(expected_slope, rel=2.e-12, abs=0.)
    # The old spacing returned the last sample throughout this part of the interval.
    assert final_midpoint[0] == pytest.approx(final_midpoint[1], rel=2.e-12, abs=0.)
    assert last[0] == last[1]
