#ifndef THREEPCF_TRACE_FFTW_HPP
#define THREEPCF_TRACE_FFTW_HPP
#include <pybind11/pybind11.h>

// Only the private validation extension registers these counters. The
// installed library has no test bindings or lifecycle instrumentation.
// The binding reports created, destroyed and live FFTW plans. These counts
// describe ownership, not transform runtime or numerical accuracy.
void bind_fftw_trace(
    pybind11::module_& module // private validation extension
  );
#endif
