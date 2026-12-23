#pragma once

// These annotations disappear from the Cocoa bindings. Only the standalone
// module owns a thread request separate from its caller's OpenMP settings.
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
#include <atomic>
#include <charconv>
#include <cctype>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <pybind11/pybind11.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "cosmolike/basics.h"
#include "cosmolike/structs.h"
#include "cosmolike/cluster_data_vector/structs_cluster.h"

namespace cosmolike_interface {
void set_blas_single_threaded();

namespace standalone {
inline std::atomic<int> requested_threads{0};

// OpenMP allows one thread count per nesting level. Use the first only
// after checking the entire list, including its separators and last field.
inline int environment_threads()
{
  const char* value = std::getenv("OMP_NUM_THREADS");
  if (!value) {
    return 0;
  }
  std::string_view list(value);
  int first = 0;
  for (;;) {
    while (!list.empty() && std::isspace(static_cast<unsigned char>(list.front()))) {
      list.remove_prefix(1);
    }
    int count = 0;
    const char* end = list.data() + list.size();
    const auto parsed = std::from_chars(list.data(), end, count);
    if (std::errc{} != parsed.ec || count <= 0) {
      return 0;
    }
    if (0 == first) {
      first = count;
    }
    list.remove_prefix(parsed.ptr - list.data());
    while (!list.empty() && std::isspace(static_cast<unsigned char>(list.front()))) {
      list.remove_prefix(1);
    }
    if (list.empty()) {
      return first;
    }
    if (',' != list.front()) {
      return 0;
    }
    list.remove_prefix(1);
  }
}

inline int thread_request()
{
  return requested_threads.load(std::memory_order_relaxed);
}

inline void request_threads(int count)
{
  if (count <= 0) {
    throw std::invalid_argument("OpenMP thread count must be positive");
  }
#ifndef _OPENMP
  if (1 != count) {
    throw std::invalid_argument("This build supports only one thread");
  }
#endif
  requested_threads.store(count, std::memory_order_relaxed);
  set_blas_single_threaded();
}

// A call guard lives for one native call, including exception unwinding.
// With no explicit request, leave the OpenMP runtime completely untouched.
struct team_guard {
#ifdef _OPENMP
  int previous = 0;
  int dynamic = 0;

  team_guard()
  {
    const int target = thread_request();
    if (target > 0) {
      previous = omp_get_max_threads();
      dynamic = omp_get_dynamic();
      omp_set_dynamic(0);
      omp_set_num_threads(target);
    }
  }

  ~team_guard()
  {
    if (previous > 0) {
      omp_set_num_threads(previous);
      omp_set_dynamic(dynamic);
    }
  }
#endif
};

inline void invalidate_tables()
{
  Ntable.random = cosmolike_next_tag();
  tomo.random_ggl = cosmolike_next_tag();
  cluster.random_pairs = cosmolike_next_tag();
}

struct reset_after {
  const int exceptions_on_entry = std::uncaught_exceptions();

  ~reset_after()
  {
    if (std::uncaught_exceptions() == exceptions_on_entry) {
      invalidate_tables();
    }
  }
};

// Composition keeps helper functions from silently converting this scope
// to a plain pybind11 module and losing the guards.
struct guarded_scope {
  pybind11::module_& target;

  template<class... Args>
  void def(Args&&... args)
  {
    target.def(std::forward<Args>(args)..., pybind11::call_guard<team_guard>());
  }

  template<class... Args>
  void mutate(Args&&... args)
  {
    target.def(std::forward<Args>(args)...,
               pybind11::call_guard<team_guard, reset_after>());
  }
};
} // namespace standalone
} // namespace cosmolike_interface

#define COSMOLIKE_PIP_KW_ONLY ::pybind11::kw_only(),
#define COSMOLIKE_PIP_TEAM_GUARD \
  , ::pybind11::call_guard<::cosmolike_interface::standalone::team_guard>()
#define COSMOLIKE_PIP_MUTATOR \
  , ::pybind11::call_guard<::cosmolike_interface::standalone::team_guard, \
                           ::cosmolike_interface::standalone::reset_after>()
#else
#define COSMOLIKE_PIP_KW_ONLY
#define COSMOLIKE_PIP_TEAM_GUARD
#define COSMOLIKE_PIP_MUTATOR
#endif
