#ifndef COSMOLIKE_INTERACTIVE_FAILURE_HPP
#define COSMOLIKE_INTERACTIVE_FAILURE_HPP

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <spdlog/spdlog.h>

namespace cosmolike_interface {

// fail_interactive reports an invalid request in the C++ layer between
// Python and the C kernels:
//   - the interface setters: generic_interface.cpp, its CMB and cluster
//     parts, and the other *_interface.cpp files, 3PCF included;
//   - the pybind wrappers (*_wrapper*.cpp), the covariance and 3PCF
//     bindings included.
// pk_1loop does not use it: its likelihood interface throws directly.
// What happens next depends on the build target:
//   - the pip module _cosmolike_core raises a Python ValueError, because
//     CMake defines COSMOLIKE_STANDALONE_EXCEPTIONS for that target only
//     (pybind11 maps std::invalid_argument to ValueError);
//   - a survey project module logs the message and exits with status 1.
// Call it outside OpenMP regions: the exception cannot leave one.
// The C kernels behind these bindings keep their own log_fatal + exit
// checks, so a C-level stop can still end the process in both builds.

[[noreturn]] inline void fail_interactive(const std::string_view message)
{
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  throw std::invalid_argument(std::string(message));
#else
  spdlog::critical("{}", message);
  std::exit(1);
#endif
}

// The same, with an spdlog format string ({} placeholders) and its values.
template <typename Arg, typename... Args>
[[noreturn]] inline void fail_interactive(
    spdlog::format_string_t<Arg, Args...> format,
    Arg&& arg, Args&&... args)
{
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  throw std::invalid_argument(spdlog::fmt_lib::format(
      format, std::forward<Arg>(arg), std::forward<Args>(args)...));
#else
  spdlog::critical(format, std::forward<Arg>(arg),
                   std::forward<Args>(args)...);
  std::exit(1);
#endif
}

} // namespace cosmolike_interface
#endif
