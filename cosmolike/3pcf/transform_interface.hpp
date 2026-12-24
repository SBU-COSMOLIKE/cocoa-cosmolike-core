#ifndef COSMOLIKE_TRANSFORM_INTERFACE_HPP
#define COSMOLIKE_TRANSFORM_INTERFACE_HPP
#include <pybind11/pybind11.h>

namespace cosmolike_interface {

// Registers the transform bindings of a project module
// (transform_interface.cpp); the pip module uses
// bind_threepcf_transform_notebook (transform_wrapper.hpp) instead.
// bind_threepcf must run first: it creates the production and notebook
// submodules that this registration fetches and extends.
void bind_threepcf_transform(
    pybind11::module_& module // owning Python extension
  );

}
#endif
