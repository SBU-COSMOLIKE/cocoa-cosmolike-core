#ifndef COSMOLIKE_THREEPCF_INTERFACE_HPP
#define COSMOLIKE_THREEPCF_INTERFACE_HPP

#include "../interactive_failure.hpp"
#include <carma.h>
#include <armadillo>
#include <algorithm>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <string_view>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <initializer_list>
#include <vector>
#include <cmath>
#include <spdlog/spdlog.h>

namespace py = pybind11;

namespace cosmolike_interface {

using array_3pcf = pybind11::array_t<double, pybind11::array::c_style>;
using int_array_3pcf = pybind11::array_t<int, pybind11::array::c_style>;

// ---------------------------------------------------------------------------
// Element count of an output buffer that C++ code sizes itself, such as
// an Armadillo column in a notebook wrapper.
//
// The product of the factors must fit size_t, and so must its byte
// count for double elements. A zero factor is allowed and gives an
// empty buffer. An overflow raises a Python ValueError in every build;
// input_count_3pcf below goes through fail_interactive instead, which
// exits in a project module.
//
// Parameters:
//   factors - the dimensions, written as a brace list {a, b, c}
//
// Returns:
//   the product of the dimensions: the number of elements
// ---------------------------------------------------------------------------
inline size_t checked_product_3pcf(
  const std::initializer_list<size_t> factors
)
{
  size_t product = 1;
  for (const size_t factor : factors) {
    if (0 != factor && product > SIZE_MAX/factor) {
      throw pybind11::value_error("3pcf array element count overflows.");
    }
    product *= factor;
  }
  if (product > SIZE_MAX/sizeof(double)) {
    throw pybind11::value_error("3pcf array byte count overflows.");
  }
  return product;
}

// ---------------------------------------------------------------------------
// Element count of an input array shape, with overflow guards.
//
// Each dimension must be positive and fit an int, and the running
// product must fit size_t. The final bound divides PY_SSIZE_T_MAX by
// sizeof(double) because Python measures an array in bytes with the
// signed type ssize_t: an element count beyond that bound could never
// become a valid double array on the Python side, even when size_t
// itself could hold it.
//
// Parameters:
//   shape - the array dimensions, as NumPy reports them
//
// Returns:
//   the product of the dimensions: the number of array elements
// ---------------------------------------------------------------------------
inline size_t input_count_3pcf(
  // axis lengths of the requested C-order storage
  const std::vector<pybind11::ssize_t>& shape
)
{
  static constexpr std::string_view fname = "input_count_3pcf";
  size_t product = 1;

  for (const auto length : shape) {
    if (!(0 < length && INT_MAX >= length)) {
      fail_interactive("{}: 3pcf interface: invalid array dimension", fname);
    }
    if (!(static_cast<size_t>(length) <= SIZE_MAX/product)) {
      fail_interactive("{}: 3pcf interface: array dimension product "
        "overflows", fname);
    }
    product *= static_cast<size_t>(length);
  }

  if (!(product <= static_cast<size_t>(PY_SSIZE_T_MAX)
        /sizeof(double))) {
    fail_interactive("{}: 3pcf interface: array byte count overflows", fname);
  }

  return product;
}


// Check the original Python object before pybind11 can discard the
// MaskedArray subclass while casting to a typed NumPy array. A
// MaskedArray raises ValueError directly, in every build.
inline void reject_masked_3pcf(const pybind11::handle supplied)
{
  const pybind11::object masked =
      pybind11::module_::import("numpy.ma").attr("MaskedArray");
  if (pybind11::isinstance(supplied, masked)) {
    throw pybind11::value_error("3pcf inputs cannot be MaskedArray objects");
  }
}

// Keep the existing float caster for public mean helpers, but inspect
// the original object first so its mask cannot disappear in conversion.
inline array_3pcf checked_float_3pcf(const pybind11::object& supplied)
{
  reject_masked_3pcf(supplied);
  return pybind11::cast<array_3pcf>(supplied);
}

// Notebook real-valued inputs keep float and integer NumPy dtypes,
// including arrays made from lists, while refusing masks and non-real kinds.
// The result is float64 and can share the caller's memory when the input
// already is float64. A MaskedArray raises ValueError; an object NumPy cannot
// convert, or a bool, complex, text or object dtype, raises TypeError.
// Both are raised directly, in every build.
inline pybind11::array real_notebook_array_3pcf(
    const pybind11::handle supplied)
{
  reject_masked_3pcf(supplied);
  const pybind11::array original = pybind11::array::ensure(supplied);
  if (!original) {
    throw pybind11::type_error("3pcf input must be a real numeric array");
  }
  const char kind = original.dtype().kind();
  if ('f' != kind && 'i' != kind && 'u' != kind) {
    throw pybind11::type_error("3pcf input must be a real numeric array");
  }
  const pybind11::array converted =
      pybind11::array_t<double, pybind11::array::forcecast>::ensure(original);
  if (!converted) {
    throw pybind11::type_error("3pcf input must be a real numeric array");
  }
  return converted;
}

// ---------------------------------------------------------------------------
// Copy every element of a NumPy array, in any memory layout, into
// storage the caller has already allocated: a new NumPy array or an
// Armadillo object. Nothing is allocated here, and the input is never
// modified.
//
// The bytes of each element are copied unchanged, without a dtype
// conversion. destination must therefore hold input.size() elements of
// the input's own type, input.itemsize() bytes each.
//
// column_major_destination selects the output order:
//   - false: C order (row-major, the last index changing fastest);
//   - true: Armadillo order (the first index changing fastest).
// An input already stored in that order is copied with one memcpy.
//
// Otherwise the loop walks the flat C-order index and decodes it into
// one coordinate per axis, like reading a mixed-radix number: the
// remainder modulo the last dimension is the last coordinate, and the
// quotient continues with the next axis. The same coordinates give the
// position in an Armadillo destination.
//
// Each coordinate then multiplies that axis's stride (NumPy strides
// count bytes, not elements, and can be negative) to find the source
// element wherever the view scattered it. std::memcpy also reads an
// element that is not aligned to its type.
//
// require_finite reads the copied values as double, so only float64
// copies set it. A NaN or infinity then goes to fail_interactive with
// finite_error as the message: the pip module raises ValueError, and a
// survey module logs the message and exits.
//
// An empty input copies nothing. The copy runs on the calling thread
// and starts no OpenMP region.
// ---------------------------------------------------------------------------
inline void copy_strided_3pcf(
  const pybind11::array& input, // validated NumPy source; read only
  char* destination, // caller's storage, input.size()*itemsize bytes
  const bool column_major_destination, // true: Armadillo order
  const bool require_finite, // refuse NaN or infinity (float64 only)
  const std::string_view finite_error // message for that refusal
)
{
  static constexpr std::string_view fname = "copy_strided_3pcf";
  const size_t count = static_cast<size_t>(input.size());
  if (0 == count) {
    return;
  }
  const size_t element_size = static_cast<size_t>(input.itemsize());
  const char* source = static_cast<const char*>(input.data());
  const bool matching_order = column_major_destination
      ? 0 != (input.flags() & pybind11::array::f_style)
      : 0 != (input.flags() & pybind11::array::c_style);
  if (matching_order) {
    std::memcpy(destination, source, count*element_size);
  } else {
    const int rank = input.ndim();
    for (size_t index=0; index<count; index++) {
      size_t remainder = index;
      pybind11::ssize_t offset = 0;
      size_t destination_index = 0;
      for (int axis=rank-1; axis>=0; axis--) {
        const size_t length = static_cast<size_t>(input.shape(axis));
        const size_t coordinate = remainder%length;
        remainder /= length;
        offset += static_cast<pybind11::ssize_t>(coordinate)
            *input.strides(axis);
        destination_index = destination_index*length+coordinate;
      }
      const size_t output_index = column_major_destination
          ? destination_index : index;
      std::memcpy(destination+output_index*element_size,
          source+offset, element_size);
    }
  }
  if (require_finite) {
    for (size_t index=0; index<count; index++) {
      double value;
      std::memcpy(&value, destination+index*element_size, sizeof(value));
      if (!std::isfinite(value)) {
        fail_interactive("{}: {}", fname, finite_error);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// One validated input array, as a borrowed view or a private copy, of
// float64 (integer = false) or C int, that is int32 (integer = true).
//
//   - Production (notebook = false) requires a NumPy array of exactly
//     that dtype, stored as one C-order block (row-major, the last index
//     changing fastest) and aligned for the element type. It returns a
//     view: the same Python object, sharing the caller's memory. The
//     returned object holds a reference that keeps the caller's buffer
//     alive while the binding reads it; the caller still owns the data.
//   - Notebook (notebook = true) also accepts a list or a strided view.
//     A real input becomes float64 (real_notebook_array_3pcf). An integer
//     input of another width is range-checked and converted to int32. It
//     returns a new C-order array that owns its storage, so a later
//     change to the caller's array cannot reach the result.
//
// Both routes require the requested rank and every axis length in
// [1, INT_MAX] (input_count_3pcf). Values are not checked for finiteness.
//
// Errors:
//   - ValueError, raised directly in every build, for a MaskedArray;
//   - TypeError, raised directly, when the notebook route cannot convert
//     the object, or a real input has no float or integer dtype;
//   - fail_interactive for the other refusals: a production input that
//     is not a NumPy array, a wrong dtype, rank or axis length, an
//     integer outside the int32 range, and a production buffer that is
//     not C-order or not aligned. The pip module raises ValueError; a
//     survey module logs the message and exits.
// ---------------------------------------------------------------------------
inline pybind11::array input_array_source_3pcf(
  const pybind11::handle object, // Python buffer to validate or copy
  const int rank, // required number of array axes
  // true copies notebook inputs; false borrows production arrays
  const bool notebook,
  const bool integer // true for C int, false for double
)
{
  static constexpr std::string_view fname = "input_array_source_3pcf";
  pybind11::array input;
  if (notebook) {
    if (integer) {
      reject_masked_3pcf(object);
      input = pybind11::array::ensure(object);
    } else {
      input = real_notebook_array_3pcf(object);
    }
    if (!input) {
      throw pybind11::type_error("3pcf notebook input must be an array");
    }
  } else {
    reject_masked_3pcf(object);
    if (!(pybind11::isinstance<pybind11::array>(object))) {
      fail_interactive("{}: 3pcf interface: numerical inputs must be "
        "NumPy arrays", fname);
    }
    input = pybind11::reinterpret_borrow<pybind11::array>(object);
  }
  // check_ compares the data types. Comparing the two dtype objects would
  // refuse a float64 array that another process sent, because unpickling
  // makes a new dtype object.
  const bool exact_dtype = integer
      ? pybind11::array_t<int>::check_(input)
      : pybind11::array_t<double>::check_(input);
  if (!exact_dtype) {
    // The notebook route copies its inputs anyway, so an integer array of
    // another width (NumPy's default int64, for example) is converted
    // after a range check, as the other notebook adapters do. Production
    // borrows the buffer and keeps requiring the exact dtype.
    //
    bool converted = false;
    if (integer) {
      const char kind = input.dtype().kind();
      if (notebook && ('i' == kind || 'u' == kind)) {
        // The range check guarantees that astype cannot wrap a value
        // when it narrows the array to the C integer type.
        if (input.size() > 0) {
          const double minimum = pybind11::cast<double>(input.attr("min")());
          const double maximum = pybind11::cast<double>(input.attr("max")());
          if (!(static_cast<double>(INT_MIN) <= minimum
                && static_cast<double>(INT_MAX) >= maximum)) {
            fail_interactive("{}: 3pcf interface: integer input exceeds the "
              "range of its C type", fname);
          }
        }
        input = pybind11::reinterpret_borrow<pybind11::array>(
          input.attr("astype")(pybind11::dtype::of<int>()));
        converted = true;
      }
    }

    // Every other mismatch is refused (fail_interactive): a real array
    // of another width, or any dtype mismatch on the borrowing
    // production route.
    if (!converted) {
      fail_interactive("{}: 3pcf interface: array has the wrong dtype; "
        "require float64 or int32 as documented", fname);
    }
  }

  if (!(input.ndim() == rank)) {
    fail_interactive("{}: 3pcf interface: array has the wrong rank", fname);
  }

  std::vector<pybind11::ssize_t> shape;
  for (int axis=0; axis<rank; axis++) {
    shape.push_back(input.shape(axis));
  }
  input_count_3pcf(shape);

  if (!notebook) {
    if (!(0 != (input.flags() & pybind11::array::c_style))) {
      fail_interactive("{}: 3pcf interface: production requires "
        "contiguous C-order inputs", fname);
    }
    // uintptr_t holds a pointer address for the alignment remainder.
    const auto address = reinterpret_cast<std::uintptr_t>(input.data());
    const size_t alignment = integer ? alignof(int) : alignof(double);
    if (!(0 == address%alignment)) {
      fail_interactive("{}: 3pcf interface: production input is not "
        "aligned for its C element type", fname);
    }
    return input;
  }

  pybind11::array result(integer ? pybind11::dtype::of<int>()
                                 : pybind11::dtype::of<double>(), shape);
  copy_strided_3pcf(input, static_cast<char*>(result.mutable_data()),
      false, false, "");
  return result;
}

// input_array_source_3pcf for float64 data. The result already has the
// exact dtype and C order, so reinterpret_borrow only relabels it as
// array_3pcf: no check, conversion or copy happens there. Ownership and
// errors as in input_array_source_3pcf.
inline array_3pcf input_array_3pcf(
  const pybind11::handle object, // Python input
  const int rank, // expected physical rank
  const bool notebook // copy in notebook mode
)
{
  return pybind11::reinterpret_borrow<array_3pcf>(
      input_array_source_3pcf(object, rank, notebook, false));
}

// The same for C int (int32) data, such as source-bin pairs and xi
// signs, relabeled as int_array_3pcf.
inline int_array_3pcf input_int_array_3pcf(
  const pybind11::handle object, // Python input
  const int rank, // expected physical rank
  const bool notebook // copy in notebook mode
)
{
  return pybind11::reinterpret_borrow<int_array_3pcf>(
      input_array_source_3pcf(object, rank, notebook, true));
}



// Check the rank and axis lengths of a borrowed NumPy argument, naming
// the offending argument in the diagnostic. A wrong rank, or an axis
// length outside [1, INT_MAX], is refused (fail_interactive).
inline void rank_3pcf(
    const py::array& values, // borrowed NumPy argument
    const int rank, // required number of physical axes
    const std::string_view name // argument name for the diagnostic
  )
{
  static constexpr std::string_view fname = "rank_3pcf";
  if (values.ndim() != rank) {
    fail_interactive("{}: 3pcf interface: {} has the wrong rank", fname, name);
  }

  for (int axis=0; axis<rank; axis++) {
    if (1 > values.shape(axis)
        || INT_MAX < values.shape(axis)) {
      fail_interactive("{}: 3pcf interface: {} has an invalid axis",
        fname, name);
    }
  }
}


// C-contiguity describes strides, not pointer alignment. A NumPy
// buffer built with a one-byte offset can be contiguous, yet a typed
// read of a double through a misaligned pointer is undefined behavior
// in C. Reject such a buffer before the first typed dereference.
inline void aligned_3pcf(
    const py::array& values, // borrowed array before typed data access
    const std::size_t alignment, // alignof its C element type
    const std::string_view name // argument name for the diagnostic
  )
{
  static constexpr std::string_view fname = "aligned_3pcf";
  // uintptr_t holds a pointer address for the alignment remainder.
  const auto address = reinterpret_cast<std::uintptr_t>(values.data());
  if (0 != address%alignment) {
    fail_interactive("{}: 3pcf interface: {} has an unaligned buffer",
      fname, name);
  }
}


// Refuse (fail_interactive) any real array with a NaN or infinite
// element. The alignment check runs first, so the typed read below is
// defined.
inline void finite_3pcf(
    const array_3pcf& values, // real array in any physical units
    const std::string_view name // argument name for the diagnostic
  )
{
  static constexpr std::string_view fname = "finite_3pcf";
  aligned_3pcf(values, alignof(double), name);

  for (py::ssize_t index=0; index<values.size(); index++) {
    if (!std::isfinite(values.data()[index])) {
      fail_interactive("{}: 3pcf interface: {} must be finite", fname, name);
    }
  }
}


// Refuse (fail_interactive) a value that is NaN or infinite, or falls
// below its physical lower bound; strict excludes zero as well, for
// quantities such as side lengths. The test is written as
// !(value >= bound) so that NaN fails.
inline void lower_bound_3pcf(
    const array_3pcf& values, // real array; NaN or infinity is refused
    const bool strict, // true: >0, false: >=0
    const std::string_view name // argument name for the diagnostic
  )
{
  static constexpr std::string_view fname = "lower_bound_3pcf";
  for (py::ssize_t index=0; index<values.size(); index++) {
    if (!std::isfinite(values.data()[index])
        || !(strict ? values.data()[index] > 0.0
                    : values.data()[index] >= 0.0)) {
      fail_interactive("{}: 3pcf interface: {} violates its lower bound",
        fname, name);
    }
  }
}


// ---------------------------------------------------------------------------
// Convert one notebook input into a new NumPy array of float64
// (integer = false) or C int, that is int32 (integer = true), stored
// first index fastest, ready for an Armadillo copy.
//
// The bindings pass the raw Python object, so no binding-level caster
// (the automatic Python-to-C++ conversion of a binding argument) sees
// it: such a caster can zero-fill a long Python list. py::array::ensure
// converts the object as numpy.asarray does, so lists, slices, read-only
// and Fortran-order arrays are accepted. No input caster of CARMA, the
// NumPy-Armadillo bridge library, runs on this route.
//
// astype(order="F", copy=True) then makes a private copy that Python
// owns. Its Fortran order matches Armadillo's first-index-fastest
// storage, so copy_column_3pcf and its siblings move it with one memcpy
// into memory the Armadillo object owns. The notebook_* helpers below
// drop this temporary right after that copy. The caller's array is only
// read. Finite values are not checked here: the wrapper that receives
// the Armadillo copy checks them.
//
// Errors:
//   - ValueError, raised directly in every build, for a MaskedArray;
//   - TypeError, raised directly, when NumPy cannot convert the object;
//   - fail_interactive for a wrong rank, an axis length outside
//     [1, INT_MAX] (rank_3pcf), a real input without a float or integer
//     dtype, and an integer input without an integer dtype or with
//     values outside the int32 range. The pip module raises ValueError; a
//     survey module logs the message and exits.
// ---------------------------------------------------------------------------
inline py::array notebook_owned_array_3pcf(
    const py::object& input, // array-like; may be strided or read-only
    const int rank, // physical rank: vector, matrix or cube
    const bool integer // true for integer tables
  )
{
  static constexpr std::string_view fname = "notebook_owned_array_3pcf";
  reject_masked_3pcf(input);
  const py::array values = py::array::ensure(input);
  if (!values) {
    throw py::type_error("3pcf notebook input must be a real numeric array");
  }
  rank_3pcf(values, rank, "notebook input");

  if (integer) {
    const char kind = values.dtype().kind();
    if ('i' != kind && 'u' != kind) {
      fail_interactive("{}: 3pcf interface: triplets must have integer "
        "dtype", fname);
    }

    // The values must fit int32 before astype narrows them.
    const double minimum = py::cast<double>(values.attr("min")());
    const double maximum = py::cast<double>(values.attr("max")());
    if (!(INT_MIN <= minimum
          && INT_MAX >= maximum)) {
      fail_interactive("{}: 3pcf interface: triplets exceed int32 "
        "range", fname);
    }
  } else {
    const char kind = values.dtype().kind();
    if ('f' != kind && 'i' != kind && 'u' != kind) {
      fail_interactive("{}: 3pcf interface: physical inputs must have a real "
        "numeric dtype", fname);
    }
  }

  const py::object owned = values.attr("astype")(
      integer ? py::dtype::of<int>() : py::dtype::of<double>(),
      py::arg("order") = "F", py::arg("copy") = true);
  return py::reinterpret_borrow<py::array>(owned);
}

// The caller validates dtype and rank before these ownership copies. A byte
// walk also accepts negative strides and unaligned notebook views.
//
// Each copy allocates an Armadillo object of the input's shape, which
// owns its memory, and fills it with copy_strided_3pcf in Armadillo
// order. The bytes are copied without conversion, so a float64 copy
// needs a float64 input and an int copy an int32 input. With
// require_finite, a NaN or infinity is refused through fail_interactive
// with finite_error as the message.
inline arma::Col<double> copy_column_3pcf(
    const py::array& values, // validated rank-one real input
    const bool require_finite, // check copied values
    const std::string_view finite_error // refusal text
  )
{
  arma::Col<double> output(values.shape(0));
  copy_strided_3pcf(values, reinterpret_cast<char*>(output.memptr()),
      true, require_finite, finite_error);
  return output;
}

// Rank two: entry (row, column) of the matrix is input[row, column].
inline arma::Mat<double> copy_matrix_3pcf(
    const py::array& values, // validated rank-two real input
    const bool require_finite, // check copied values
    const std::string_view finite_error // refusal text
  )
{
  arma::Mat<double> output(values.shape(0), values.shape(1));
  copy_strided_3pcf(values, reinterpret_cast<char*>(output.memptr()),
      true, require_finite, finite_error);
  return output;
}

// Rank three: rows, columns and slices are NumPy axes 0, 1 and 2.
inline arma::Cube<double> copy_cube_3pcf(
    const py::array& values, // validated rank-three real input
    const bool require_finite, // check copied values
    const std::string_view finite_error // refusal text
  )
{
  arma::Cube<double> output(values.shape(0), values.shape(1),
      values.shape(2));
  copy_strided_3pcf(values, reinterpret_cast<char*>(output.memptr()),
      true, require_finite, finite_error);
  return output;
}

// int32 column, for example source-bin labels. Integers need no finite
// check.
inline arma::Col<int> copy_int_column_3pcf(const py::array& values)
{
  arma::Col<int> output(values.shape(0));
  copy_strided_3pcf(values, reinterpret_cast<char*>(output.memptr()),
      true, false, "");
  return output;
}

// int32 matrix, for example source-bin triplets [row, 3].
inline arma::Mat<int> copy_int_matrix_3pcf(const py::array& values)
{
  arma::Mat<int> output(values.shape(0), values.shape(1));
  copy_strided_3pcf(values, reinterpret_cast<char*>(output.memptr()),
      true, false, "");
  return output;
}



// Notebook inputs as Armadillo objects that own their memory:
// notebook_owned_array_3pcf, then one of the copies above, without a
// finite check. Errors as in notebook_owned_array_3pcf. This one returns
// a float64 column.
inline arma::Col<double> notebook_column_3pcf(const py::object& input)
{
  return copy_column_3pcf(notebook_owned_array_3pcf(input, 1, false),
      false, "");
}

// Float64 matrix of the input's shape [rows, columns].
inline arma::Mat<double> notebook_matrix_3pcf(const py::object& input)
{
  return copy_matrix_3pcf(notebook_owned_array_3pcf(input, 2, false),
      false, "");
}

// Float64 cube of the input's shape [rows, columns, slices].
inline arma::Cube<double> notebook_cube_3pcf(const py::object& input)
{
  return copy_cube_3pcf(notebook_owned_array_3pcf(input, 3, false),
      false, "");
}

// int32 matrix of integer labels, such as the covariance's source-bin
// triplets [row, 3].
inline arma::Mat<int> notebook_int_matrix_3pcf(const py::object& input)
{
  return copy_int_matrix_3pcf(notebook_owned_array_3pcf(input, 2, true));
}


// Clear the joint measurement singleton; the project calls this when
// it resets native state.
void reset_threepcf_joint_data();
// Full reset: drop the cached core-bridge model, clear the bridge state
// (reset_threepcf_core_bridge) and clear the joint measurement singleton.
void reset_threepcf_state();

// The native preparation stages share one refinement arithmetic:
// these helpers resolve the accuracy dictionaries that scale every
// sampling and integration count from its saved baseline
// (threepcf_interface.cpp documents the rules).
pybind11::dict init_accuracy_3pcf(
  const pybind11::object& value // None or explicit global/stage multipliers
);
int accuracy_count_3pcf(
  const pybind11::dict& accuracy, // validated refinement multipliers
  double baseline, // unboosted count; never pass an already refined count
  const std::string& stage, // individual stage name
  bool integration, // select integration rather than sampling global factor
  bool endpoints // refine N-1 intervals while retaining both endpoints
);
pybind11::dict accuracy_projection_3pcf(
  const pybind11::dict& accuracy, // global and individual multipliers
  const pybind11::dict& baseline // unboosted projection-grid controls
);
pybind11::dict accuracy_quadrature_3pcf(
  const pybind11::dict& accuracy, // global and individual multipliers
  const pybind11::dict& baseline, // bounds and unboosted quadrature count
  const std::string& stage // individual quadrature name
);

// Mean and covariance share these fixed integration rules. Their
// bindings remain available when covariance generation is disabled.
pybind11::tuple quadrature_3pcf(
  double lower, // integration lower endpoint
  double upper, // integration upper endpoint
  int count, // quadrature order
  bool logarithmic // integrate uniformly in ln(x)
);
pybind11::tuple xi_bin_weights_3pcf(
  const std::vector<std::string>& kind, // observable name per row
  const pybind11::array_t<double>& angles, // [row,3], angles in radians
  int count, // separation quadrature order
  const pybind11::object& pair_weight // uniform_area or explicit weights
);

// bind_threepcf registers top-level helpers on the module and three
// Python submodules whose entry points run the same C kernels:
//   - production borrows NumPy arrays without copying them;
//   - notebook copies every input through Armadillo first;
//   - core bridges the global Cosmolike structs (threepcf.h).
// The project extension calls this function once, during module import.
void bind_threepcf(
    pybind11::module_& module // owning Python extension module
  );

}
#endif
