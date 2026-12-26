"""Evaluate verified BACCO weights with fixed triangle geometry prepared once.

Each Burger2025 network maps normalized inputs (Fourier coordinates,
cosmology, feedback parameters and the expansion factor) to one response
value through dense layers. The first layer is linear,

    h = W x + b = W_fixed x_fixed + W_varying x_varying + b,

so the part of the Fourier coordinates x_fixed, which stay the same on one
response grid, is computed once (PreparedNetwork.fixed_layer). Each
parameter point adds only W_varying x_varying. The weights are read with a
restricted unpickler that accepts plain values only.
"""

import pickle

import numpy as np
from scipy.special import expit


class _PlainWeightsUnpickler(pickle.Unpickler):
    """Read BACCO's plain containers without constructing Python objects."""

    def find_class(self, module, name):
        """Reject any pickle instruction that resolves an imported callable.

        Arguments:
          module = module named by the pickle instruction.
          name   = callable or class named by the pickle instruction.
        Raises:
          pickle.UnpicklingError for every global lookup.
        """
        raise pickle.UnpicklingError(
            f"BACCO weights cannot load a Python object: {module}.{name}.",
        )


def _require_plain_weights(value):
    """Check that a saved network contains only inert built-in values.

    Arguments:
      value = one node of the loaded weight dictionary.
    Returns:
      nothing when every node is a dict, list, string, integer or float.
    Raises:
      ValueError when the weight representation contains another type.
    """
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("BACCO weight keys must be plain strings.")
            _require_plain_weights(item)
    elif type(value) is list:
        for item in value:
            _require_plain_weights(item)
    elif type(value) not in (str, int, float):
        raise ValueError("BACCO weights must contain only plain Python values.")


class PreparedNetwork:
    """Keep a network's geometry contribution to its first layer.

    The Fourier coordinates stay fixed across physical parameter points on
    one response grid. Computing their first-layer product once leaves only
    the cosmology-dependent part of that layer for each evaluation.

    Arguments:
      path     = verified installed pickle containing one Burger2025 network.
      geometry = named float32 Fourier coordinates with matching row counts.
    Returns:
      a network that evaluates positive float64 responses for those rows.
    """

    def __init__(self, path, geometry):
        """Load a verified network and project its fixed Fourier coordinates."""
        with open(path, "rb") as handle:
            saved = _PlainWeightsUnpickler(handle).load()
        _require_plain_weights(saved)
        self.parameters = list(saved["parameters"])
        self.ranges = saved["parameter_ranges"]
        self.mean = np.asarray(saved["param_train_mean"], dtype=float)
        self.std = np.asarray(saved["param_train_std"], dtype=float)
        self.feature_mean = float(np.asarray(saved["feature_train_mean"]).ravel()[0])
        self.feature_std = float(np.asarray(saved["feature_train_std"]).ravel()[0])
        self.scale = float(np.asarray(saved["scaling_division"]).ravel()[0])
        self.offset = float(np.asarray(saved["scaling_subtraction"]).ravel()[0])
        self.layers = []
        for index in range(len(saved["weights"])):
            layer = saved["weights"][f"layer_{index}"]
            weight = np.asarray(layer["w"], dtype=np.float32)
            bias = np.asarray(layer["b"], dtype=np.float32)
            self.layers.append((weight, bias))
        self.activation = []
        for alpha, beta in saved["hyper_params"]:
            self.activation.append((
                np.asarray(alpha, dtype=np.float32),
                np.asarray(beta, dtype=np.float32),
            ))
        if len(self.activation) != len(self.layers) - 1:
            raise ValueError("BACCO needs one activation per hidden layer.")
        self.fixed_indices = []
        self.variable_indices = []
        for index, name in enumerate(self.parameters):
            if name in geometry:
                self.fixed_indices.append(index)
            else:
                self.variable_indices.append(index)
        fixed_columns = []
        for index in self.fixed_indices:
            fixed_columns.append(np.asarray(geometry[self.parameters[index]], dtype=float))
        fixed_values = np.column_stack(fixed_columns)
        normalized = (fixed_values - self.mean[self.fixed_indices]) / self.std[self.fixed_indices]
        first_weight, first_bias = self.layers[0]
        self.fixed_layer = (
            normalized.astype(np.float32) @ first_weight[:, self.fixed_indices].T
            + first_bias
        ).astype(np.float32)

    def validate(self, coordinates, expfactor):
        """Check the complete trained parameter box before evaluating a network.

        Arguments:
          coordinates = named cold cosmology and feedback coordinates.
          expfactor   = scale factor in the installed calibration interval.
        Returns:
          nothing; an invalid coordinate raises ValueError.
        """
        for name, bounds in self.ranges.items():
            if "k" == name:
                continue
            value = expfactor if "expfactor" == name else coordinates[name]
            if not np.isfinite(value) or not bounds[0] <= value <= bounds[1]:
                raise ValueError(f"BACCO {name} is outside {bounds}.")

    def evaluate(self, coordinates, expfactor, rows=None):
        """Evaluate selected geometry rows with float32 trained arithmetic.

        Arguments:
          coordinates = named cold cosmology and feedback coordinates.
          expfactor   = scale factor checked against the trained box.
          rows        = selected geometry row indices, or all rows.
        Returns:
          positive finite float64 response array in requested row order.
        Raises:
          ValueError when a raw network output is nonpositive or nonfinite.
        """
        values = dict(coordinates, expfactor=expfactor)
        varying = []
        for index in self.variable_indices:
            varying.append(values[self.parameters[index]])
        normalized = (np.asarray(varying) - self.mean[self.variable_indices]) / self.std[self.variable_indices]
        first_weight = self.layers[0][0]
        variable_layer = normalized.astype(np.float32) @ first_weight[:, self.variable_indices].T
        if rows is None:
            activation = self.fixed_layer + variable_layer
        else:
            activation = self.fixed_layer[rows] + variable_layer
        # Hidden layers: the saved activation x*[beta + (1-beta)*sigmoid(alpha*x)],
        # then the next dense layer.
        for (alpha, beta), (weight, bias) in zip(self.activation, self.layers[1:]):
            # expit stays finite even when a float32 alpha*activation exceeds
            # the range where exp(-x) would overflow.
            gate = beta + (np.float32(1.0) - beta) * expit(alpha * activation)
            activation = (activation * gate) @ weight.T + bias
        # Undo the training normalization of the output feature.
        response = (
            (activation[:, 0].astype(float) * self.feature_std + self.feature_mean)
            * self.scale + self.offset
        )
        if not np.all(np.isfinite(response)) or not np.all(response > 0.0):
            raise ValueError("BACCO returned a nonpositive or nonfinite response.")
        return response
