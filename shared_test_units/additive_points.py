"""Run the two additional frozen points with one fresh model per point.

How to read this module
-----------------------
Two frozen points add terms that the frozen example points leave out or
keep small. Each project of PROJECT_EXAMPLES runs both on its registered
example:

- strong_tatt: TATT with the five TATT coefficients of the maximum a
  posteriori (MAP) sample of a DES Y6 cosmic-shear chain, converted to the
  CosmoLike pivot z_0 = 0.62;
- higher_order: NLA with nonzero quadratic bias b2 and magnification bias,
  galaxy-shear computed non-Limber, and point masses in real space only.

suites._additive_point_method describes the physics, the conversion and
the pass rule; shared_test_units/README.md describes both points for users.

A point named <kind>_<example>, for example strong_tatt_example2, has three
frozen files, all pinned by the project's manifest_sha256.json:

- frozen/<kind>_<example>.json, the record (load_record checks it):
    example              = the EXAMPLES key it evaluates;
    kind                 = "strong_tatt" or "higher_order";
    changes              = {parameter name: value}, each value finite and
                           nonzero; sampled and fixed parameters alike;
    likelihood_overrides = likelihood options set on top of the frozen
                           configuration ({"adopt_limber_gs": 0} for
                           higher_order);
- frozen/data/<kind>_<example>.modelvector, the saved model vector: two
  columns, the index and the value of every entry, masked ones included;
- the chi2 under the key <kind>_<example> in frozen/reference_chi2.json.

Every evaluation builds one fresh model in its own process: the test
through common.own_process, the freeze modes through one freeze.py worker
(--additive-one) per point. evaluate_point leaves this isolation to its
caller.
"""

import importlib
import json
import math
from pathlib import Path


# The two point kinds; a record's kind and the first part of its key.
KINDS = ("strong_tatt", "higher_order")
# The real-space projects. Point masses exist only in real space, so only
# their higher_order records must set the PM parameters.
REAL_SPACE = frozenset({
    "lsst_y1", "roman_real", "des_y3", "desy1xplanck", "des_cluster",
})
# The one example of each project that carries both points: the 3x2pt
# example2, and in DES Cluster the optical (galaxy) 3x2pt example4. A
# project outside this table, such as DES Y6, has no added point.
PROJECT_EXAMPLES = {
    "lsst_y1": "example2",
    "roman_real": "example2",
    "roman_fourier": "example2",
    "roman_kl": "example2",
    "des_y3": "example2",
    "desy1xplanck": "example2",
    "des_cluster": "example4",
}


def registered_example(u):
    """Return the one survey example carrying both additive checks, if any.

    The project is the name of the folder that holds tests/; a project
    outside PROJECT_EXAMPLES gets None.
    """
    project = Path(u.TESTS_DIR).resolve().parent.name
    return PROJECT_EXAMPLES.get(project)


def point_key(kind, example):
    """Return the key <kind>_<example> that names the files of one point.

    The key names the record frozen/<key>.json, the saved vector
    frozen/data/<key>.modelvector and the chi2 entry of reference_chi2.json,
    for example strong_tatt_example2. The order is the reverse of the
    <example>_<IA model> keys of the frozen examples (example2_tatt).

    Raises:
      ValueError when kind is not one of KINDS.
    """
    if kind not in KINDS:
        raise ValueError(f"Unknown additive point kind {kind!r}")
    return f"{kind}_{example}"


def load_record(u, key):
    """Require the installed point record and its exact frozen identity."""
    path = Path(u.FROZEN_DIR) / f"{key}.json"
    with path.open() as handle:
        record = json.load(handle)
    if not isinstance(record, dict):
        raise ValueError(f"{path} must contain a JSON object")
    for field in ("example", "kind", "changes", "likelihood_overrides"):
        if field not in record:
            raise ValueError(f"{path} is missing {field}")
    if point_key(record["kind"], record["example"]) != key:
        raise ValueError(f"{path} has mismatched example/kind")
    if record["example"] not in u.EXAMPLES:
        raise ValueError(f"{path} names unknown example {record['example']!r}")
    if not isinstance(record["changes"], dict) or not record["changes"]:
        raise ValueError(f"{path} needs nonempty changes")
    if not isinstance(record["likelihood_overrides"], dict):
        raise ValueError(f"{path} needs a likelihood_overrides object")
    if any(not math.isfinite(value) or value == 0 for value in record["changes"].values()):
        raise ValueError(f"{path} needs finite nonzero amplitudes")
    project = Path(u.TESTS_DIR).resolve().parent.name
    names = tuple(record["changes"])
    if record["kind"] == "strong_tatt":
        for suffix in ("A1_1", "A1_2", "A2_1", "A2_2", "BTA_1"):
            if sum(name.endswith("_" + suffix) for name in names) != 1:
                raise ValueError(f"{path} needs one {suffix} change")
    else:
        for term in ("B2", "BMAG") + (("PM",) if project in REAL_SPACE else ()):
            marker = "_PM" if term == "PM" else f"_{term}_"
            if not any(marker in name for name in names):
                raise ValueError(f"{path} is missing the {term} block")
        if record["likelihood_overrides"].get("adopt_limber_gs") != 0:
            raise ValueError(f"{path} must run non-Limber gs")
    return record


def evaluate_point(u, record):
    """Evaluate one installed point in this process; return chi2, vector, precision.

    The caller owns process isolation. In particular, a full freeze must run
    this function in a separate process for each point.
    """
    import numpy as np

    example = record["example"]
    kind = record["kind"]
    point_key(kind, example)
    changes = record["changes"]
    info = u.load_frozen_info(example, tatt=kind == "strong_tatt")
    like_name = u.EXAMPLES[example]["likelihood"]
    like_block = info["likelihood"][like_name]
    like_block.update(record["likelihood_overrides"])
    for name, value in changes.items():
        if name not in info["params"]:
            raise ValueError(f"{name} is absent from frozen {example} params")
        block = info["params"][name]
        if not isinstance(block, dict):
            raise ValueError(f"{name} has no parameter block in frozen {example}")
        if "prior" not in block:
            if "value" not in block:
                raise ValueError(f"{name} has neither prior nor fixed value")
            block["value"] = value
    model = u.make_model(info)
    try:
        point = dict(u.build_point(model, example, tatt=kind == "strong_tatt"))
        for name, value in changes.items():
            if name in point:
                point[name] = value
            elif "prior" in info["params"][name]:
                raise ValueError(f"Sampled change {name} is absent from {example} point")
        chi2 = float(u.evaluate_chi2(model, point))
        like = model.likelihood[like_name]
        inputs = dict(model.parameterization.to_input(point))
        vector = np.array(like.get_datavector(**inputs), dtype=np.float64, copy=True)
        interface = importlib.import_module(u._H.interface_module)
        precision = np.asarray(interface.get_inv_cov_masked(), dtype=np.float64)
        if vector.ndim != 1 or precision.shape != (len(vector), len(vector)):
            raise ValueError(f"{example} vector/precision shapes disagree: "
                             f"{vector.shape}, {precision.shape}")
        if not (np.isfinite(chi2) and np.isfinite(vector).all()
                and np.isfinite(precision).all()):
            raise ValueError(f"{example} additive evaluation is nonfinite")
        return chi2, vector, precision
    finally:
        model.close()


def _reference_vector(u, key):
    """Load the two-column index/value vector without discarding bad rows."""
    import numpy as np

    path = Path(u.FROZEN_DIR) / "data" / f"{key}.modelvector"
    rows = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if rows.ndim != 2 or rows.shape[1] != 2 or not len(rows):
        raise ValueError(f"{path} must have two columns and at least one row")
    if not np.array_equal(rows[:, 0], np.arange(len(rows))):
        raise ValueError(f"{path} has invalid vector indices")
    if not np.isfinite(rows[:, 1]).all():
        raise ValueError(f"{path} has nonfinite vector entries")
    return rows[:, 1]


def run_frozen_point(u, key):
    """Compare the full vector with its saved prediction at this survey point.

    Returns:
      (chi2, distance): the chi2 of the fresh evaluation, and the distance
      d^T C^-1 d of the fresh vector from the saved one. C^-1 is the
      masked inverse covariance of the likelihood (get_inv_cov_masked):
      the inverse of the retained rows, zero at the masked rows, so masked
      entries carry no weight.
    """
    record = load_record(u, key)
    if record["example"] != registered_example(u):
        raise ValueError(f"Unregistered survey example for {key}")
    reference = _reference_vector(u, key)
    chi2, vector, precision = evaluate_point(u, record)
    if vector.shape != reference.shape:
        raise ValueError(f"{key} reference and prediction shapes disagree")
    delta = vector - reference
    distance = float(delta @ precision @ delta)
    if not math.isfinite(distance) or distance < 0:
        raise ValueError(f"{key} has invalid vector distance {distance}")
    return chi2, distance
