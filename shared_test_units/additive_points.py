"""Run the two additional frozen points with one fresh model per point."""

import importlib
import json
import math
from pathlib import Path


KINDS = ("strong_tatt", "higher_order")
REAL_SPACE = frozenset({
    "lsst_y1", "roman_real", "des_y3", "desy1xplanck", "des_cluster",
})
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
    """Return the one survey example carrying both additive checks, if any."""
    project = Path(u.TESTS_DIR).resolve().parent.name
    return PROJECT_EXAMPLES.get(project)


def point_key(kind, example):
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
    """Compare the full vector with its saved prediction at this survey point."""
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
