"""Measure numerical settings at a fixed survey point against a common reference.

The published diagnosis carries a receipt (receipt.json in the published
folder, written by --install with --native-selection): the digests of
everything the diagnosis is computed from (diagnostic_receipt_parts).
--check-receipt compares them with today's and prints "cost receipt:
match" or "cost receipt: repeat" with the parts that differ; a test driver
runs the diagnosis only after "repeat".
"""
import argparse
from contextlib import chdir
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .baseline_yamls import tests_path
from .common import HIGH_ACCURACY_CAMB_EXTRA_ARGS
from .freeze import configure_nmodels_threads
from .projection_suites import _check_native_threads, _interface, _masked_vector_fn
from .suites import nmodels_current_info, nmodels_draw, nmodels_focused_points


# Each configuration is evaluated untimed at the target (its vector, and
# the warm-up of every cache), then timed at TIMING_COUNT other points. One
# timed point is enough: an evaluation costs seconds to minutes, so the
# ratios between configurations are clear from a single call, and every
# extra point adds one evaluation per configuration.
TIMING_COUNT = 1

LOCAL = ("integration_accuracy_ss", "integration_accuracy_gs", "integration_accuracy_gg")
CMB_LOCAL = ("integration_accuracy_gk", "integration_accuracy_ks", "integration_accuracy_kk")
CLUSTER_LOCAL = (
    "integration_accuracy_cg", "integration_accuracy_n",
    "integration_accuracy_cc", "integration_accuracy_cs",
)
CAMB = ("AccuracyBoost", "k_per_logint", "kmax")


def _local_keys(u):
    """Return the project's optical, CMB-lensing or cluster integration controls."""
    keys = tuple(getattr(u, "ACCURACY_DIAGNOSTIC_LOCAL_KEYS", LOCAL))
    if keys not in (LOCAL, LOCAL + CMB_LOCAL, LOCAL + CLUSTER_LOCAL):
        raise ValueError(
            "ACCURACY_DIAGNOSTIC_LOCAL_KEYS must name ss, gs, gg, "
            "ss, gs, gg, gk, ks, kk, or ss, gs, gg, cg, n, cc, cs in that order"
        )
    return keys


def _validate_points(
    info,  # resolved model and current scientific priors
    like,  # the single Gaussian survey likelihood
    target,  # full sampled coordinates at the suspected failure
    timing,  # TIMING_COUNT full points, other than the target, for timing
):
    """Check explicit coordinates, coupled priors and distinct nuisance/cosmology inputs."""
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    prior = Prior(Parameterization(info["params"]), info_prior=info.get("prior"))
    names = set(prior.params)
    if len(timing) != TIMING_COUNT:
        raise ValueError(f"Supply exactly {TIMING_COUNT} timing row(s).")
    rows = [target, *timing]
    for index, point in enumerate(rows):
        if set(point) != names:
            raise ValueError(f"Row {index} has different sampled names: {set(point) ^ names}")
        values = np.array([point[name] for name in prior.params], dtype=float)
        if not np.isfinite(values).all() or not np.isfinite(prior.logps(x=values)).all():
            raise ValueError(f"Row {index} is outside the supplied model's prior.")
    nuisance = names.intersection(info["likelihood"][like]["params"])
    for label, group in (("nuisance", nuisance), ("cosmology", names - nuisance)):
        if not group or len({tuple(point[k] for k in sorted(group)) for point in rows}) != 1 + TIMING_COUNT:
            raise ValueError(f"Target and timing rows must have distinct {label} coordinates.")


def _settings(
    u,  # project's pushed native accuracy controls
    info,  # resolved ordinary model (never mutated)
    like,  # component name of the survey
    overrides,  # optional numerical reference overrides by component
    extended=False,  # include higher global levels and combined native settings
):
    """Return baseline and candidate settings with their common refined reference."""
    local_keys = _local_keys(u=u)
    normal = {
        "likelihood": info["likelihood"][like],
        "camb": info["theory"]["camb"]["extra_args"],
    }
    high = {"likelihood": dict(u.HIGH_ACCURACY_LIKELIHOOD), "camb": {}}
    for key in CAMB:
        high["camb"][key] = HIGH_ACCURACY_CAMB_EXTRA_ARGS[key]
    for group, options in high.items():
        for key, value in options.items():
            options[key] = max(normal[group][key], value)
    for group, options in overrides.items():
        if group not in high or not isinstance(options, dict):
            raise ValueError("Reference overrides use likelihood and camb mappings.")
        allowed = set(high[group])
        if group == "likelihood":
            allowed.update(local_keys)
        for key, value in options.items():
            if key not in allowed:
                raise ValueError(f"Unsupported numerical override: {group}.{key}")
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{group}.{key} requires a numerical value.")
            if key in ("lmax", "integration_accuracy", "k_per_logint") and type(value) != int:
                raise ValueError(f"{group}.{key} requires an integer.")
            if "integration_accuracy" == key:
                if not 0 <= value <= 126:
                    raise ValueError("The reference integration level must be in [0, 126].")
            elif value <= 0:
                raise ValueError(f"{group}.{key} must be positive.")
            if not np.isfinite(value) or value < normal[group][key]:
                raise ValueError(f"{group}.{key} must keep or raise the ordinary setting.")
            high[group][key] = value
    candidates = {"ordinary": {}}
    for group, options in high.items():
        keys = list(options)
        if group == "likelihood":
            keys = list(local_keys) + [key for key in keys if key not in local_keys]
        for key in keys:
            base = normal[group][key]
            stop = options.get(key, base)
            if key in local_keys:
                values = [2 * base, 4 * base]
                if extended and key == "integration_accuracy_ss":
                    values.extend([8 * base, 16 * base])
                if stop > base:
                    values.append(stop)
            elif key == "accuracyboost":
                values = [min(value, stop) for value in (1.5, 2)] + [stop]
            elif key == "integration_accuracy":
                levels = (1, 2, 3, 4, 5, 6) if extended else (1, 2, 3)
                values = [min(value, stop) for value in levels] + [stop]
            else:
                values = [stop]
            for value in values:
                if value > base:
                    candidates[f"{group}.{key}={value:g}"] = {group: {key: value}}
    if extended:
        for ss in (4, 8, 16):
            changes = {}
            factors = [ss] + [2] * (len(local_keys) - 1)
            for key, factor in zip(local_keys, factors, strict=True):
                changes[key] = factor * normal["likelihood"][key]
            factor_label = ",".join(str(factor) for factor in factors)
            candidates[f"local factors ×({factor_label})"] = {"likelihood": changes}
        level = max(normal["likelihood"]["integration_accuracy"], 6)
        boost = max(normal["likelihood"]["accuracyboost"], 3)
        candidates[f"native boost {boost:g}, level {level}"] = {
            "likelihood": {
                "accuracyboost": boost,
                "integration_accuracy": level,
            },
        }
    candidates["reference"] = high
    return candidates


def _read_inputs(u, args, extended=False):
    """Load the teaching example or a supplied model with its complete input points."""
    from cobaya.input import update_info
    from cobaya.yaml import yaml_load_file

    if args.config:
        if args.point is None or args.timing_points is None or args.seed is not None:
            raise ValueError("--config requires --point and --timing-points.")
        source = args.config.resolve()
        info = yaml_load_file(str(source))
        info.pop("sampler", None)
        info.pop("output", None)
        info = update_info(info)
        if "camb" not in info["theory"] or len(info["likelihood"]) != 1:
            raise ValueError("Supply one Gaussian survey likelihood and the CAMB provider.")
        like = next(iter(info["likelihood"]))
        if like not in {case["likelihood"] for case in u.EXAMPLES.values()}:
            raise ValueError(f"The project interface does not own likelihood {like}.")
        target = yaml_load_file(str(args.point))
        table = np.genfromtxt(args.timing_points, names=True, ndmin=1)
        timing = []
        for row in table:
            timing.append({name: float(row[name]) for name in table.dtype.names})
        sources = [source, args.point, args.timing_points]
        label = "Supplied parameter point"
        provenance = args.point.with_name("provenance.json")
        if provenance.is_file():
            metadata = json.loads(provenance.read_text())
            supplied_label = metadata.get("point_label")
            if supplied_label is not None:
                if not isinstance(supplied_label, str) or not supplied_label.strip():
                    raise ValueError("Point provenance has an invalid point_label.")
                label = supplied_label.strip()
        expected_score = None
    else:
        if args.point is not None or args.timing_points is not None:
            raise ValueError("Use --config with custom point and timing files.")
        example = "example2"
        info, _ = nmodels_current_info(u=u, example=example)
        case = u.EXAMPLES[example]
        like = case["likelihood"]
        tests = Path(u.TESTS_DIR)
        source = tests.parent / case["provenance"]
        seed = 191 if args.seed is None else args.seed
        broad_path = Path(tests_path(u, u.NMODELS_POINT_TABLES[example][0]))
        with np.load(broad_path, allow_pickle=False) as saved:
            seeds = list(saved["seeds"])
        if seed not in seeds:
            raise ValueError(f"Unknown saved broad-point seed {seed}.")
        index = seeds.index(seed)
        broad, _ = nmodels_draw(u=u, example=example)
        target = broad[index]
        focused, _ = nmodels_focused_points(u=u, example=example)
        timing = focused[:TIMING_COUNT]
        scores = Path(tests_path(u, case["nmodels_broad_scores"]))
        expected_score = float(np.loadtxt(scores)[index, 2])
        focused_path = Path(tests_path(u, u.NMODELS_FOCUSED_POINT_TABLES[example][0]))
        sources = [source, broad_path, focused_path, scores]
        label = f"{dict(u.NMODELS_EXAMPLES)[example]}, seed {seed}"
    info["likelihood"][like]["print_datavector"] = False
    allowed = getattr(u, "ACCURACY_DIAGNOSTIC_ALLOWED_LIKELIHOODS", None)
    if allowed is not None and like not in allowed:
        raise ValueError(f"The cost diagnostic does not support {like}.")
    info["timing"] = True
    info["stop_at_error"] = True
    info["debug"] = 30
    _validate_points(info=info, like=like, target=target, timing=timing)
    if info["likelihood"][like].get("use_emulator", 0):
        raise ValueError("Supply the native survey likelihood for numerical diagnostics.")
    overrides = {}
    if args.reference_overrides:
        overrides = yaml_load_file(str(args.reference_overrides))
        sources.append(args.reference_overrides)
        expected_score = None
    cases = _settings(
        u=u,
        info=info,
        like=like,
        overrides=overrides,
        extended=extended,
    )
    # hashes = {file: SHA-256} of the input files (yaml text, point
    # tables, scores): a receipt saved as input_sha256, never compared.
    # A refinement compares the record's own target, timing points,
    # cases and tolerance, plus the computation identity.
    # the keys name the committed files (stable_path), so a file of a test
    # run's folder is labelled as tests/... and never by its job folder
    from .baseline_yamls import stable_path

    project = Path(u.TESTS_DIR).parent.resolve()
    hashes = {}
    for path in sources:
        label = os.path.relpath(stable_path(path.resolve()), project)
        hashes[label] = sha256(path.read_bytes()).hexdigest()
    return info, like, target, timing, cases, label, hashes, expected_score


def diagnostic_computation_identity(
    u,  # project interface; its tests folder locates Cocoa and the project
):
    """Return the computation identity of this project.

    It is common.computation_sources_digest of the project's sources.

    Arguments:
      u = the project's cocoa_test_utils module.

    Returns:
      the SHA-256 digest of the CosmoLike, Cobaya, CAMB, likelihood,
      interface and data sources (str).
    """
    from .common import computation_sources_digest

    tests = Path(u.TESTS_DIR).resolve()
    return computation_sources_digest(
        cocoa_root=tests.parents[2],
        project=tests.parent.name,
    )


def _measure(
    u,  # project's model builder and native survey interface
    info,  # resolved settings for this single configuration
    like_name,  # Gaussian survey likelihood
    target,  # fixed point, also used for the untimed warm-up
    timing,  # TIMING_COUNT changing points for cost, or empty for accuracy-only reference
    precision,  # masked survey precision from the reference, or None
    threads,  # required OpenMP count, with one BLAS thread
    timed_vectors=None,  # optional list receiving each survey mean after both timers stop
):
    """Capture the target mean and optionally time the changing points."""
    ci = _interface(u)
    cluster_space = bool(getattr(u, "ACCURACY_DIAGNOSTIC_CLUSTER", False))
    allowed = getattr(u, "ACCURACY_DIAGNOSTIC_ALLOWED_LIKELIHOODS", None)
    if allowed is not None and like_name not in allowed:
        raise ValueError(f"The cost diagnostic does not support {like_name}.")
    read_vector = (ci.compute_data_vector_cluster_masked if cluster_space
                   else _masked_vector_fn(u, ci))
    with u.make_model(info) as model:
        like = model.likelihood[like_name]
        result = model.logposterior(target, cached=False)
        if not np.isfinite(result.logpost):
            raise ValueError("The target has a nonfinite posterior under these settings.")
        _check_native_threads(ci=ci, expected=threads)
        metric = np.array(
            ci.get_inv_cov_masked_cluster() if cluster_space else ci.get_inv_cov_masked()
        )
        if precision is not None:
            np.testing.assert_array_equal(metric, precision)
        vector = np.array(read_vector(), dtype=float)
        observed_residual = vector - np.asarray(
            ci.get_dv_masked_cluster() if cluster_space else ci.get_dv_masked()
        )
        np.testing.assert_allclose(
            -2.0 * result.loglike,
            observed_residual @ metric @ observed_residual,
            rtol=1e-9,
            atol=1e-9,
        )
        requested = info["theory"]["camb"]["extra_args"]
        _, transfer = model.theory["camb.transfers"].get_CAMB_transfers()
        params = transfer.Params
        readback = {
            "AccuracyBoost": params.Accuracy.AccuracyBoost,
            "k_per_logint": params.Transfer.k_per_logint,
            "effective_kmax": params.Transfer.kmax,
        }
        for key in ("AccuracyBoost", "k_per_logint"):
            if readback[key] != requested[key]:
                raise ValueError(f"CAMB did not adopt requested {key}.")
        if readback["effective_kmax"] < requested["kmax"]:
            raise ValueError("Effective CAMB kmax falls below the requested cutoff.")
        readback["requested_kmax"] = requested["kmax"]
        native_controls = (
            *u.HIGH_ACCURACY_LIKELIHOOD,
            *_local_keys(u=u),
            "lmax_nonlimber",
            "nonlimber_accuracyboost",
            "nonlimber_tolerance_gg",
            "nonlimber_tolerance_gs",
            "nonlimber_zmax",
            "nonlimber_lowrank_gg",
            "nonlimber_lowrank_rank",
            "nonlimber_lowrank_lmax",
        )
        for key in native_controls:
            if key not in info["likelihood"][like_name]:
                continue
            readback[key] = getattr(like, key)
            if readback[key] != info["likelihood"][like_name][key]:
                raise ValueError(f"Likelihood did not adopt requested {key}.")
        if not timing:
            return vector, metric, readback, [], []
        elapsed = []
        survey = []
        for index, point in enumerate(timing, start=1):
            before = like.timer.time_sum
            start = perf_counter()
            result = model.logposterior(point, cached=False)
            elapsed.append(perf_counter() - start)
            survey.append(like.timer.time_sum - before)
            if elapsed[-1] <= survey[-1]:
                raise RuntimeError(
                    f"Timing row {index}: CosmoLike component exceeds its enclosing wall time."
                )
            if not np.isfinite(result.logpost):
                raise ValueError(f"Nonfinite posterior at timing row {index}.")
            if timed_vectors is not None:
                timed_vectors.append(np.array(read_vector(), dtype=float))
        if len(timing) != like.timer.n_avg() or min(survey) <= 0:
            raise RuntimeError("The likelihood timer did not measure all changing points.")
        _check_native_threads(ci=ci, expected=threads)
    return vector, metric, readback, elapsed, survey


def _check_rank_errors(
    mpi_comm,  # communicator, or None for serial execution
    error,  # local failure text, or None when preparation succeeded
):
    """Reject rank preparation failures before any rank enters the next collective."""
    errors = [error]
    if mpi_comm is not None:
        errors = mpi_comm.allgather(error)
    failures = []
    for failure in errors:
        if failure is not None:
            failures.append(failure)
    if failures:
        raise RuntimeError("Diagnostic rank failure: " + "; ".join(failures))


def _check_root_error(
    mpi_comm,  # communicator, or None for serial execution
    error,  # root failure text, or None when the operation succeeded
):
    """Make every rank reject a failed root operation before its next collective."""
    if mpi_comm is not None:
        error = mpi_comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(error)


def _measure_cases(
    u,  # project model builder and native interface
    info,  # resolved ordinary model
    like,  # survey likelihood name
    target,  # shared warm-up and accuracy point
    timing,  # changing points in their measured order
    cases,  # ordered configuration names and numerical overrides
    threads,  # OpenMP threads per process
    precision=None,  # common masked survey precision, when already known
    mpi_comm=None,  # MPI communicator, or None for serial execution
    measure_fn=_measure,  # complete single-configuration measurement
):
    """Measure whole configurations and gather ordered results on rank zero.

    Each model retains its target warm-up and complete changing-point sequence.
    All ranks check input agreement and failures before gathering vectors and
    timing lists. Rank zero receives (measurements, precision); workers receive
    (None, None). The model context closes on the rank that built it.
    """
    rank = 0
    size = 1
    if mpi_comm is not None:
        rank = mpi_comm.Get_rank()
        size = mpi_comm.Get_size()
        signature = None
        error = None
        try:
            serialized = json.dumps({
                "info": info,
                "target": target,
                "timing": timing,
                "cases": cases,
                "threads": threads,
            }, sort_keys=True)
            encoded = serialized.encode()
            input_hash = sha256(encoded)
            signature = input_hash.hexdigest()
        except Exception as exc:
            error = f"Rank {rank} input serialization failed: {type(exc).__name__}: {exc}"
        _check_rank_errors(mpi_comm=mpi_comm, error=error)
        signatures = mpi_comm.allgather(signature)
        if 1 != len(set(signatures)):
            raise ValueError("MPI ranks loaded different model, point or timing inputs")
    local = {}
    local_metric = precision
    error = None
    try:
        with chdir(os.environ["ROOTDIR"]):
            for index, (name, changes) in enumerate(cases.items()):
                if rank != index % size:
                    continue
                trial = deepcopy(info)
                trial["likelihood"][like].update(changes.get("likelihood", {}))
                trial["theory"]["camb"]["extra_args"].update(changes.get("camb", {}))
                print(f"Rank {rank}: measuring {name}", flush=True)
                measured = measure_fn(
                    u=u,
                    info=trial,
                    like_name=like,
                    target=target,
                    timing=timing,
                    precision=local_metric,
                    threads=threads,
                )
                (
                    vector,
                    metric,
                    readback,
                    elapsed,
                    survey,
                ) = measured
                if not np.isfinite(vector).all() or not np.isfinite(metric).all():
                    raise ValueError(f"{name}: nonfinite vector or masked precision")
                if len(elapsed) != len(timing) or len(survey) != len(timing):
                    raise ValueError(f"{name}: incomplete changing-point timings")
                wall = np.asarray(elapsed, dtype=float)
                native = np.asarray(survey, dtype=float)
                if wall.shape != (len(timing),) or native.shape != (len(timing),):
                    raise ValueError(f"{name}: changing-point timings must be one-dimensional")
                if not np.isfinite(wall).all() or not np.isfinite(native).all():
                    raise ValueError(f"{name}: nonfinite changing-point timings")
                if np.any(native <= 0) or np.any(wall <= native):
                    raise ValueError(f"{name}: invalid enclosing/component timing pair")
                if local_metric is None:
                    local_metric = metric
                np.testing.assert_array_equal(metric, local_metric)
                local[name] = (vector, readback, elapsed, survey)
    except Exception as exc:
        error = f"Rank {rank}: {type(exc).__name__}: {exc}"
    if mpi_comm is None:
        if error is not None:
            raise RuntimeError(error)
        return local, local_metric
    _check_rank_errors(mpi_comm=mpi_comm, error=error)
    digest = None
    error = None
    try:
        if local_metric is not None:
            contiguous_metric = np.ascontiguousarray(local_metric)
            metric_bytes = contiguous_metric.tobytes()
            metric_hash = sha256(metric_bytes)
            digest = metric_hash.hexdigest()
            digest = (local_metric.shape, str(local_metric.dtype), digest)
    except Exception as exc:
        error = f"Rank {rank} precision digest failed: {type(exc).__name__}: {exc}"
    _check_rank_errors(mpi_comm=mpi_comm, error=error)
    gathered = mpi_comm.gather((local, digest), root=0)
    ordered = None
    error = None
    if 0 == rank:
        try:
            combined = {}
            expected_digest = None
            for measurements, metric_digest in gathered:
                if metric_digest is not None:
                    if expected_digest is None:
                        expected_digest = metric_digest
                    if expected_digest != metric_digest:
                        raise ValueError("MPI configurations have different masked precision matrices")
                for name, measured in measurements.items():
                    if name in combined:
                        raise ValueError(f"Duplicate MPI configuration {name}")
                    combined[name] = measured
            if set(combined) != set(cases):
                raise ValueError("MPI results do not contain every requested configuration")
            ordered = {}
            for name in cases:
                ordered[name] = combined[name]
        except Exception as exc:
            error = f"MPI result validation failed: {type(exc).__name__}: {exc}"
    _check_root_error(mpi_comm=mpi_comm, error=error)
    if 0 != rank:
        return None, None
    return ordered, local_metric


def plot_diagnostic(directory):
    """Redraw fixed-point residuals and observed mean costs from the saved record."""
    import matplotlib
    import matplotlib.pyplot as plt

    record = json.loads((directory / "diagnostic.json").read_text())
    unverified = record.get("reference_status") == "unverified"
    results = record["results"]
    reference_wall = results["reference"]["mean_wall_seconds"]
    reference_cosmolike = results["reference"]["mean_likelihood_seconds"]
    if not np.isfinite([reference_wall, reference_cosmolike]).all() or min(
        reference_wall, reference_cosmolike
    ) <= 0:
        raise ValueError("Reference runtimes must be finite and positive.")
    rows = np.arange(len(results))
    with matplotlib.rc_context():
        matplotlib.rcParams['mathtext.fontset'] = 'stix'
        matplotlib.rcParams['font.family'] = 'STIXGeneral'
        matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
        matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
        matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
        matplotlib.rcParams['xtick.bottom'] = True
        matplotlib.rcParams['xtick.top'] = False
        matplotlib.rcParams['ytick.right'] = False
        matplotlib.rcParams['axes.edgecolor'] = 'black'
        matplotlib.rcParams['axes.linewidth'] = '1.0'
        matplotlib.rcParams['axes.labelsize'] = 'medium'
        matplotlib.rcParams['axes.grid'] = True
        matplotlib.rcParams['grid.linewidth'] = '0.0'
        matplotlib.rcParams['grid.alpha'] = '0.18'
        matplotlib.rcParams['grid.color'] = 'lightgray'
        matplotlib.rcParams['legend.labelspacing'] = 0.77
        matplotlib.rcParams['savefig.bbox'] = 'tight'
        matplotlib.rcParams['savefig.format'] = 'pdf'
        fig, (accuracy, wall_cost, native_cost) = plt.subplots(
            1, 3, sharey=True,
            figsize=(11, max(7, 1.5 + 0.28 * len(results))),
            layout="constrained",
        )
        labels = []
        for row, (name, measurement) in enumerate(results.items()):
            labels.append(name.replace("likelihood.", "").replace("camb.", "CAMB "))
            if "ordinary" == name:
                labels[-1] = "MCMC baseline"
            distance = measurement["delta_chi2"]
            finer_distance = measurement.get("delta_chi2_finer")
            passed = not unverified and distance < record["limit"] and (
                finer_distance is None or finer_distance < record["limit"]
            )
            symbol = "o" if passed else "x"
            color = "#0072B2" if passed else "#D55E00"
            if unverified:
                symbol = "o" if distance < record["limit"] else "x"
                color = "#E69F00"
            if "reference" == name:
                labels[-1] = "reference (zero by definition)"
                symbol = "D"
                color = "0.5"
            accuracy.plot(distance, row, symbol, color=color)
            wall_change = 100 * (measurement["mean_wall_seconds"] / reference_wall - 1)
            cosmolike_change = 100 * (
                measurement["mean_likelihood_seconds"] / reference_cosmolike - 1
            )
            wall_cost.plot(wall_change, row, "o", color="#0072B2")
            native_cost.plot(cosmolike_change, row, "^", color="#E69F00")
        accuracy.axvline(record["limit"], linestyle="--", color="0.35")
        accuracy.set_xscale("symlog", linthresh=record["limit"] / 10)
        largest = max(item["delta_chi2"] for item in results.values())
        accuracy.set_xlim(left=0, right=1.5 * max(largest, record["limit"]))
        accuracy.set_xlabel(r"Prediction distance $\Delta\chi^2$")
        accuracy.set_yticks(rows, labels=labels)
        if len(rows) > 24:
            accuracy.tick_params(axis="y", labelsize=9)
        accuracy.invert_yaxis()
        wall_cost.set_title("CAMB + CosmoLike")
        native_cost.set_title("CosmoLike")
        wall_cost.set_xlabel("Change from full reference [%]")
        native_cost.set_xlabel("Change from CosmoLike reference [%]")
        for axis in (wall_cost, native_cost):
            axis.axvline(0, linestyle="--", color="0.35")
        title = (
            f"{record['point_label']} · {record['omp_threads']} OpenMP threads; "
            f"{record['blas_threads']} BLAS thread"
        )
        note = record.get("reference_note")
        if note:
            if unverified:
                title += f"\nReference: {note}; independent finer-grid convergence unverified"
            else:
                title += f"\nReference: {note}; pass requires both reference distances < {record['limit']:g}"
        fig.suptitle(title)
        fig.savefig(directory / "accuracy_cost.png", dpi=180)
        plt.close(fig)


# The receipt of a published diagnosis, next to its files.
RECEIPT_NAME = "receipt.json"


def diagnostic_receipt_parts(
    u,  # project interface; its tests folder locates Cocoa and the project
    seed,  # saved broad-point seed of the target (None: the default, 191)
    native_selection,  # the native selection table the refinement reads
    extended=True,  # the extended grid of the project's diagnose command
):
    """Return the digest of every part the published diagnosis is computed from.

    No model is built. The parts:
      store_identity     = the source files of the computation (CosmoLike,
                           Cobaya, CAMB, the likelihood, the interface and
                           the data) and the model physics (params, prior,
                           theory options; reference_store.physics_digest);
      numerical_settings = the resolved likelihood block and CAMB
                           extra_args of the example (after Cobaya's
                           update_info), the MCMC baseline of the grid;
      points             = the target and the timing points (names and
                           values; reference_store.points_digest);
      native_selection   = the bytes of the native selection table;
      grid               = the case grid (_settings), the seed, the local
                           factors of the refinement and the limit.
    Test scripts, thread counts and timings are not parts: they change no
    computed number.

    Arguments:
      u = the project's cocoa_test_utils module.
      seed = the target seed, or None for the default.
      native_selection = path of native_integration_selection.txt.
      extended = True for the extended grid (lsst_y1's diagnose).

    Returns:
      dict {part name: SHA-256 digest}.
    """
    from . import reference_store

    inputs = argparse.Namespace(
        config=None,
        point=None,
        timing_points=None,
        seed=seed,
        reference_overrides=None,
    )
    (
        info,
        like,
        target,
        timing,
        cases,
        _,
        _,
        _,
    ) = _read_inputs(u=u, args=inputs, extended=extended)
    tests = Path(u.TESTS_DIR).resolve()
    cocoa_root = tests.parents[2]
    numerical = {
        "likelihood": info["likelihood"][like],
        "camb": info["theory"]["camb"]["extra_args"],
    }
    grid = {
        "cases": cases,
        "seed": 191 if seed is None else seed,
        "extended": extended,
        "anchor_local_factor": getattr(u, "ACCURACY_DIAGNOSTIC_ANCHOR_LOCAL_FACTOR", None),
        "finer_local_factor": getattr(u, "ACCURACY_DIAGNOSTIC_FINER_LOCAL_FACTOR", None),
        "limit": float(u.CHI2_TOLERANCE),
    }
    identity = {
        "computation_sources_sha256": diagnostic_computation_identity(u=u),
        "physics_sha256": reference_store.physics_digest(info=info, cocoa_root=cocoa_root),
    }
    portable_numerical = reference_store.portable(value=numerical, cocoa_root=cocoa_root)
    portable_grid = reference_store.portable(value=grid, cocoa_root=cocoa_root)
    return {
        "store_identity": reference_store.canonical_digest(value=identity),
        "numerical_settings": reference_store.canonical_digest(value=portable_numerical),
        "points": reference_store.points_digest(points=[target, *timing]),
        "native_selection": sha256(Path(native_selection).read_bytes()).hexdigest(),
        "grid": reference_store.canonical_digest(value=portable_grid),
    }


def check_diagnostic_receipt(
    u,  # project interface
    seed,  # saved broad-point seed of the target (None: 191)
    native_selection,  # the native selection table the refinement reads
    published,  # folder of the published diagnosis
    extended=True,  # the extended grid of the project's diagnose command
):
    """Print whether the published diagnosis was computed from today's parts.

    Arguments:
      u = the project's cocoa_test_utils module.
      seed = the target seed, or None.
      native_selection = path of native_integration_selection.txt.
      published = the published folder holding receipt.json.
      extended = as in diagnostic_receipt_parts.

    Returns:
      0. The printed line is "cost receipt: match" when every part of the
      receipt equals today's, else "cost receipt: repeat: <reason>".
    """
    path = Path(published) / RECEIPT_NAME
    if not path.is_file():
        print(f"cost receipt: repeat: {path} does not exist", flush=True)
        return 0
    saved = json.loads(path.read_text())["parts"]
    today = diagnostic_receipt_parts(
        u=u,
        seed=seed,
        native_selection=native_selection,
        extended=extended,
    )
    differing = []
    for name in sorted(set(saved) | set(today)):
        if saved.get(name) != today.get(name):
            differing.append(name)
    if differing:
        print(f"cost receipt: repeat: these parts differ from {path}: "
              f"{', '.join(differing)}", flush=True)
    else:
        print("cost receipt: match", flush=True)
    return 0


# The files of a completed diagnosis that a project publishes (its
# README links them): the record, the vectors, the reference stability
# and the figure diagnose --replot draws.
PUBLISHED_FILES = (
    "diagnostic.json",
    "vectors.npz",
    "reference_stability.npz",
    "accuracy_cost.png",
)


def install_diagnostic(
    directory,  # folder of a completed diagnosis (--output or --refine-from run)
    published,  # folder of the published records
    receipt_parts=None,  # diagnostic_receipt_parts of today, or None (no receipt)
    identity=None,  # diagnostic_computation_identity of today, with receipt_parts
):
    """Copy a completed diagnosis into the project's published folder.

    A diagnosis is complete when its folder holds complete.rc with the
    status 0 (the measured and refined runs write it last) and every file
    of PUBLISHED_FILES; accuracy_cost.png comes from diagnose --replot.
    reference_stability.npz exists only after a refinement against a
    finer reference; a folder without it publishes the other files and
    removes nothing.

    With receipt_parts, the receipt (receipt.json) is written after the
    files: {"parts": receipt_parts}. The diagnosis must have been computed
    with today's sources (its record's computation_identity equals
    identity), so the receipt never names parts the files did not come
    from.

    Arguments:
      directory = the completed diagnosis folder.
      published = the published folder, for example
                  projects/<project>/tests/data_vector/figures/accuracy_diagnostic.
      receipt_parts = diagnostic_receipt_parts() of today, or None.
      identity = diagnostic_computation_identity() of today (with
                 receipt_parts).

    Returns:
      0. Each copied file prints "Installed" with "CHANGED" when its
      bytes differ from the published file, "unchanged" otherwise.

    Raises:
      FileNotFoundError when complete.rc, diagnostic.json, vectors.npz
      or accuracy_cost.png is missing; ValueError when complete.rc does
      not hold 0, or when receipt_parts is given and the diagnosis has
      another computation identity than today's.
    """
    import shutil

    directory = Path(directory)
    published = Path(published)
    marker = directory / "complete.rc"
    if not marker.is_file():
        raise FileNotFoundError(f"{directory} has no complete.rc; the diagnosis did not finish.")
    if "0" != marker.read_text().strip():
        raise ValueError(f"{marker} holds {marker.read_text().strip()!r}, not 0.")
    names = []
    for name in PUBLISHED_FILES:
        if (directory / name).is_file():
            names.append(name)
        elif "reference_stability.npz" != name:
            raise FileNotFoundError(
                f"{directory} lacks {name}; run diagnose --replot {directory} "
                "for the figure, or rerun the diagnosis.")
    if receipt_parts is not None:
        computed = json.loads((directory / "diagnostic.json").read_text())
        if computed.get("computation_identity") != identity:
            raise ValueError(
                f"{directory} was computed with other sources (its "
                "computation_identity differs from today's); rerun the "
                "diagnosis before installing it with a receipt.")
    published.mkdir(parents=True, exist_ok=True)
    for name in names:
        source = directory / name
        target = published / name
        state = "CHANGED"
        if target.is_file() and target.read_bytes() == source.read_bytes():
            state = "unchanged"
        shutil.copyfile(source, target)
        print(f"Installed {target} ({state})", flush=True)
    if receipt_parts is not None:
        receipt = published / RECEIPT_NAME
        temporary = published / (RECEIPT_NAME + ".tmp")
        temporary.write_text(json.dumps({"parts": receipt_parts}, indent=2,
                                        sort_keys=True) + "\n")
        temporary.replace(receipt)
        print(f"Installed {receipt}", flush=True)
    return 0


def _main(u, argv, *, extended=False, mpi_comm=None):
    """Run the point diagnosis, print its preflight, or redraw a measured result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Saved survey stress-point seed (default 191)")
    parser.add_argument("--config", type=Path, help="Custom single-survey CAMB input YAML")
    parser.add_argument("--point", type=Path, help="YAML mapping of all sampled parameters")
    parser.add_argument("--timing-points", type=Path, help=f"{TIMING_COUNT} row(s); header gives sampled names")
    parser.add_argument("--reference-overrides", type=Path, help="Numerical likelihood/camb YAML")
    parser.add_argument("--output", type=Path, help="New directory for the measured results")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs before model builds")
    parser.add_argument("--replot", type=Path, help="Redraw a previous result without model calls")
    parser.add_argument("--refine-from", type=Path, help="Saved timed diagnosis to rescore against finer local grids")
    parser.add_argument("--native-selection", type=Path, help="Measured native candidate selection table for refinement")
    parser.add_argument("--reference-only-local", type=float, help="Measure one high-controls local-factor reference vector without timings")
    parser.add_argument("--accuracy-only-anchor", type=Path, help="Reduced-thread local reference at the timed reference factor")
    parser.add_argument("--accuracy-only-finer", type=Path, help="Reduced-thread independent finer reference vector")
    parser.add_argument("--unverified-reference", action="store_true", help="Rescore against timed local ×4 when a finer grid is unavailable; make no pass claim")
    parser.add_argument("--mpi", action="store_true", help="Distribute complete configurations across MPI ranks; retain the sequential timing rows")
    parser.add_argument("--install", type=Path, help="Copy a completed diagnosis (after --replot) into the published folder; no model calls")
    parser.add_argument("--published", type=Path, help="Published folder for --install (default <project>/tests/data_vector/figures/accuracy_diagnostic)")
    parser.add_argument("--recompute-references", action="store_true", help="With --refine-from: measure the finer grids again and rewrite their reference-store entries")
    parser.add_argument("--check-receipt", action="store_true", help="Print whether the published receipt matches today's computation (needs --native-selection; no model calls)")
    args = parser.parse_args(argv)
    args.mpi_comm = mpi_comm
    root = mpi_comm is None or 0 == mpi_comm.Get_rank()
    if args.recompute_references and args.refine_from is None:
        parser.error("--recompute-references requires --refine-from")
    published = args.published
    if published is None:
        # the run's copy in a test run (baseline_yamls.test_output: a run
        # never installs into tests/), else the committed folder
        from .baseline_yamls import test_output

        published = Path(test_output(
            tests_dir=u.TESTS_DIR,
            relative="data_vector/figures/accuracy_diagnostic",
        ))
    if args.check_receipt:
        if args.native_selection is None or mpi_comm is not None:
            parser.error("--check-receipt needs --native-selection and one process")
        check_diagnostic_receipt(
            u=u,
            seed=args.seed,
            native_selection=args.native_selection,
            published=published,
            extended=extended,
        )
        return
    if args.replot:
        if root:
            plot_diagnostic(args.replot)
        return
    if args.install is not None:
        if mpi_comm is not None:
            parser.error("--install copies files; run it in one process")
        # with --native-selection the install also writes the receipt
        receipt_parts = None
        identity = None
        if args.native_selection is not None:
            receipt_parts = diagnostic_receipt_parts(
                u=u,
                seed=args.seed,
                native_selection=args.native_selection,
                extended=extended,
            )
            identity = diagnostic_computation_identity(u=u)
        install_diagnostic(
            directory=args.install,
            published=published,
            receipt_parts=receipt_parts,
            identity=identity,
        )
        return
    if args.published is not None:
        parser.error("--published requires --install")
    if args.reference_only_local is not None:
        if (args.refine_from is not None or args.native_selection is not None or
                args.output is None or args.unverified_reference):
            parser.error("--reference-only-local requires --output and no refinement options")
        from .refined_cost import measure_accuracy_only

        if root:
            measure_accuracy_only(u=u, args=args)
        return
    if args.refine_from is not None:
        if args.native_selection is None or args.output is None:
            parser.error("--refine-from requires --native-selection and --output")
        if (args.accuracy_only_anchor is None) != (args.accuracy_only_finer is None):
            parser.error("Supply both --accuracy-only-anchor and --accuracy-only-finer")
        if args.unverified_reference and args.accuracy_only_finer is not None:
            parser.error("An unverified reference cannot also use a finer reference file")
        from .refined_cost import refine

        refine(u=u, args=args)
        return
    if args.native_selection is not None:
        parser.error("--native-selection requires --refine-from")
    if args.accuracy_only_anchor is not None or args.accuracy_only_finer is not None:
        parser.error("Accuracy-only reference files require --refine-from")
    if args.unverified_reference:
        parser.error("--unverified-reference requires --refine-from")
    if args.output is None and not args.dry_run:
        parser.error("--output is required for a measured run")
    inputs = None
    error = None
    try:
        inputs = _read_inputs(u=u, args=args, extended=extended)
    except Exception as exc:
        error = f"Cannot prepare diagnostic inputs: {type(exc).__name__}: {exc}"
    _check_rank_errors(mpi_comm=mpi_comm, error=error)
    info, like, target, timing, cases, label, hashes, saved_score = inputs
    threads = int(u._cct.REQUIRED_OMP_THREADS)
    record = {
        "point_label": label,
        "target": target,
        "timing_points": timing,
        "input_sha256": hashes,
        "computation_identity": diagnostic_computation_identity(u=u),
        "likelihood": like,
        "ordinary_configuration": info,
        "case_overrides": cases,
        "archived_ordinary_distance": saved_score,
        "limit": float(u.CHI2_TOLERANCE),
        "omp_threads": threads,
        "blas_threads": 1,
        "results": {},
        "mpi_ranks": 1 if mpi_comm is None else mpi_comm.Get_size(),
        "timing_sequence": f"one target warmup followed by {TIMING_COUNT} changing row(s) per configuration",
    }
    if root:
        print(f"{label}; {len(cases)} builds, one target and 10 changing rows per build.")
        print(f"Execution: {record['mpi_ranks']} ranks; {threads} OpenMP threads per rank; one BLAS thread per rank.")
        print(f"Target: {json.dumps(target)}")
        print(f"Input files and SHA-256: {json.dumps(hashes, indent=2)}")
        numerical_keys = (
            *u.HIGH_ACCURACY_LIKELIHOOD,
            *_local_keys(u=u),
            "lmax_nonlimber",
            "nonlimber_accuracyboost",
            "nonlimber_tolerance_gg",
            "nonlimber_tolerance_gs",
            "nonlimber_zmax",
            "nonlimber_lowrank_gg",
            "nonlimber_lowrank_rank",
            "nonlimber_lowrank_lmax",
            "data_file",
            "IA_model",
        )
        ordinary = info["likelihood"][like]
        print("MCMC baseline CosmoLike controls:", {k: ordinary[k] for k in numerical_keys if k in ordinary})
        print(f"MCMC baseline CAMB arguments: {json.dumps(info['theory']['camb']['extra_args'])}")
        for name, changes in cases.items():
            label = "MCMC baseline" if "ordinary" == name else name
            print(f"  {label}: {changes}")
    if args.dry_run:
        return

    output = args.output.resolve()
    error = None
    if root:
        try:
            output.mkdir(parents=True, exist_ok=False)
        except Exception as exc:
            error = f"Cannot create diagnostic output {output}: {type(exc).__name__}: {exc}"
    _check_root_error(mpi_comm=mpi_comm, error=error)
    error = None
    try:
        configure_nmodels_threads(u=u)
    except Exception as exc:
        error = f"Cannot configure diagnostic threads: {type(exc).__name__}: {exc}"
    _check_rank_errors(mpi_comm=mpi_comm, error=error)
    execution_cases = {"reference": cases["reference"]}
    for name, changes in cases.items():
        if "reference" != name:
            execution_cases[name] = changes
    measurements, precision = _measure_cases(
        u=u,
        info=info,
        like=like,
        target=target,
        timing=timing,
        cases=execution_cases,
        threads=threads,
        mpi_comm=mpi_comm,
    )
    if not root:
        return
    vectors = {}
    reference = measurements["reference"][0]
    for name in cases:
        vector, readback, elapsed, survey = measurements[name]
        vectors[name] = vector
        residual = vector - reference
        distance = float(residual @ precision @ residual)
        if not np.isfinite(distance) or distance < 0:
            raise ValueError(f"{name}: invalid prediction distance {distance}.")
        record["results"][name] = {
            "delta_chi2": distance,
            "actual_controls": readback,
            "wall_seconds": elapsed,
            "likelihood_seconds": survey,
            "mean_wall_seconds": float(np.mean(elapsed)),
            "mean_likelihood_seconds": float(np.mean(survey)),
        }
        print(
            f"{name}: delta chi2 = {distance:.6g}; "
            f"CAMB + CosmoLike {np.mean(elapsed):.4g} s, "
            f"CosmoLike {np.mean(survey):.4g} s",
            flush=True,
        )
    if saved_score is not None:
        np.testing.assert_allclose(
            record["results"]["ordinary"]["delta_chi2"], saved_score, rtol=1e-8, atol=1e-12,
        )
    # Order the figure by input control; ranking compares the qualified trials
    # and omits the reference, whose residual vanishes by construction.
    results = {name: record["results"][name] for name in cases}
    record["results"] = results
    passed = [name for name in results if name != "reference" and
              results[name]["delta_chi2"] < record["limit"]]
    record["qualified_by_wall_time"] = sorted(passed, key=lambda n: results[n]["mean_wall_seconds"])
    record["qualified_by_likelihood_time"] = sorted(
        passed, key=lambda n: results[n]["mean_likelihood_seconds"],
    )
    temporary_vectors = output / "vectors.partial.npz"
    np.savez_compressed(
        temporary_vectors,
        names=list(cases),
        vectors=np.vstack([vectors[name] for name in cases]),
        precision=precision,
    )
    temporary_vectors.replace(output / "vectors.npz")
    temporary_record = output / "diagnostic.partial.json"
    temporary_record.write_text(json.dumps(record, indent=2) + "\n")
    temporary_record.replace(output / "diagnostic.json")
    plot_diagnostic(output)
    (output / "complete.rc").write_text("0\n")
    if passed:
        print("Fastest qualifying model:", record["qualified_by_wall_time"][0])
    else:
        print("No tested candidate meets the target.")


def main(u, argv, *, extended=False):
    """Select serial or MPI execution and terminate peer ranks on an uncaught failure."""
    mpi_comm = None
    if "--mpi" in argv:
        from mpi4py import MPI

        mpi_comm = MPI.COMM_WORLD
    try:
        if mpi_comm is not None:
            if "1" != os.environ.get("COBAYA_NOMPI"):
                raise RuntimeError("Set COBAYA_NOMPI=1 before importing Cobaya for a diagnostic MPI run")
        else:
            for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
                if 1 < int(os.environ.get(key, "1")):
                    raise RuntimeError("Multiple processes require diagnose --mpi to avoid concurrent output")
        _main(u=u, argv=argv, extended=extended, mpi_comm=mpi_comm)
    except Exception as exc:
        if mpi_comm is not None:
            print(f"Rank {mpi_comm.Get_rank()}: diagnostic failed: {type(exc).__name__}: {exc}", flush=True)
            mpi_comm.Abort(1)
        raise
