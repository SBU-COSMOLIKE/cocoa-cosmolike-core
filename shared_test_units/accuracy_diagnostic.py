"""Measure numerical settings at a fixed survey point against a common reference."""
import argparse
from contextlib import chdir
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .common import HIGH_ACCURACY_CAMB_EXTRA_ARGS
from .freeze import configure_nmodels_threads
from .projection_suites import _check_native_threads, _interface, _masked_vector_fn
from .suites import nmodels_current_info, nmodels_draw, nmodels_focused_points


LOCAL = ("integration_accuracy_ss", "integration_accuracy_gs", "integration_accuracy_gg")
CAMB = ("AccuracyBoost", "k_per_logint", "kmax")


def _validate_points(
    info,  # resolved model and current scientific priors
    like,  # the single Gaussian survey likelihood
    target,  # full sampled coordinates at the suspected failure
    timing,  # ten full, changing points for timing
):
    """Check explicit coordinates, coupled priors and distinct nuisance/cosmology inputs."""
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    prior = Prior(Parameterization(info["params"]), info_prior=info.get("prior"))
    names = set(prior.params)
    if len(timing) != 10:
        raise ValueError("Supply exactly ten timing rows.")
    rows = [target, *timing]
    for index, point in enumerate(rows):
        if set(point) != names:
            raise ValueError(f"Row {index} has different sampled names: {set(point) ^ names}")
        values = np.array([point[name] for name in prior.params], dtype=float)
        if not np.isfinite(values).all() or not np.isfinite(prior.logps(x=values)).all():
            raise ValueError(f"Row {index} is outside the supplied model's prior.")
    nuisance = names.intersection(info["likelihood"][like]["params"])
    for label, group in (("nuisance", nuisance), ("cosmology", names - nuisance)):
        if not group or len({tuple(point[k] for k in sorted(group)) for point in rows}) != 11:
            raise ValueError(f"Target and timing rows must have distinct {label} coordinates.")


def _settings(
    u,  # project's pushed native accuracy controls
    info,  # resolved ordinary model (never mutated)
    like,  # component name of the survey
    overrides,  # optional numerical reference overrides by component
    extended=False,  # include higher global levels and combined native settings
):
    """Return baseline and candidate settings with their common refined reference."""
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
            allowed.update(LOCAL)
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
            keys = list(LOCAL) + [key for key in keys if key not in LOCAL]
        for key in keys:
            base = normal[group][key]
            stop = options.get(key, base)
            if key in LOCAL:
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
            for key, factor in zip(LOCAL, (ss, 2, 2), strict=True):
                changes[key] = factor * normal["likelihood"][key]
            candidates[f"local factors ×({ss},2,2)"] = {"likelihood": changes}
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
        broad_path = tests / u.NMODELS_POINT_TABLES[example][0]
        with np.load(broad_path, allow_pickle=False) as saved:
            seeds = list(saved["seeds"])
        if seed not in seeds:
            raise ValueError(f"Unknown saved broad-point seed {seed}.")
        index = seeds.index(seed)
        broad, _ = nmodels_draw(u=u, example=example)
        target = broad[index]
        focused, _ = nmodels_focused_points(u=u, example=example)
        timing = focused[:10]
        scores = tests / case["nmodels_broad_scores"]
        expected_score = float(np.loadtxt(scores)[index, 2])
        sources = [source, broad_path, tests / u.NMODELS_FOCUSED_POINT_TABLES[example][0], scores]
        label = f"{dict(u.NMODELS_EXAMPLES)[example]}, seed {seed}"
    info["likelihood"][like]["print_datavector"] = False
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
    hashes = {str(p.resolve()): sha256(p.read_bytes()).hexdigest() for p in sources}
    return info, like, target, timing, cases, label, hashes, expected_score


def _measure(
    u,  # project's model builder and native survey interface
    info,  # resolved settings for this single configuration
    like_name,  # Gaussian survey likelihood
    target,  # fixed point, also used for the untimed warm-up
    timing,  # ten changing points for cost, or empty for accuracy-only reference
    precision,  # masked survey precision from the reference, or None
    threads,  # required OpenMP count, with one BLAS thread
    timed_vectors=None,  # optional list receiving each survey mean after both timers stop
):
    """Capture the target mean and optionally time ten changing points."""
    ci = _interface(u)
    read_vector = _masked_vector_fn(u, ci)
    with u.make_model(info) as model:
        like = model.likelihood[like_name]
        result = model.logposterior(target, cached=False)
        if not np.isfinite(result.logpost):
            raise ValueError("The target has a nonfinite posterior under these settings.")
        _check_native_threads(ci=ci, expected=threads)
        metric = np.array(ci.get_inv_cov_masked())
        if precision is not None:
            np.testing.assert_array_equal(metric, precision)
        vector = np.array(read_vector(), dtype=float)
        observed_residual = vector - np.asarray(ci.get_dv_masked())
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
            *LOCAL,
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


def main(u, argv, *, extended=False):
    """Run the point diagnosis, print its preflight, or redraw a measured result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Saved survey stress-point seed (default 191)")
    parser.add_argument("--config", type=Path, help="Custom single-survey CAMB input YAML")
    parser.add_argument("--point", type=Path, help="YAML mapping of all sampled parameters")
    parser.add_argument("--timing-points", type=Path, help="Ten rows; header gives sampled names")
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
    args = parser.parse_args(argv)
    if args.replot:
        plot_diagnostic(args.replot)
        return
    if args.reference_only_local is not None:
        if (args.refine_from is not None or args.native_selection is not None or
                args.output is None or args.unverified_reference):
            parser.error("--reference-only-local requires --output and no refinement options")
        from .refined_cost import measure_accuracy_only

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
    inputs = _read_inputs(u=u, args=args, extended=extended)
    info, like, target, timing, cases, label, hashes, saved_score = inputs
    threads = int(u._cct.REQUIRED_OMP_THREADS)
    record = {
        "point_label": label,
        "target": target,
        "timing_points": timing,
        "input_sha256": hashes,
        "likelihood": like,
        "ordinary_configuration": info,
        "case_overrides": cases,
        "archived_ordinary_distance": saved_score,
        "limit": float(u.CHI2_TOLERANCE),
        "omp_threads": threads,
        "blas_threads": 1,
        "results": {},
    }
    print(f"{label}; {len(cases)} builds, one target and 10 changing rows per build.")
    print(f"Target: {json.dumps(target)}")
    print(f"Input files and SHA-256: {json.dumps(hashes, indent=2)}")
    numerical_keys = (
        *u.HIGH_ACCURACY_LIKELIHOOD,
        *LOCAL,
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
    output.mkdir(parents=True, exist_ok=False)
    configure_nmodels_threads(u=u)
    vectors = {}
    precision = None
    # The first target vector defines the common reference, also at custom physics.
    order = ["reference"] + [name for name in cases if name != "reference"]
    with chdir(os.environ["ROOTDIR"]):
        for name in order:
            trial = deepcopy(info)
            changes = cases[name]
            trial["likelihood"][like].update(changes.get("likelihood", {}))
            trial["theory"]["camb"]["extra_args"].update(changes.get("camb", {}))
            label = "MCMC baseline" if "ordinary" == name else name
            print(f"Measuring {label} ...", flush=True)
            vector, precision, readback, elapsed, survey = _measure(
                u=u,
                info=trial,
                like_name=like,
                target=target,
                timing=timing,
                precision=precision,
                threads=threads,
            )
            vectors[name] = vector
            residual = vector - vectors["reference"]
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
                f"{label}: delta chi2 = {distance:.6g}; "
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
    np.savez_compressed(
        output / "vectors.npz",
        names=list(cases),
        vectors=np.vstack([vectors[name] for name in cases]),
        precision=precision,
    )
    (output / "diagnostic.json").write_text(json.dumps(record, indent=2) + "\n")
    plot_diagnostic(output)
    if passed:
        print("Fastest qualifying model:", record["qualified_by_wall_time"][0])
    else:
        print("No tested candidate meets the target.")
