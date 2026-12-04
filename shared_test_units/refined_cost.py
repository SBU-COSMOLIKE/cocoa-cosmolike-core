"""Rescore a timed broad-tail diagnosis against finer native quadrature.

Retain saved target vectors and their timings. Measure a high-controls
local-grid reference, an independently finer validation grid, and any missing
native-selected cases at the same target and ten timing points.
"""

import argparse
from contextlib import chdir
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path

import numpy as np

from .accuracy_diagnostic import _measure, _read_inputs, plot_diagnostic
from .freeze import configure_nmodels_threads


LOCAL = ("integration_accuracy_ss", "integration_accuracy_gs", "integration_accuracy_gg")


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _result(
    vector,  # target theory vector from one measured configuration
    metric,  # masked survey precision matrix
    reference,  # target vector from the chosen high-controls reference
    readback,  # actual numerical controls adopted by the model
    elapsed,  # ten enclosing CAMB plus CosmoLike wall times
    survey,  # ten CosmoLike component times from the same evaluations
):
    """Score one target and retain its ten exclusive timing pairs."""
    residual = vector - reference
    distance = float(residual @ metric @ residual)
    if not np.isfinite(distance) or distance < 0:
        raise ValueError(f"Invalid prediction distance {distance}")
    wall = np.asarray(elapsed, dtype=float)
    native = np.asarray(survey, dtype=float)
    if wall.shape != (10,) or native.shape != (10,) or not np.all(wall > native):
        raise ValueError("The ten enclosing wall times must exceed native component times")
    return {
        "delta_chi2": distance,
        "actual_controls": readback,
        "wall_seconds": wall.tolist(),
        "likelihood_seconds": native.tolist(),
        "mean_wall_seconds": float(wall.mean()),
        "mean_likelihood_seconds": float(native.mean()),
    }


def refine(
    u,  # project interface that builds the native survey model
    args,  # parsed CLI inputs, including --seed and --refine-from
):
    """Verify and rescore a saved diagnosis; resume verified reference measurements."""
    old_dir = args.refine_from.resolve()
    out = args.output.resolve()
    if old_dir == out or old_dir in out.parents:
        raise ValueError("The refined output must be separate from the original diagnosis")
    old_path = old_dir / "diagnostic.json"
    vectors_path = old_dir / "vectors.npz"
    old = json.loads(old_path.read_text())
    if old["limit"] != float(u.CHI2_TOLERANCE):
        raise ValueError("Saved tolerance differs from the current project tolerance")
    with np.load(vectors_path, allow_pickle=False) as saved:
        names = saved["names"].tolist()
        vectors = {name: value.copy() for name, value in zip(names, saved["vectors"], strict=True)}
        metric = saved["precision"].copy()
    if names != list(old["results"]) or names != list(old["case_overrides"]):
        raise ValueError("Saved vector, result, and case orders differ")
    input_args = argparse.Namespace(
        config=args.config,
        point=args.point,
        timing_points=args.timing_points,
        seed=args.seed,
        reference_overrides=args.reference_overrides,
    )
    info, like, target, timing, cases, label, hashes, saved_score = _read_inputs(
        u=u, args=input_args, extended=True,
    )
    if (hashes != old["input_sha256"] or target != old["target"] or
            timing != old["timing_points"] or cases != old["case_overrides"] or
            label != old["point_label"] or like != old["likelihood"]):
        raise ValueError("Saved diagnostic inputs no longer match current source")
    if saved_score != old["archived_ordinary_distance"]:
        raise ValueError("Archived ordinary score changed")
    native_table = args.native_selection.resolve()
    native = np.loadtxt(native_table)
    if native.shape != (17, 19) or not np.isfinite(native).all():
        raise ValueError("Expected 17 native candidates and six families")
    if not np.all(np.isin(native[:, -2:], [0, 1])) or np.any(native[:, -1] > native[:, -2]):
        raise ValueError("Native selected and passing flags are inconsistent")
    chosen = np.flatnonzero(native[:, -1] == 1)
    if len(chosen) > 1:
        raise ValueError("Multiple native settings selected")
    if len(chosen) == 1:
        row = native[chosen[0]]
        choice_kind = "accepted_native_tail_choice"
    else:
        # An unresolved survey still gets its best measured high-grid case.
        row = native[np.argmin(native[:, 4:10].max(axis=1))]
        choice_kind = "best_accuracy_without_native_acceptance"
    if args.config is not None:
        choice_kind = f"project_scan_{choice_kind}_retested_at_custom_point"
    level = int(row[0])
    factors = tuple(float(value) for value in row[1:4])
    native_changes = {"likelihood": {"integration_accuracy": level}}
    native_changes["likelihood"].update(dict(zip(LOCAL, factors, strict=True)))
    normal_likelihood = info["likelihood"][like]
    def effective_native(changes):
        settings = changes.get("likelihood", {})
        if changes.get("camb") or set(settings) - {"integration_accuracy", *LOCAL}:
            return None
        return tuple(settings.get(key, normal_likelihood[key])
                     for key in ("integration_accuracy", *LOCAL))
    # Reuse a saved target vector when its effective controls are identical.
    native_existing = next(
        (name for name, changes in cases.items()
         if name != "reference" and
         effective_native(changes) == effective_native(native_changes)), None,
    )
    high = deepcopy(cases["reference"])
    if abs(int(high["likelihood"]["integration_accuracy"])) < 7:
        raise ValueError("Refined cost reference requires |native integration level| ≥ 7")
    base_local = max(
        float(high["likelihood"].get(key, normal_likelihood[key])) for key in LOCAL
    )
    first_factor = max(4.0, 2.0 * base_local)
    second_factor = 2.0 * first_factor
    third_factor = 2.0 * second_factor
    def high_local(factor):
        change = deepcopy(high)
        change["likelihood"].update({key: float(factor) for key in LOCAL})
        return change
    full_native = high_local(first_factor)
    full_native["likelihood"].update(native_changes["likelihood"])
    print(json.dumps({
        "point": label, "native_setting": [level, *factors],
        "native_choice_kind": choice_kind, "existing_case": native_existing,
        "reference_start": high_local(first_factor),
        "reference_stability_check": high_local(second_factor),
        "full_native_case": full_native,
    }, indent=2), flush=True)
    if args.dry_run:
        return

    out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / "measurements"
    cache_dir.mkdir(exist_ok=True)
    fingerprint = {
        "input_sha256": hashes,
        "original_record_sha256": _digest(old_path),
        "original_vectors_sha256": _digest(vectors_path),
        "native_selection_sha256": _digest(native_table),
    }
    configure_nmodels_threads(u=u)
    threads = int(u._cct.REQUIRED_OMP_THREADS)
    if threads != 4 or old["omp_threads"] != 4 or old["blas_threads"] != 1:
        raise ValueError("Require four OpenMP and one BLAS thread")

    def measure(
        key,  # cache name for this exact numerical configuration
        changes,  # likelihood and CAMB overrides applied to the saved base model
    ):
        data = cache_dir / f"{key}.npz"
        meta = cache_dir / f"{key}.json"
        if data.exists() or meta.exists():
            if not (data.is_file() and meta.is_file()):
                raise ValueError(f"Incomplete cached measurement {key}")
            saved_meta = json.loads(meta.read_text())
            if saved_meta["fingerprint"] != fingerprint or saved_meta["changes"] != changes:
                raise ValueError(f"Cached measurement {key} has different inputs")
            with np.load(data, allow_pickle=False) as z:
                vector = z["vector"].copy()
            return vector, saved_meta["readback"], saved_meta["wall"], saved_meta["native"]
        trial = deepcopy(info)
        trial["likelihood"][like].update(changes.get("likelihood", {}))
        trial["theory"]["camb"]["extra_args"].update(changes.get("camb", {}))
        print(f"Measuring {key}: {changes}", flush=True)
        with chdir(os.environ["ROOTDIR"]):
            vector, actual_metric, readback, wall, native_time = _measure(
                u=u, info=trial, like_name=like, target=target, timing=timing,
                precision=metric, threads=threads,
            )
        np.testing.assert_array_equal(actual_metric, metric)
        if not np.all(np.asarray(wall) > np.asarray(native_time)):
            raise ValueError(f"{key}: native component time exceeds enclosing wall time")
        np.savez_compressed(data, vector=vector)
        meta.write_text(json.dumps({
            "fingerprint": fingerprint, "changes": changes,
            "readback": readback, "wall": wall, "native": native_time,
        }, indent=2) + "\n")
        return vector, readback, wall, native_time

    first_reference = measure(
        f"reference_local{first_factor:g}", high_local(first_factor)
    )
    second_reference = measure(
        f"reference_local{second_factor:g}", high_local(second_factor)
    )
    def distance(
        a,  # first masked target theory vector
        b,  # second masked target theory vector in the same data convention
    ):
        residual = a - b
        value = float(residual @ metric @ residual)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Invalid reference or candidate distance {value}")
        return value
    first_drift = distance(first_reference[0], second_reference[0])
    if first_drift < old["limit"]:
        factor = first_factor
        reference = first_reference
        finer = second_reference
        drift = first_drift
    else:
        third_reference = measure(
            f"reference_local{third_factor:g}", high_local(third_factor)
        )
        second_drift = distance(second_reference[0], third_reference[0])
        if second_drift >= old["limit"]:
            raise RuntimeError(
                "Broad-tail reference did not stabilize: "
                f"local {first_factor:g}→{second_factor:g} {first_drift:g}, "
                f"{second_factor:g}→{third_factor:g} {second_drift:g}"
            )
        factor = second_factor
        reference = second_reference
        finer = third_reference
        drift = second_drift
    finer_factor = 2.0 * factor
    print(f"Reference local×{factor:g} stability Δχ²={drift:.6g}", flush=True)

    if native_existing is None:
        native_raw = measure("native_scan_setting", native_changes)
    else:
        native_raw = None
    full_native_result = measure("native_scan_with_high_controls", full_native)

    previous = "high controls, local ×1"
    setting_label = f"L{level}({factors[0]:g},{factors[1]:g},{factors[2]:g})"
    raw_name = f"native {setting_label}"
    high_name = f"native {setting_label} + raised other controls"
    new_cases = {}
    new_vectors = {}
    old_results = old["results"]
    new_results = {}
    for name in names:
        if name == "reference":
            continue
        new_cases[name] = cases[name]
        new_vectors[name] = vectors[name]
        old_measurement = old_results[name]
        new_results[name] = _result(
            vectors[name], metric, reference[0],
            old_measurement["actual_controls"],
            old_measurement["wall_seconds"], old_measurement["likelihood_seconds"],
        )
    new_cases[previous] = cases["reference"]
    new_vectors[previous] = vectors["reference"]
    prior = old_results["reference"]
    new_results[previous] = _result(
        vectors["reference"], metric, reference[0],
        prior["actual_controls"], prior["wall_seconds"], prior["likelihood_seconds"],
    )
    if native_raw is not None:
        new_cases[raw_name] = native_changes
        new_vectors[raw_name] = native_raw[0]
        new_results[raw_name] = _result(native_raw[0], metric, reference[0], *native_raw[1:])
    new_cases[high_name] = full_native
    new_vectors[high_name] = full_native_result[0]
    new_results[high_name] = _result(
        full_native_result[0], metric, reference[0], *full_native_result[1:],
    )
    new_cases["reference"] = high_local(factor)
    new_vectors["reference"] = reference[0]
    new_results["reference"] = _result(
        reference[0], metric, reference[0], *reference[1:],
    )
    for name, vector in new_vectors.items():
        new_results[name]["delta_chi2_finer"] = distance(vector, finer[0])
    record = deepcopy(old)
    record["case_overrides"] = new_cases
    record["results"] = new_results
    record["archived_ordinary_distance_original_reference"] = record.pop("archived_ordinary_distance")
    record["reference_note"] = (
        f"high controls, level {high['likelihood']['integration_accuracy']:g}, "
        f"local ×{factor:g}; finer local ×{finer_factor:g} check"
    )
    record["reference_refinement"] = {
        "first_local_factor": first_factor,
        "second_local_factor": second_factor,
        "local_factor": factor,
        "finer_local_factor": finer_factor,
        "delta_chi2": drift,
        "first_to_second_delta_chi2": first_drift,
        "finer_readback": finer[1],
        "node_count_per_rule": ceil(8192 * factor),
        "finer_node_count_per_rule": ceil(8192 * finer_factor),
    }
    record["native_scan_choice"] = {
        "kind": choice_kind, "setting": [level, *factors],
        "case_name": native_existing or raw_name,
        "high_controls_case_name": high_name,
    }
    record["reprocessing_sha256"] = fingerprint
    passed = [name for name, result in new_results.items()
              if name != "reference" and result["delta_chi2"] < record["limit"]
              and result["delta_chi2_finer"] < record["limit"]]
    record["discordant_reference_verdicts"] = [
        name for name, result in new_results.items() if name != "reference" and
        ((result["delta_chi2"] < record["limit"]) !=
         (result["delta_chi2_finer"] < record["limit"]))
    ]
    record["qualified_by_wall_time"] = sorted(
        passed, key=lambda name: new_results[name]["mean_wall_seconds"]
    )
    record["qualified_by_likelihood_time"] = sorted(
        passed, key=lambda name: new_results[name]["mean_likelihood_seconds"]
    )
    np.savez_compressed(
        out / "vectors.npz", names=list(new_cases),
        vectors=np.vstack([new_vectors[name] for name in new_cases]),
        precision=metric,
    )
    np.savez_compressed(out / "reference_stability.npz", finer_vector=finer[0])
    (out / "diagnostic.json").write_text(json.dumps(record, indent=2) + "\n")
    plot_diagnostic(out)
    (out / "complete.rc").write_text("0\n")
    print(f"Finished reference local×{factor:g}, drift={drift:.6g}, "
          f"native case={native_existing or raw_name}, "
          f"distances=({new_results[native_existing or raw_name]['delta_chi2']:.6g}, "
          f"{new_results[native_existing or raw_name]['delta_chi2_finer']:.6g}), "
          f"discordant={record['discordant_reference_verdicts']}", flush=True)
