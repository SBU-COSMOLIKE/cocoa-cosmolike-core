"""Compare a run's copied records with the checkout at its start and today.

Before that comparison, check_run_complete refuses a run that stopped early or
holds a failed step that the caller did not name with --accept-failed. The
publishers survey_driver.publish and fisher_region.py publish_run call it
directly. The command line, from Cocoa/:

    python external_modules/code/cosmolike_core/shared_test_units/publication_guard.py \\
        ACTION PROJECT RUN [--accept-failed STEP ...]

ACTION is snapshot, broad-warnings (run_end_to_end.sh), check or
publish-yamls (publish_run.sh of lsst_y1, roman_real and des_y3); see main().
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile


SNAPSHOT = "publication_start.json"
REFERENCE_STORE = ("tests", "data_vector", "references")
# An MPI rank checkpoint: the whole file name ends in _rank, then digits,
# then .npz (fkem_rank0.npz, svd16_cap600_rank12.npz). Published records
# such as bias_ranks.npz and high_rank_spot.npz do not match.
_RANK_CHECKPOINT = re.compile(r".*_rank\d+\.npz")


def _required_stages(scripts, with_fisher):
    """Return the stage numbers that the run scripts of a project start.

    Each line "begin_stage N" or "if begin_stage N" adds N. The scripts read
    are run_end_to_end.sh, run_numerical_accuracy.sh, run_frozen_regression.sh
    and run_hybrid_emulator.sh, and run_fom_convergence.sh (stage 8) only when
    with_fisher is true.

    Arguments:
      scripts     = the project's tests/data_vector/ folder.
      with_fisher = True when the run computed the Fisher stages.

    Raises:
      ValueError when a script is missing or is a link.
    """
    names = (
        "run_end_to_end.sh", "run_numerical_accuracy.sh",
        "run_frozen_regression.sh", "run_hybrid_emulator.sh",
    ) + (("run_fom_convergence.sh",) if with_fisher else ())
    stages = set()
    for name in names:
        path = scripts / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing regular run script: {path}")
        for line in path.read_text().splitlines():
            match = re.match(r"^(?:if\s+)?begin_stage\s+(\d+)\b", line.strip())
            if match:
                stages.add(int(match.group(1)))
    return stages


def _required_tail_steps(scripts, with_fisher):
    """Return the step names of the last stages, which a finished run records.

    The names come from the "run_step NAME" lines of run_hybrid_emulator.sh
    (stage 7) and, when with_fisher is true, of run_fom_convergence.sh
    (stage 8). The steps of the other stages are not listed: some run only
    under a condition, and some are newer than runs that finished. Their stage
    numbers are still required (_required_stages).

    Inside a loop that opens with a line "for VAR in WORDS; do" and closes with
    "done", the name is expanded once per word: $VAR, ${VAR}, ${VAR:?...} and
    ${VAR:-...} become the word.

    Arguments:
      scripts     = the project's tests/data_vector/ folder.
      with_fisher = True when the run computed the Fisher stages.

    Raises:
      ValueError when a script is missing or is a link, when a loop has no
      words, or when a name still holds a $ after the expansion.
    """
    names = ("run_hybrid_emulator.sh",) + (
        ("run_fom_convergence.sh",) if with_fisher else ()
    )
    steps = set()
    variable = re.compile(
        r"\$\{([A-Za-z_]\w*)(?::[?-][^}]*)?\}|\$([A-Za-z_]\w*)"
    )
    for name in names:
        path = scripts / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing regular run script: {path}")
        loops = []
        for line in path.read_text().splitlines():
            stripped = line.strip()
            match = re.match(r"for\s+([A-Za-z_]\w*)\s+in\s+(.+?)\s*;\s*do\b", stripped)
            if match:
                words = match.group(2).split()
                if not words:
                    raise ValueError(f"{path}: empty loop for {match.group(1)}")
                loops.append((match.group(1), words))
                continue
            if re.match(r"done\b", stripped):
                if loops:
                    loops.pop()
                continue
            match = re.match(r"run_step\s+([^\s]+)", stripped)
            if not match:
                continue
            token = match.group(1).strip("\"'")
            environments = [{}]
            for var, words in loops:
                environments = [
                    {**env, var: word} for env in environments for word in words
                ]
            for env in environments:
                step = variable.sub(
                    lambda found: env.get(found.group(1) or found.group(2), found.group(0)),
                    token,
                )
                if "$" in step:
                    raise ValueError(f"{path}: unresolved step name {step}")
                steps.add(step)
    return steps


def _regular_input(path):
    """Raise ValueError unless path is a regular file and not a link."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing regular run input: {path}")


def _highlight_yellow(message):
    """Color a warning on a terminal without changing redirected logs."""
    if sys.stderr.isatty() and not os.getenv("NO_COLOR") and os.getenv("TERM") != "dumb":
        return f"\033[33m{message}\033[0m"
    return message


def _warning_kind(step):
    """Return the broad-warning kind of a step name.

    The kinds, their writers and the rows an entry may name (zero-based):
    - projections_<probe> -> "projection" and accuracy_<probe> ->
      "accuracy" (survey_driver.py): rows 25 to 49;
    - w0wa_native_post -> "native_post" (survey_points_and_blocks.py):
      rows 25 to 49;
    - nonlimber_boost_broad -> "nonlimber_boost" (BoostScan in
      nonlimber_scans.py): rows 0 to 49, probe 3x2pt;
    - w0wa_cosmolike_post_shear and w0wa_cosmolike_post_3x2pt ->
      "w0wa_cosmolike_post" (w0wa_scoring.py): rows 0 to 24, the probe of
      the step name.

    Raises:
      ValueError for any other step name.
    """
    if step.startswith("projections_") and len(step) > len("projections_"):
        return "projection"
    if step.startswith("accuracy_") and len(step) > len("accuracy_"):
        return "accuracy"
    if step == "w0wa_native_post":
        return "native_post"
    if step == "nonlimber_boost_broad":
        return "nonlimber_boost"
    if step in ("w0wa_cosmolike_post_shear", "w0wa_cosmolike_post_3x2pt"):
        return "w0wa_cosmolike_post"
    raise ValueError(f"Unknown broad-warning step {step!r}")


def _warning_entry(entry, path):
    """Validate one entry of a broad-warning file; store delta_chi2 as a float.

    An entry is {"probe", "reason", "row", "delta_chi2"} with an optional
    "control". row is a plain int in the row range of the step's kind
    (_warning_kind), and delta_chi2 is finite and nonnegative.

    Raises:
      ValueError naming path for a missing, extra or invalid field.
    """
    if not isinstance(entry, dict) or not {"probe", "reason", "row", "delta_chi2"} <= entry.keys():
        raise ValueError(f"{path}: invalid broad-warning entry")
    if set(entry) - {"probe", "reason", "row", "delta_chi2", "control"}:
        raise ValueError(f"{path}: unexpected broad-warning entry field")
    for key in ("probe", "reason"):
        if not isinstance(entry[key], str) or not entry[key].strip():
            raise ValueError(f"{path}: invalid broad-warning {key}")
    if "control" in entry and (not isinstance(entry["control"], str)
                                or not entry["control"].strip()):
        raise ValueError(f"{path}: invalid broad-warning control")
    row = entry["row"]
    # rows count from 0: the survey kinds name the broad half (25 to 49) of
    # 50 rows, the boost scan its 50 broad points, the w0wa scan its 25
    kind = _warning_kind(path.stem)
    first, last = ((0, 50) if kind == "nonlimber_boost" else
                   (0, 25) if kind == "w0wa_cosmolike_post" else (25, 50))
    if type(row) is not int or not first <= row < last:
        raise ValueError(f"{path}: invalid broad-warning row {row!r}")
    value = entry["delta_chi2"]
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{path}: invalid broad-warning delta_chi2 {value!r}")
    entry["delta_chi2"] = float(value)


def _warning_record(path):
    """Read and validate one file of broad_warnings/.

    The file is a regular JSON file named <step>.json with exactly the keys
    step, kind and entries. kind must be the kind of step (_warning_kind),
    entries a nonempty list of valid, distinct entries (_warning_entry), and
    the probe of every entry must match the step: the suffix of
    projections_<probe>, accuracy_<probe> and w0wa_cosmolike_post_<probe>,
    3x2pt for nonlimber_boost_broad, any probe for w0wa_native_post.

    Returns:
      the record dict.

    Raises:
      ValueError naming path for a link, a file that is not JSON, or an
      invalid field.
    """
    if path.is_symlink() or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Not a regular broad-warning file: {path}")
    if path.suffix != ".json":
        raise ValueError(f"Not a broad-warning JSON file: {path}")
    try:
        record = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Malformed broad-warning JSON: {path}") from error
    if not isinstance(record, dict) or set(record) != {"step", "kind", "entries"}:
        raise ValueError(f"{path}: invalid broad-warning schema")
    step = record["step"]
    if (not isinstance(step, str) or step != path.stem
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", step)):
        raise ValueError(f"{path}: broad-warning step does not match filename")
    if record["kind"] != _warning_kind(step):
        raise ValueError(f"{path}: broad-warning kind does not match step")
    entries = record["entries"]
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: broad-warning entries must be nonempty")
    seen = set()
    for entry in entries:
        _warning_entry(entry, path)
        probe = ("3x2pt" if record["kind"] == "nonlimber_boost" else
                 step[len("w0wa_cosmolike_post_"):]
                 if record["kind"] == "w0wa_cosmolike_post" else
                 None if record["kind"] == "native_post"
                 else step.split("_", 1)[1])
        if probe is not None and entry["probe"] != probe:
            raise ValueError(f"{path}: broad-warning probe does not match step")
        key = (entry["probe"], entry["reason"], entry["row"],
               entry.get("control"))
        if key in seen:
            raise ValueError(f"{path}: duplicate broad-warning entry {key}")
        seen.add(key)
    return record


def _step_states(run, progress_state=None):
    """Read last step statuses for warning cross-checks and the shell summary."""
    if progress_state is None:
        progress_state = {}
        path = run / "progress.txt"
        if path.is_symlink():
            raise ValueError(f"Linked run input: {path}")
        if path.exists():
            _regular_input(path)
            for number, line in enumerate(path.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 2 or fields[1] not in ("0", "1"):
                    raise ValueError(f"{path}:{number}: invalid progress row")
                progress_state[fields[0]] = fields[1]
    summary_last = {}
    path = run / "summary.txt"
    if path.is_symlink():
        raise ValueError(f"Linked run input: {path}")
    if path.exists():
        _regular_input(path)
        lines = path.read_text().splitlines()
        if not lines or lines[0] != "stage\tstep\tstatus\tseconds":
            raise ValueError(f"{path}: invalid summary header")
        for number, line in enumerate(lines[1:], 2):
            if line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) != 4 or not re.fullmatch(r"[+-]?\d+", fields[2]):
                raise ValueError(f"{path}:{number}: invalid summary row")
            summary_last[fields[1]] = int(fields[2])
    return progress_state, summary_last


def _source_json(path):
    """Read one optional completed-step JSON record without following links."""
    if path.is_symlink():
        raise ValueError(f"Linked broad-warning source: {path}")
    if not path.exists():
        return None
    _regular_input(path)
    try:
        record = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Malformed broad-warning source: {path}") from error
    if not isinstance(record, dict):
        raise ValueError(f"{path}: broad-warning source must be an object")
    return record


def _source_score(value, path):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{path}: invalid reference Delta chi2 {value!r}")
    return float(value)


def _reference_entries(record, probe, path):
    """Extract only unstable broad references, never candidate broad_failures."""
    series = record.get("reference_to_finer")
    by_row = {}
    if series is not None:
        if not isinstance(series, list) or len(series) != 50:
            raise ValueError(f"{path}: reference_to_finer must have 50 rows")
        values = [_source_score(value, path) for value in series]
        by_row = {row: values[row] for row in range(25, 50) if values[row] >= 0.2}
    warnings = record.get("broad_reference_warnings")
    if warnings is not None:
        if not isinstance(warnings, list):
            raise ValueError(f"{path}: broad_reference_warnings must be a list")
        listed = {}
        for item in warnings:
            if not isinstance(item, dict) or set(item) != {"row", "delta_chi2"}:
                raise ValueError(f"{path}: invalid broad_reference_warnings entry")
            row = item["row"]
            if type(row) is not int or not 25 <= row < 50 or row in listed:
                raise ValueError(f"{path}: invalid broad_reference_warnings row")
            listed[row] = _source_score(item["delta_chi2"], path)
        if series is not None and listed != by_row:
            raise ValueError(f"{path}: broad_reference_warnings disagree with reference_to_finer")
        by_row = listed
    excluded = record.get("excluded_broad_rows")
    if excluded is not None:
        if (not isinstance(excluded, list) or any(type(row) is not int
                or not 25 <= row < 50 for row in excluded)
                or len(set(excluded)) != len(excluded)):
            raise ValueError(f"{path}: invalid excluded_broad_rows")
        if set(excluded) != set(by_row):
            raise ValueError(f"{path}: excluded_broad_rows disagree with reference warnings")
    return [{"probe": probe, "reason": "reference_unstable", "row": row,
             "delta_chi2": value} for row, value in sorted(by_row.items())]


def _grid_entries(record, probe, path):
    unresolved = record.get("broad_unresolved", {})
    if not isinstance(unresolved, dict):
        raise ValueError(f"{path}: broad_unresolved must be an object")
    entries = []
    for control, issue in unresolved.items():
        if (not isinstance(control, str) or not control or not isinstance(issue, dict)
                or not isinstance(issue.get("reason"), str) or not issue["reason"]):
            raise ValueError(f"{path}: invalid broad_unresolved control")
        details = issue.get("details")
        points = issue.get("points")
        if not isinstance(details, list) or not isinstance(points, list):
            raise ValueError(f"{path}: broad_unresolved needs points and details")
        rows = []
        for detail in details:
            if not isinstance(detail, dict) or set(detail) != {"row", "delta_chi2"}:
                raise ValueError(f"{path}: invalid broad_unresolved detail")
            row = detail["row"]
            if type(row) is not int or not 25 <= row < 50 or row in rows:
                raise ValueError(f"{path}: invalid broad_unresolved row")
            rows.append(row)
            entries.append({"probe": probe, "reason": issue["reason"],
                            "row": row, "delta_chi2": _source_score(
                                detail["delta_chi2"], path), "control": control})
        if any(type(i) is not int for i in points) or points != rows:
            raise ValueError(f"{path}: broad_unresolved points disagree with details")
    return entries


def collect_broad_warnings(run, progress_state=None):
    """Validate warning files and catch deleted files from completed JSON records.

    Every file of RUN/broad_warnings/ is validated (_warning_record). For a
    completed step (state 1, status 0) of the kinds projection, accuracy and
    native_post, the expected warnings are rebuilt from the step's JSON
    records in tests/data_vector/survey_accuracy/, where they exist, and
    must equal the file's entries of those probes, so removing a file cannot
    silently clear a warning. The kinds
    nonlimber_boost and w0wa_cosmolike_post have no such source record
    here: their files are validated, but a deleted file is not detected.

    Arguments:
      run            = the run folder.
      progress_state = {step: "0" or "1"} from progress.txt, or None to read
                       it.

    Returns:
      {step: validated record} of every warning file.

    Raises:
      ValueError for an invalid warning file, folder or source record, or a
      warning file that disagrees with the completed source records.
    """
    run = Path(run)
    progress_state, summary_last = _step_states(run, progress_state)
    folder = run / "broad_warnings"
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        raise ValueError(f"Not a regular broad-warning directory: {folder}")
    warnings = {}
    if folder.exists():
        for path in folder.iterdir():
            record = _warning_record(path)
            warnings[record["step"]] = record

    sources = run / "tests/data_vector/survey_accuracy"
    for source_dir in (run / "tests", run / "tests/data_vector", sources):
        if source_dir.is_symlink() or (source_dir.exists() and not source_dir.is_dir()):
            raise ValueError(f"Invalid survey_accuracy source directory: {source_dir}")
    completed = {step for step, state in progress_state.items()
                 if state == "1" and summary_last.get(step) == 0}
    for step in completed:
        kind = (_warning_kind(step) if step in warnings or
                step.startswith(("projections_", "accuracy_")) or
                step == "w0wa_native_post" else None)
        if kind is None or kind in ("nonlimber_boost", "w0wa_cosmolike_post") or not sources.exists():
            continue
        paths = []
        if kind != "native_post":
            probe = step.split("_", 1)[1]
            paths = [(sources / probe / ("grid_selection.json" if kind == "projection"
                                         else "results.json"), probe)]
        else:
            paths = [(item / "native_postprocessing.json", item.name)
                     for item in sources.iterdir() if item.is_dir() or item.is_symlink()]
        expected = []
        known = set()
        for path, probe in paths:
            if path.parent.is_symlink():
                raise ValueError(f"Linked broad-warning source directory: {path.parent}")
            record = _source_json(path)
            if record is None:
                continue
            known.add(probe)
            expected.extend(_grid_entries(record, probe, path) if kind == "projection"
                            else _reference_entries(record, probe, path))
        if not known:
            continue
        observed = warnings.get(step, {}).get("entries", [])
        actual = [entry for entry in observed if entry["probe"] in known]
        normalize = lambda entries: sorted(json.dumps(item, sort_keys=True) for item in entries)
        if normalize(actual) != normalize(expected):
            raise ValueError(f"{step}: broad-warning file is missing or disagrees with completed source records")
    return warnings


def check_run_complete(project, run, accept_failed=()):
    """Refuse publication until recorded steps and required stages are complete.

    The run folder must hold three regular files (not links):
    - progress.txt: rows "STEP 0" (the step started) and "STEP 1" (it passed);
      the last row of a step is its state;
    - summary.txt: the tab-separated header "stage step status seconds", then
      one row per attempt of a step; the last row of a step is its status, and
      0 means success. Rows that start with # (the commits) are skipped;
    - recommended_settings.tsv.

    Each step then falls in one class:
    - passed: state 1 and status 0;
    - passed with unresolved broad references: state 1, status 0 and a
      validated broad-warning record (any kind of _warning_kind, the
      nonlimber_boost_broad and w0wa_cosmolike_post_<probe> steps
      included); it counts as a completed failure, so publication
      requires --accept-failed;
    - completed failure: state 0 and a nonzero status; the step finished and
      failed. Only such a step, or one of the class above, can be
      published, and only when accept_failed names it;
    - interrupted or invalidated: state 0 with no summary row (the run stopped
      during the step), or state 0 with status 0 (the step passed earlier, was
      set back to 0 or started again, and has not finished since). Always
      refused;
    - inconsistent: state 1 without status 0, or a step of summary.txt that is
      absent from progress.txt. Always refused.

    When the project has tests/data_vector/run_end_to_end.sh, summary.txt must
    also hold every stage that the run scripts start (stages 0 to 7 and 9, and
    stage 8 for a Fisher run), and progress.txt every step of stage 7, and of
    stage 8 for a Fisher run (_required_tail_steps). Column one of options.txt
    tells whether the run computed the Fisher stages. An older run without
    options.txt counts as a Fisher run when summary.txt has stage 8, when a
    fom_* folder exists, or when a step name starts with fom_, fisher_prepare_,
    fisher_summary_nmodels, fisher_summary_lcdm_ or fisher_summary_emulator_.

    The file-conflict check (changed_paths) and, in the publishers, the
    current-record check still run after this one; an accepted failure never
    skips them.

    Arguments:
      project       = the project folder.
      run           = the run folder (chains/data_vector_tests/<run>).
      accept_failed = the failed steps to publish anyway: one string or a list
                      of strings, each one step name or a comma list "a,b".

    Raises:
      ValueError when an input is missing, a link or malformed; when a name of
      accept_failed is empty or has spaces around it; when a step is
      interrupted, invalidated or inconsistent; when a completed failure is
      not named; when a named step is not a completed failure (unknown,
      passed, interrupted or invalidated); when tests/data_vector/ has run_*.sh
      scripts but no run_end_to_end.sh; or when a stage or a step of the last
      stages is missing.

    Completed broad-warning records of the survey steps are checked against
    any existing probe JSON records, so removing a warning file cannot
    silently clear one. The files of nonlimber_boost_broad and
    w0wa_cosmolike_post_<probe> are validated, but no source record is
    compared with them (collect_broad_warnings).
    When every check passes and accept_failed names steps, stderr lists them.
    """
    project = Path(project).resolve()
    run = Path(run).resolve()
    progress_file = run / "progress.txt"
    summary_file = run / "summary.txt"
    _regular_input(progress_file)
    _regular_input(summary_file)
    _regular_input(run / "recommended_settings.tsv")

    # "--accept-failed a --accept-failed b" and "--accept-failed a,b" give
    # the same set; an empty name or one with spaces around it stops
    accepted = set()
    if isinstance(accept_failed, str):
        accept_failed = (accept_failed,)
    for item in accept_failed:
        for name in item.split(","):
            if not name or name != name.strip():
                raise ValueError(f"Invalid --accept-failed step: {item!r}")
            accepted.add(name)

    # progress.txt: the last row of a step overwrites the earlier ones
    progress_state = {}
    for number, line in enumerate(progress_file.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2 or fields[1] not in ("0", "1"):
            raise ValueError(f"{progress_file}:{number}: invalid progress row")
        progress_state[fields[0]] = fields[1]
    if not progress_state:
        raise ValueError(f"{progress_file}: empty progress")

    # summary.txt: the last row of a step is its status, so a resumed step
    # that failed first and passed later counts as passed. A row count is
    # not compared: setting a step back to 0 adds a progress row only.
    lines = summary_file.read_text().splitlines()
    if not lines or lines[0] != "stage\tstep\tstatus\tseconds":
        raise ValueError(f"{summary_file}: missing or invalid header")
    summary_last = {}
    summary_stages = set()
    for number, line in enumerate(lines[1:], 2):
        if line.startswith("#"):
            continue
        fields = line.split("\t")
        if (len(fields) != 4 or not fields[1].strip() or not fields[3].strip()
                or not re.fullmatch(r"[+-]?\d+", fields[0])
                or not re.fullmatch(r"[+-]?\d+", fields[2])):
            raise ValueError(f"{summary_file}:{number}: invalid summary row")
        summary_stages.add(int(fields[0]))
        summary_last[fields[1]] = int(fields[2])
    if not summary_last:
        raise ValueError(f"{summary_file}: no data rows")

    # the classes of the docstring; interrupted, invalidated and inconsistent
    # steps stop before accept_failed is read, so naming them never helps
    completed_failures = set()
    interrupted = set()
    inconsistent = set(summary_last) - set(progress_state)
    for step, state in progress_state.items():
        status = summary_last.get(step)
        if state == "1":
            if status != 0:
                inconsistent.add(step)
        elif status is None or status == 0:
            interrupted.add(step)
        else:
            completed_failures.add(step)
    for step in collect_broad_warnings(run, progress_state):
        if step not in progress_state:
            inconsistent.add(step)
        elif progress_state[step] == "1" and summary_last.get(step) == 0:
            completed_failures.add(step)
    if inconsistent:
        raise ValueError("Inconsistent progress and summary steps: "
                         + ", ".join(sorted(inconsistent)))
    if interrupted:
        raise ValueError("Interrupted or invalidated steps: "
                         + ", ".join(sorted(interrupted)))
    # a typo, an unknown step or a passed step stops here
    invalid_accepted = accepted - completed_failures
    if invalid_accepted:
        raise ValueError("--accept-failed names are not completed failures: "
                         + ", ".join(sorted(invalid_accepted)))
    unaccepted = completed_failures - accepted
    if unaccepted:
        raise ValueError("Failed steps require --accept-failed: "
                         + ", ".join(sorted(unaccepted)))

    # A run can stop between two steps, so every step above may be complete
    # while later stages never started. The run scripts tell what a finished
    # run holds.
    scripts = project / "tests" / "data_vector"
    end_script = scripts / "run_end_to_end.sh"
    if any(scripts.glob("run_*.sh")) and not end_script.is_file():
        raise ValueError(f"{scripts}: run_*.sh exists without run_end_to_end.sh")
    if end_script.exists():
        if end_script.is_symlink():
            raise ValueError(f"Linked run script: {end_script}")
        options = run / "options.txt"
        if options.is_symlink():
            raise ValueError(f"Linked run input: {options}")
        if options.exists():
            _regular_input(options)
            raw = options.read_text().strip()
            if raw not in ("0 0", "0 1", "1 0", "1 1"):
                raise ValueError(f"{options}: invalid options")
            # column one is WITH_FISHER (--with-fisher of run_end_to_end.sh)
            with_fisher = raw.startswith("1 ")
        else:
            # An older run has no options.txt: its records tell. The TATT
            # Fisher steps (fisher_summary_tatt_*) are no sign: they also run
            # without --with-fisher when the TATT summary is missing.
            fisher_prefixes = (
                "fisher_prepare_", "fisher_summary_nmodels",
                "fisher_summary_lcdm_", "fisher_summary_emulator_",
            )
            with_fisher = (
                8 in summary_stages
                or any(path.is_dir() for path in run.glob("fom_*"))
                or any(step.startswith(("fom_",) + fisher_prefixes)
                       for step in progress_state.keys() | summary_last.keys())
            )
        missing_stages = _required_stages(scripts, with_fisher) - summary_stages
        if missing_stages:
            raise ValueError("Missing run stages: "
                             + ", ".join(map(str, sorted(missing_stages))))
        # a run stopped inside stage 7 or 8 has the stage rows but not every
        # step; a step present here passed or is a named failure
        missing_steps = _required_tail_steps(scripts, with_fisher) - progress_state.keys()
        if missing_steps:
            raise ValueError("Missing tail steps: " + ", ".join(sorted(missing_steps)))

    # every check passed; the accepted failures stay visible in the output
    if accepted:
        print("WARNING: publishing with accepted failed steps: "
              + ", ".join(sorted(accepted)), file=sys.stderr)


def _hash_stream(stream):
    """Read a large archive in chunks, without a second copy in memory."""
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _digest(path):
    """Hash the contents of one local file."""
    with path.open("rb") as stream:
        return _hash_stream(stream)


def is_ignored(relative):
    """Skip local working files and the two merged reference-store indexes.

    One filter for the start snapshot (snapshot_run), the conflict check
    (changed_paths) and the copy of survey_driver.publish, so the three
    skip the same working files.

    Arguments:
      relative = file path relative to the project folder.

    Returns:
      True for a file that is never hashed or published:
        - code (.py, .pyc) and anything under __pycache__ or .pytest_cache;
        - .DS_Store;
        - temporary files: names ending in .tmp or .tmp.npz;
        - bias-study checkpoints: bounded_samples.npz, *_partial.npz and
          MPI rank checkpoints (_RANK_CHECKPOINT);
        - manifest.json and checks.json of the reference store, which
          reference_store.publish_store merges.
      False for every other file. So the Roman KL records bias_ranks.npz
      and high_rank_spot.npz still publish, and so does a regular
      receipt.json (a bias study never seeds from it).
    """
    if relative.suffix in (".py", ".pyc", ".tmp"):
        return True
    name = relative.name
    if (name in (".DS_Store", "bounded_samples.npz")
            or name.endswith(("_partial.npz", ".tmp.npz"))
            or _RANK_CHECKPOINT.fullmatch(name) is not None):
        return True
    if any(part in ("__pycache__", ".pytest_cache") for part in relative.parts):
        return True
    if relative.parts[:3] == REFERENCE_STORE:
        return name in ("manifest.json", "checks.json")
    return False


_ignored = is_ignored


def _copied_files(run):
    """Yield the two working copies under their repository-relative names."""
    folders = (
        (run / "tests", Path("tests")),
        (run / "yamls", Path("tests/baseline_yamls")),
    )
    for folder, prefix in folders:
        if not folder.is_dir():
            continue
        for source in sorted(folder.rglob("*")):
            if not source.is_file() or source.is_symlink():
                continue
            relative = prefix / source.relative_to(folder)
            if not _ignored(relative):
                yield relative, source


def snapshot_run(project, run):
    """Save starting digests once, after the run copies tests and yamls."""
    project = Path(project).resolve()
    run = Path(run).resolve()
    target = run / SNAPSHOT
    if target.exists():
        return
    if not (run / "tests").is_dir() or not (run / "yamls").is_dir():
        raise ValueError(f"{run}: snapshot needs tests/ and yamls/ copies")
    digests = {}
    for relative, source in _copied_files(run):
        digests[str(relative)] = _digest(source)

    # Pin all published targets already in the checkout. A run need not
    # copy every tests/ folder that its publisher can update.
    tests = project / "tests"
    for folder, dirs, files in os.walk(tests, followlinks=False):
        dirs[:] = sorted(
            name for name in dirs
            if not (Path(folder) / name).is_symlink()
            and not _ignored((Path(folder) / name).relative_to(project))
        )
        for name in sorted(files):
            source = Path(folder) / name
            relative = source.relative_to(project)
            key = str(relative)
            if (key not in digests and not _ignored(relative)
                    and source.is_file() and not source.is_symlink()):
                digests[key] = _digest(source)
    target.write_text(json.dumps(digests, sort_keys=True, indent=2) + "\n")


def _start_commit(run):
    """Read the original project revision of a pre-snapshot run."""
    summary = run / "summary.txt"
    if not summary.is_file():
        raise ValueError(f"{run}: no start snapshot or summary.txt")
    match = re.search(
        r"^# .* project ([0-9a-f]{40}) core ",
        summary.read_text(),
        re.M,
    )
    if match is None:
        raise ValueError(f"{run}: no start snapshot or project revision")
    return match.group(1)


def _original_digest(
    project,  # project repository
    commit,  # original Git revision, before publication snapshots
    relative,  # project-relative file name
):
    """Use an LFS pointer's data hash or hash the original Git blob."""
    if __package__:
        from .worker_process import run_worker
    else:
        from worker_process import run_worker

    with tempfile.TemporaryFile() as stream:
        result = run_worker(
            args=["git", "-C", str(project), "show", f"{commit}:{relative}"],
            stdout=stream,
            stderr=subprocess.DEVNULL,
        )
        if 0 != result.returncode:
            return None
        stream.seek(0)
        first = stream.read(1024)
        if first.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
            match = re.search(rb"^oid sha256:([0-9a-f]{64})$", first, re.M)
            if match is None:
                raise ValueError(f"Invalid LFS pointer for {relative}")
            return match.group(1).decode()
        stream.seek(0)
        return _hash_stream(stream)


def changed_paths(
    project,  # owning project directory
    run,  # completed run directory
    extra_outputs=(),  # pairs of generated source and published target folders
):
    """Return changed paths or stop on a three-way publication conflict.

    B is the file at run start, R its run copy, and T the checkout today.
    Publish when R differs from B and T equals B. Skip unchanged copies.
    For pre-snapshot runs B comes from the project start commit in summary.txt.
    """
    project = Path(project).resolve()
    run = Path(run).resolve()
    if not (run / "tests").is_dir() or not (run / "yamls").is_dir():
        raise ValueError(f"{run}: missing tests/ or yamls/ working copy")
    snapshot = run / SNAPSHOT
    before = json.loads(snapshot.read_text()) if snapshot.exists() else None
    commit = None if before is not None else _start_commit(run)
    candidates = list(_copied_files(run))
    for source, target in extra_outputs:
        source = Path(source).resolve()
        target = Path(target).resolve()
        if not source.is_dir():
            continue
        for path in sorted(source.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            relative = (target / path.relative_to(source)).relative_to(project)
            if not _ignored(relative):
                candidates.append((relative, path))

    changed = set()
    conflicts = set()
    for relative, source in candidates:
        key = str(relative)
        current = project / relative
        if current.is_symlink() or not current.resolve().is_relative_to(project):
            raise ValueError(f"Refusing linked publication target {current}")
        run_digest = _digest(source)
        target_digest = _digest(current) if current.is_file() else None
        if run_digest == target_digest:
            continue
        if before is None:
            base = _original_digest(project, commit, relative)
        else:
            base = before.get(key)
        if relative.parts[:3] == REFERENCE_STORE:
            # publish_store copies entries named by the run manifest.
            # An unchanged entry with a newer checkout copy must stop too.
            if run_digest == base and target_digest != base:
                conflicts.add(key)
                continue
        if run_digest == base:
            continue
        if target_digest != base:
            conflicts.add(key)
        else:
            changed.add(key)
    if conflicts:
        names = ", ".join(sorted(conflicts))
        raise ValueError(f"Repository files changed since this run started: {names}")
    return changed


def check_replacement(
    project,  # survey repository
    source,  # E5 or FoM folder inside the run
    target,  # whole published folder replaced by this stage
    figure=None,  # optional E5 PNG published alongside the text files
    expected_files=None,  # target-relative path -> exact bytes this run writes
):
    """Protect records that a folder replacement would overwrite or remove.

    Standalone studies have no parent run snapshot. For end-to-end runs
    check even the files absent from the new results, since the publisher
    replaces the whole directory.

    A file passes when it equals the incoming copy or its state at the
    start of the run. expected_files adds the files that the publisher
    writes itself, such as published_from.txt and a FoM receipt.json: a
    file whose bytes equal the expected bytes passes, so a publish that
    stopped halfway can run again for the same run. The same file from
    another run, or edited by hand, still raises.

    Raises:
      ValueError when a replaced file changed after the run started, when
      the target or a file in it is a link or Python code, or when the
      figure lies outside the project.
    """
    project = Path(project).resolve()
    source = Path(source).resolve()
    target = Path(target)
    run = source.parent
    if not (run / "tests").is_dir() and not (run / SNAPSHOT).exists():
        return
    if target.is_symlink():
        raise ValueError(f"Cannot replace linked publication target {target}.")
    target = target.resolve()
    if not target.is_relative_to(project / "tests"):
        return
    snapshot = run / SNAPSHOT
    before = json.loads(snapshot.read_text()) if snapshot.exists() else None
    commit = None if before is not None else _start_commit(run)
    paths = [path for path in target.rglob("*") if path.is_file() or path.is_symlink()]
    image = source / "fisher" / "emulator_fisher.png"
    if figure is not None:
        figure = Path(figure)
        figure = figure.parent.resolve() / figure.name
        if not figure.parent.is_relative_to(project):
            raise ValueError(f"Figure target is outside the project: {figure}")
        if image.is_file() and (figure.is_file() or figure.is_symlink()):
            paths.append(figure)
    for path in paths:
        relative = path.relative_to(project)
        incoming = image if path == figure else source / path.relative_to(target)
        if path.is_symlink() or path.suffix in (".py", ".pyc"):
            raise ValueError(f"Cannot replace {target} containing {relative}.")
        if path.name == ".DS_Store":
            continue
        if path != figure and expected_files is not None:
            expected_bytes = expected_files.get(str(path.relative_to(target)))
            if (expected_bytes is not None
                    and _digest(path) == hashlib.sha256(expected_bytes).hexdigest()):
                continue
        if incoming.is_file() and _digest(path) == _digest(incoming):
            continue
        if before is None:
            original = _original_digest(project, commit, relative)
        else:
            original = before.get(str(relative))
        if _digest(path) != original:
            raise ValueError(f"Repository file changed since the run started: {relative}")


def publish_yamls(project, run, accept_failed=()):
    """Copy only working yamls changed by the run after the conflict check.

    check_run_complete runs first, with accept_failed as given, so a run that
    stopped early or holds an unnamed failed step copies no yaml.
    """
    import shutil

    project = Path(project).resolve()
    run = Path(run).resolve()
    check_run_complete(project=project, run=run, accept_failed=accept_failed)
    changed = changed_paths(project=project, run=run)
    for relative, source in _copied_files(run):
        if relative.parts[:2] != ("tests", "baseline_yamls"):
            continue
        if str(relative) not in changed:
            continue
        target = project / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def main():
    """Support the shell run and publication scripts.

    Actions (PROJECT and RUN are folders):
    - snapshot: save the starting digests once (snapshot_run);
    - check: check_run_complete, then the conflict check of changed_paths;
      nothing is copied;
    - broad-warnings: summarize active broad-only warnings for the shell;
    - publish-yamls: the same two checks, then copy the changed working yamls
      into tests/baseline_yamls/.

    --accept-failed STEP names a completed failure, or a passed step with
    broad-point warnings, to publish anyway, for check and publish-yamls
    only. Repeat the flag or give a comma list; a
    warning on stderr lists the accepted steps. A failed check raises
    ValueError, and the process exits with a nonzero status.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("snapshot", "check", "broad-warnings",
                                           "publish-yamls"))
    parser.add_argument("project", type=Path)
    parser.add_argument("run", type=Path)
    # snapshot refuses the flag below; check and publish-yamls pass it on
    parser.add_argument("--accept-failed", action="append", default=[], metavar="STEP",
                        help="check, publish-yamls: a step that finished with a "
                             "failure, or with broad-point warnings, and is published "
                             "anyway; repeat the flag or give a comma list (a,b)")
    args = parser.parse_args()
    if "snapshot" == args.action:
        if args.accept_failed:
            parser.error("--accept-failed is only valid for check or publish-yamls")
        snapshot_run(project=args.project, run=args.run)
    elif "broad-warnings" == args.action:
        if args.accept_failed:
            parser.error("--accept-failed is not valid for broad-warnings")
        progress_state, unused_summary = _step_states(args.run)
        warnings = collect_broad_warnings(args.run, progress_state)
        orphan = set(warnings) - set(progress_state)
        if orphan:
            raise ValueError("Broad-warning files name unknown steps: "
                             + ", ".join(sorted(orphan)))
        active = {step: record for step, record in warnings.items()
                  if progress_state[step] == "1"}
        for step in sorted(active):
            for entry in active[step]["entries"]:
                message = (f"WARNING: broad-only {step}, probe {entry['probe']}, "
                           f"row {entry['row']}, Delta chi2 "
                           f"{entry['delta_chi2']:.6g}: {entry['reason']}")
                print(_highlight_yellow(message), file=sys.stderr)
        if active:
            raise SystemExit(1)
    elif "check" == args.action:
        check_run_complete(
            project=args.project, run=args.run, accept_failed=args.accept_failed
        )
        changed_paths(project=args.project, run=args.run)
    else:
        publish_yamls(
            project=args.project, run=args.run, accept_failed=args.accept_failed
        )


if __name__ == "__main__":
    main()
