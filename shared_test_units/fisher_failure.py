"""Recognize a completed Fisher calculation with a failed FoM verdict."""

from pathlib import Path


def fisher_reference_complete(output, kind="contours"):
    """Return True for a finished Fisher output whose FoM verdict failed.

    The Python twin of fisher_reference_complete in fisher_resume.sh.
    A failed verdict still counts as a failed test. This function only
    decides whether a failed step left a finished output that a run may
    keep, instead of a partial one.

    Arguments:
      output = the output folder of one Fisher step.
      kind   = "contours" for a contour calibration (--save-fisher-contours),
               which also writes reference/; "nmodels" for a summary
               without reference/.

    Returns:
      True when every expected file exists and is not empty, and
      fisher/fom_accuracy.tsv holds a tab-separated "failed" verdict.
      The expected files are fisher/fisher.npz, fisher/fom_accuracy.tsv,
      wall_time.txt and, for "contours", reference/reference.json,
      reference/bounded_covariance.txt and reference/fisher.txt.

    Raises:
      ValueError for another kind.
    """
    output = Path(output)
    files = ["fisher/fisher.npz", "fisher/fom_accuracy.tsv", "wall_time.txt"]
    if kind == "contours":
        files.extend(("reference/reference.json", "reference/bounded_covariance.txt",
                      "reference/fisher.txt"))
    elif kind != "nmodels":
        raise ValueError(f"Unknown Fisher output kind: {kind}")
    if any(not (output / file).is_file() or (output / file).stat().st_size == 0
           for file in files):
        return False
    return b"\tfailed\t" in (output / "fisher/fom_accuracy.tsv").read_bytes()


def complete_failed_install_output(output, kind, run_folder, chains_folder, reference):
    """Validate a run-local failed reference before installing its saved result."""
    if not run_folder:
        raise ValueError("A complete failed install requires COCOA_TEST_RUN")
    run = Path(run_folder).resolve()
    chains = Path(chains_folder).resolve()
    output = Path(output).resolve()
    target = Path(reference).resolve()
    if chains not in run.parents or run not in output.parents:
        raise ValueError("Complete failed install requires an output inside the run's chains folder")
    if target != run / "tests" / "fisher_reference":
        raise ValueError("Complete failed install requires the run-local fisher_reference folder")
    if not fisher_reference_complete(output, kind):
        raise ValueError(f"{output}: complete failed Fisher result is missing")
    return output
