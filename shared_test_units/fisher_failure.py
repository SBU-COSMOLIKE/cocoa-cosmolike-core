"""Recognize a completed Fisher calculation with a failed FoM verdict."""

from pathlib import Path


def fisher_reference_complete(output, kind="contours"):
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
