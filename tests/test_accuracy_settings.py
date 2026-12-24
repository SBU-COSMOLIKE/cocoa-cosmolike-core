"""Check named standalone settings against the Roman project records."""

import ast
from dataclasses import FrozenInstanceError
from pathlib import Path
import re

import pytest

import cosmolike_core as cl


COSMOLOGY = dict(
    omegam=0.315,
    omegab=0.048,
    H0=68.0,
    ns=0.965,
    As_1e9=2.1,
)

NATIVE_FIELDS = (
    "accuracy_boost",
    "internal_accuracyboost",
    "integration_accuracy",
    "integration_accuracy_ss",
    "integration_accuracy_gs",
    "integration_accuracy_gg",
    "lmax",
    "lmax_nonlimber",
    "nonlimber_accuracyboost",
    "nonlimber_tolerance_gg",
    "nonlimber_tolerance_gs",
    "pk_z_refinement",
    "pk_k_refinement",
    "fastpt_refinement",
    "kmax_boltzmann",
)


@pytest.mark.parametrize("name,effective_kmax", [
    ("mcmc", 10.0),
    ("post", 120.0),
    ("fisher", 15.0),
])
def test_named_settings(name, effective_kmax):
    """Named settings remain immutable and yield the requested CAMB cutoff."""
    selected = cl.accuracy_settings(name)
    camb = cl.camb_settings(name)
    assert cl.ACCURACY_SETTINGS[name] is selected
    assert selected.effective_kmax == effective_kmax
    assert camb.kmax == effective_kmax
    assert camb.explicit_accuracy is True
    assert camb.AccuracyBoost == 1.0
    assert selected.nonlimber_zmax == 4.5
    assert selected.adopt_limber_ss == 0
    assert selected.CLAccuracyBoost == selected.accuracy_boost
    assert camb.CAMBAccuracyBoost == selected.CAMBAccuracyBoost
    assert camb.CLAccuracyBoost == selected.CLAccuracyBoost
    assert camb.lAccuracyBoost == 1.0
    assert camb.lens_potential_accuracy == 1.0
    assert camb.pk_z_refinement == selected.pk_z_refinement
    with pytest.raises(FrozenInstanceError):
        selected.lmax = 42


@pytest.mark.parametrize("function", [cl.run_camb, cl.get_camb_cosmology])
def test_camb_settings_errors(function):
    """Both CAMB entry points reject bad keys and types before a CAMB run."""
    with pytest.raises(ValueError, match=r"mcmc.*post.*fisher"):
        function(**COSMOLOGY, settings="unknown")
    with pytest.raises(TypeError, match="CambSettings"):
        function(**COSMOLOGY, settings={"kmax": 5.0})
    with pytest.raises(ValueError, match="Explicit CAMB settings require AccuracyBoost=1"):
        function(**COSMOLOGY, settings="mcmc", AccuracyBoost=1.3)


def test_named_settings_errors():
    """The lookup accepts only three names and never mutates its table."""
    with pytest.raises(ValueError, match=r"mcmc.*post.*fisher"):
        cl.accuracy_settings("unknown")
    with pytest.raises(TypeError, match=r"mcmc.*post.*fisher"):
        cl.camb_settings(None)
    with pytest.raises(TypeError):
        cl.ACCURACY_SETTINGS["other"] = cl.ACCURACY_SETTINGS["mcmc"]


def _roman_project():
    """Find the Roman project beside the core repository or skip an isolated wheel."""
    for ancestor in Path(__file__).resolve().parents:
        if ancestor.name != "cosmolike_core":
            continue
        code_directory = ancestor.parent
        modules_directory = code_directory.parent
        if code_directory.name != "code" or modules_directory.name != "external_modules":
            continue
        roman = modules_directory.parent / "projects" / "roman_real"
        if roman.is_dir():
            return roman
    pytest.skip("Roman project is absent beside cosmolike_core")


def _table_one(roman):
    """Read the recorded Roman Table 1 cells by row and column heading."""
    readme = roman / "tests" / "data_vector" / "README.md"
    table = {}
    in_table = False
    for line in readme.read_text().splitlines():
        if line.startswith("| Key | Shear, MCMC"):
            in_table = True
            continue
        if in_table and not line.startswith("|"):
            break
        if not in_table or line.startswith("| ---"):
            continue
        cells = [cell.strip().replace("`", "") for cell in line.strip("|").split("|")]
        table[cells[0]] = cells
    assert table, f"Table 1 not found in {readme}"
    return table


def test_roman_table_one_drift():
    """Every named column follows the native and CAMB rows of Roman Table 1."""
    table = _table_one(_roman_project())
    rows = {
        "accuracy_boost": "accuracyboost",
        "internal_accuracyboost": "internal_accuracyboost",
        "integration_accuracy": "integration_accuracy",
        "integration_accuracy_ss": "integration_accuracy_ss",
        "integration_accuracy_gs": "integration_accuracy_gs",
        "integration_accuracy_gg": "integration_accuracy_gg",
        "lmax": "lmax",
        "lmax_nonlimber": "lmax_nonlimber",
        "nonlimber_accuracyboost": "nonlimber_accuracyboost",
        "nonlimber_tolerance_gg": "nonlimber_tolerance_gg",
        "nonlimber_tolerance_gs": "nonlimber_tolerance_gs",
        "pk_z_refinement": "pk_z_refinement",
        "pk_k_refinement": "pk_k_refinement",
        "fastpt_refinement": "fastpt_refinement",
        "kmax_boltzmann": "kmax_boltzmann",
        "CAMBAccuracyBoost": "CAMB AccuracyBoost",
        "k_per_logint": "CAMB k_per_logint",
        "camb_kmax": "CAMB kmax",
    }
    # The post key uses the w0wa 3x2pt column, except that TATT's
    # FAST-PT refinement comes from the LCDM 3x2pt post column.
    column = {"mcmc": 5, "post": 7, "fisher": 8}
    for name, source_column in column.items():
        selected = cl.accuracy_settings(name)
        for field, row in rows.items():
            cell_column = 6 if name == "post" and field == "fastpt_refinement" else source_column
            observed = float(table[row][cell_column])
            assert getattr(selected, field) == observed, (name, field, observed)


def test_roman_mcmc_yaml_drift():
    """The MCMC native and CAMB controls match the pinned Roman baseline."""
    roman = _roman_project()
    path = roman / "tests" / "baseline_yamls" / "mcmc" / "EXAMPLE_MCMC4.yaml"
    record = path.read_text()

    def scalar(key, indentation):
        """Read a numeric YAML scalar at a fixed nesting depth."""
        pattern = rf"^ {{{indentation}}}{re.escape(key)}: ([0-9.eE+-]+)$"
        matches = re.findall(pattern, record, re.MULTILINE)
        assert len(matches) == 1, (path, key, matches)
        return float(matches[0])

    selected = cl.accuracy_settings("mcmc")
    for field in NATIVE_FIELDS:
        key = "accuracyboost" if field == "accuracy_boost" else field
        assert getattr(selected, field) == scalar(key, 4), field
    assert selected.nonlimber_zmax == scalar("nonlimber_zmax", 4)
    assert selected.adopt_limber_ss == scalar("adopt_limber_ss", 4)
    assert selected.CAMBAccuracyBoost == scalar("AccuracyBoost", 6)
    assert selected.camb_kmax == scalar("kmax", 6)
    assert selected.k_per_logint == scalar("k_per_logint", 6)
    assert selected.lAccuracyBoost == scalar("lAccuracyBoost", 6)
    assert selected.lens_potential_accuracy == scalar("lens_potential_accuracy", 6)


def test_roman_fisher_reference_drift():
    """The Fisher native and CAMB controls match the recorded refinement."""
    roman = _roman_project()
    path = roman / "tests" / "fisher_reference" / "3x2pt" / "refined_accuracy_numerical_settings.txt"
    lines = path.read_text().splitlines()
    native = ast.literal_eval(next(line.removeprefix("likelihood=") for line in lines
                                   if line.startswith("likelihood=")))
    camb = ast.literal_eval(next(line.removeprefix("CAMB=") for line in lines
                                 if line.startswith("CAMB=")))
    selected = cl.accuracy_settings("fisher")
    for field in NATIVE_FIELDS:
        key = "accuracyboost" if field == "accuracy_boost" else field
        assert getattr(selected, field) == native[key], field
    assert selected.nonlimber_zmax == native["nonlimber_zmax"]
    assert selected.CAMBAccuracyBoost == camb["AccuracyBoost"]
    assert selected.camb_kmax == camb["kmax"]
    assert selected.k_per_logint == camb["k_per_logint"]
    assert selected.lAccuracyBoost == camb["lAccuracyBoost"]
    assert selected.lens_potential_accuracy == camb["lens_potential_accuracy"]
