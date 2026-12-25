"""Choose how far and how finely to project the galaxy spectra.

How to read this module
-----------------------
Start with RealSettingsScan for the non-Limber multipole cap and stopping
rule at one survey setting. ReferenceConvergence checks that the strict
target is stable; BoostScan changes radial sampling; LimberScan tests
whether the faster Limber approximation suffices for each observable.
Read their run/main methods before the record and printing helpers. A
non-Limber cap is the largest multipole treated by explicit radial
integration; above it the cheaper approximation supplies the spectrum.

Project commands bind one of four scans to their probe layout. RealSettingsScan
tests the multipole cap and stopping tolerances. ReferenceConvergence checks
that the reference is stable. BoostScan varies radial sampling. LimberScan
tests whether the simpler Limber calculation is accurate for each observable.
The shared projection formulas and record checks live in nonlimber_checks.
"""

import argparse
import os
import sys
import traceback
import numpy as np
from shared_test_units import nonlimber_checks as scan_helpers
from shared_test_units.common import (
    BROAD_STABILITY_LIMIT, post_choice, stable_broad_rows, write_broad_warning,
)
from shared_test_units.nonlimber_checks import (
    apply_setting,
    eligible_positions,
    example_setting,
    format_number,
    selection_order,
    sha256_of_file,
)
from shared_test_units.suites import (
    nmodels_current_info,
    nmodels_draw,
    nmodels_focused_points,
)
from shared_test_units.projection_suites import (
    _interface,
    _masked_vector_fn,
    _native_space,
)
from ctypes import CDLL
import math
import resource
import time
from shared_test_units.worker_process import omp_max_threads, required_omp_threads
import shutil


# Select a non-Limber cap and early-exit tolerance for real-space probes.
#
# Non-Limber projection integrates the low multipoles explicitly. A cap ends
# that integration, while the galaxy clustering and galaxy-galaxy lensing
# tolerances can stop it earlier when their contribution is small. This driver
# compares each setting with a tighter reference using covariance-weighted
# delta chi2 at stored cosmologies. Project scripts supply survey inputs and
# call ``RealSettingsScan.main``; records contain the focused MCMC choice and
# the broad-sample postprocessing choice.

COMBINED_SHEAR_SCAN_SETTINGS = (
    (225, 0.001, 0.0002, 0.0002),
    (225, 0.001, 0.0002, 0.0001),
    (225, 0.0005, 0.0005, 0.0005),
    (225, 0.0005, 0.0001, 0.0002),
    (225, 0.0005, 0.0001, 0.0001),
    (225, 0.0002, 0.0002, 0.0002),
    (225, 0.0001, 0.0001, 0.0001),
)


def shear_tolerance_for_bank(options, bank):
    if bank == "focused":
        return float(options["nonlimber_tolerance_ss"])
    if bank == "broad":
        return 0.0
    raise ValueError(f"Unknown shear point bank {bank!r}")


class RealSettingsScan:
    """Run one project's cap and early-exit scan with explicit survey settings."""

    def __init__(
        self,
        *,
        source_file,  # path of the project wrapper
        module_doc,  # project wrapper's help text
        TESTS_DIR,  # project tests folder
        u,  # project test harness
        DELTA_CHI2_LIMIT,  # strict covariance-weighted error limit
        SCAN_SETTINGS,  # ordered (cap, gg tolerance, gs tolerance[, ss tolerance]) rows
        REFERENCE_CAP,  # cap of the high-accuracy reference
        REFERENCE_PAIR,  # reference tolerances in the order (gs, gg)
        STABILITY_CAP,  # cap compared with the reference cap
        REQUIRED_CAMB_PHYSICS,  # required physical CAMB parameters
        SHIPPED_KEYS,  # likelihood keys selected by the scan
        RECORDED_LIKELIHOOD_KEYS,  # likelihood keys stored in the record
        SCAN_OUTPUT,  # default run-local output folder
        RECORD_FILES,  # published record paths by sample bank
        SELECTION_PREFIXES,  # record prefixes by sample bank
        NONLIMBER_DEFAULTS,  # default values for likelihood settings
        default_bank=None,  # None runs focused and then broad
    ):
        """Bind the survey's input paths, settings ladder and record format.

        Arguments:
          source_file              = path of the project wrapper.
          module_doc               = wrapper text used for command help.
          TESTS_DIR                = project tests folder.
          u                        = project test harness.

          DELTA_CHI2_LIMIT         = strict covariance-weighted error limit.
          SCAN_SETTINGS            = ordered (cap, gg, gs) scan rows. A row may
                                     add a fourth value, the ss tolerance. A
                                     real-space scan with retained FKEM shear
                                     uses it (a three-value row means ss 0);
                                     another real-space scan ignores it. A
                                     Fourier-space scan keeps only rows with
                                     every tolerance 0 (nonlimber_checks.build_settings).
          REFERENCE_CAP            = cap of the high-accuracy reference.
          REFERENCE_PAIR           = reference tolerances, in the order (gs, gg).
          STABILITY_CAP            = cap compared with REFERENCE_CAP.
          REQUIRED_CAMB_PHYSICS    = required physical CAMB parameters.
          SHIPPED_KEYS             = selected likelihood keys.
          RECORDED_LIKELIHOOD_KEYS = likelihood keys written to the record.

          SCAN_OUTPUT              = default run-local output folder.
          RECORD_FILES             = published record paths by sample bank.
          SELECTION_PREFIXES       = record prefixes by sample bank.
          NONLIMBER_DEFAULTS       = likelihood default values.
          default_bank             = single sample to scan when --bank is omitted.
        """
        # Keep each project control on this instance so one survey cannot change another
        # survey scan.
        self.source_file = source_file
        self.module_doc = module_doc
        self.TESTS_DIR = TESTS_DIR
        self.u = u
        self.DELTA_CHI2_LIMIT = DELTA_CHI2_LIMIT
        self.SCAN_SETTINGS = SCAN_SETTINGS
        self.REFERENCE_CAP = REFERENCE_CAP
        self.REFERENCE_PAIR = REFERENCE_PAIR
        self.STABILITY_CAP = STABILITY_CAP
        self.REQUIRED_CAMB_PHYSICS = REQUIRED_CAMB_PHYSICS
        self.SHIPPED_KEYS = SHIPPED_KEYS
        self.RECORDED_LIKELIHOOD_KEYS = tuple(dict.fromkeys((
            *RECORDED_LIKELIHOOD_KEYS, "adopt_limber_ss", "nonlimber_tolerance_ss",
        )))
        self.SCAN_OUTPUT = SCAN_OUTPUT
        self.RECORD_FILES = RECORD_FILES
        self.SELECTION_PREFIXES = SELECTION_PREFIXES
        self.NONLIMBER_DEFAULTS = NONLIMBER_DEFAULTS
        self.default_bank = default_bank

    def install_record(
        self,
        source,  # a record of a broad scan (for example in a run folder)
        target,  # the record it replaces (by default the committed one)
    ):
        """Copy a broad scan record onto the published one and compare the choices.

        Arguments:
          source = path of a broad scan record (for example in a run folder).
          target = path of the record it replaces (by default the committed
                   one).

        Returns:
          0; a changed choice (or a replaced record that named none) is
          printed on a line that starts with "CHANGED".

        Raises:
          ValueError when source names no selected postprocessing setting, or
          holds times measured at a count other than the timing count
          (common.timing_record_problem).
        """
        import shutil

        from shared_test_units.common import timing_record_problem

        new = self.recorded_selection(path=source, bank="broad")
        if new is None:
            raise ValueError(f"{source} names no selected postprocessing setting")
        # the published times must come from a run at the timing thread count
        problem = timing_record_problem(
            path=source,
            pattern=r"^# threads: (\d+) OpenMP per process",
        )
        if problem is not None:
            raise ValueError(problem)
        old = self.recorded_selection(path=target, bank="broad")
        if os.path.abspath(source) != os.path.abspath(target):
            shutil.copyfile(source, target)
            print(f"Installed {target}", flush=True)
        if new == old:
            print(f"Postprocessing setting unchanged: {new}", flush=True)
            return 0
        print(f"CHANGED: postprocessing setting {new}; replaced record: {old}. "
              "The README non-Limber early-exit section quotes it.", flush=True)
        return 0


    def recorded_selection(
        self,
        path,  # a record of this script
        bank="broad",  # the test sample of the record
    ):
        """Return the selected setting of a record, or None.

        Arguments:
          path = a record of this script.
          bank = "focused" (the MCMC setting) or "broad" (the postprocessing setting).

        Returns:
          the text after SELECTION_PREFIXES[bank] (for example
          "lmax_nonlimber 225, nonlimber_tolerance_gs 0.0001,
          nonlimber_tolerance_gg 0.0001"), or None when the file is missing
          or has no line that starts with SELECTION_PREFIXES[bank].
        """
        prefix = self.SELECTION_PREFIXES[bank]
        if not os.path.isfile(path):
            return None
        with open(path) as handle:
            for line in handle:
                if line.startswith(prefix):
                    return line[len(prefix):].strip()
        return None


    def parse_selection(self, text):
        """Read each projection control once, rejecting missing or repeated keys."""
        return scan_helpers.parse_selection(
            text=text,
            SHIPPED_KEYS=self.SHIPPED_KEYS,
        )


    def apply_selection(
        self,
        source,  # a focused record (for example in a run folder)
        target,  # the published focused record
        project,  # project folder whose yamls are written
        change_log,  # tab-separated log of every yaml change, or None
        write=False,  # True writes the yamls; False only reports
        yamls=None,  # the working copies of a test run to write instead, or None
    ):
        """Make the MCMC setting of a focused record the default, then publish it.

        With yamls (a test run) the selection goes into the working copies of
        the run (apply_selected_settings.apply_working) and nothing is
        published: the record stays in the run folder.

        Steps:
          1. read the selected MCMC setting of source;
          2. write it into the class yamls of NONLIMBER_DEFAULTS and into
             every example or benchmark yaml that pins one of the keys
             (apply_selected_settings.apply_defaults), or with write=False
             only report those changes;
          3. with write=True, copy source onto target (a record that is not
             the default is not published).

        Arguments:
          source     = path of a focused record (for example in a run folder).
          target     = path of the published focused record.
          project    = project folder whose yamls are written.
          change_log = path of the tab-separated log of every yaml change, or
                       None (no log).
          write      = True writes the yamls and publishes source; False only
                       reports the lines that would change.
          yamls      = folder of the working copies of a test run, written in
                       place of the project's yamls; None writes the
                       project's yamls.

        Returns:
          0; a changed default prints a line that starts with "CHANGED", a
          recommended one a line that starts with "RECOMMENDED".

        Raises:
          ValueError when source names no selected MCMC setting.
        """
        import shutil

        # apply_selected_settings.py sits next to this script (the folder
        # Python puts first on the import path when it runs a script)
        from apply_selected_settings import apply_defaults

        text = self.recorded_selection(path=source, bank="focused")
        if text is None:
            raise ValueError(f"{source} names no selected MCMC setting")
        values = self.parse_selection(text)
        if yamls is not None:
            from apply_selected_settings import apply_working

            made = apply_working(
                folder=yamls,
                likelihoods=self.NONLIMBER_DEFAULTS,
                values=values,
                selection="nonlimber_settings_scan.py --bank focused",
                change_log=change_log,
            )
            print(f"working copies: MCMC non-Limber default {text} ({len(made)} yaml "
                  f"lines changed in {yamls})", flush=True)
            # in a test run the record goes into the run's copy of the published
            # file (RUN/tests/...), where publish --kind run finds it; never
            # into tests/
            from shared_test_units.baseline_yamls import run_tests_dir

            if run_tests_dir() is not None:
                relative = os.path.relpath(self.RECORD_FILES["focused"], self.TESTS_DIR)
                run_record = os.path.join(run_tests_dir(), relative)
                os.makedirs(os.path.dirname(run_record), exist_ok=True)
                shutil.copyfile(source, run_record)
                print(f"Installed {run_record}", flush=True)
            return 0
        made = apply_defaults(
            project=project,
            likelihoods=self.NONLIMBER_DEFAULTS,
            values=values,
            selection="nonlimber_settings_scan.py --bank focused",
            change_log=change_log,
            write=write,
        )
        if not write:
            if made:
                print(f"RECOMMENDED: MCMC non-Limber default {text} ({len(made)} yaml "
                      "lines, not written; --write-yamls writes them)", flush=True)
            else:
                print(f"MCMC non-Limber default unchanged: {text}", flush=True)
            return 0
        if os.path.abspath(source) != os.path.abspath(target):
            os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
            shutil.copyfile(source, target)
            print(f"Installed {target}", flush=True)
        if made:
            print(f"CHANGED: MCMC non-Limber default is now {text} ({len(made)} yaml "
                  "lines). The README non-Limber early-exit section quotes it.",
                  flush=True)
        else:
            print(f"MCMC non-Limber default unchanged: {text}", flush=True)
        return 0


    def project_relative(self, path):
        """Return a path relative to the project folder, for the record.

        The record must not carry the user's local folders.

        Arguments:
          path = an absolute path inside the project.

        Returns:
          the path relative to the survey project.
        """
        project_dir = os.path.dirname(self.TESTS_DIR)
        return os.path.relpath(path, project_dir)


    def prepare_environment(self):
        """Check the project paths and thread configuration before loading a model."""
        return scan_helpers.prepare_environment(
            u=self.u,
        )


    def build_model(self, info):
        """Construct the survey model using the resolved input settings."""
        return scan_helpers.build_model(
            info=info,
            u=self.u,
        )


    def evaluate_point(
        self,
        model,  # the Cobaya model
        point,  # {sampled name: value}
    ):
        """Evaluate the sampled parameters and read the corresponding prediction."""
        return scan_helpers.evaluate_point(
            model=model,
            point=point,
            u=self.u,
        )


    def vector_reader(self, model):
        """Return what the scan needs to read and score the data vector.

        Arguments:
          model = the Cobaya model (unused here; the harness functions read the
                  compiled interface directly).

        Returns:
          (ci, read_vector, precision, space): the compiled interface; a
          zero-argument function returning the masked theory vector (masked
          entries 0) of the state loaded in cosmolike; the (n, n) masked
          inverse covariance; "real" or "fourier".
        """
        ci = _interface(self.u)
        read_vector = _masked_vector_fn(self.u, ci)
        precision = np.array(ci.get_inv_cov_masked(), dtype="float64")
        space = _native_space(self.u, ci)
        return ci, read_vector, precision, space


    def load_scan_inputs(
        self,
        bank,  # the test sample: "focused" or "broad"
    ):
        """Load the N-models example configuration and the points of one sample.

        The configuration is the one the N-random-models check builds its ordinary
        model from; the points come from its pinned point tables.

        Arguments:
          bank = "focused" or "broad", the value of the --bank option.

        Returns:
          dict with
            "example"        = the EXAMPLES key of the N-models check;
            "info"           = the Cobaya input dictionary;
            "likelihood"     = the likelihood name, e.g. "lsst_y1.combo_3x2pt";
            "configuration"  = the configuration file, relative to the project;
            "archive"        = the archive path, relative to the project;
            "archive_sha256" = the archive's SHA-256 digest;
            "bank"           = the test sample, "focused" or "broad";
            "points"         = list of {sampled name: value} dictionaries, 25
                               (focused) or 50 (broad);
            "held"           = boolean array (n_points,), True for a held point.

        Raises:
          ValueError when bank is neither "focused" nor "broad";
          FileNotFoundError when the archive is missing;
          ValueError when the archive's arrays have inconsistent shapes.
        """
        # refuse an unknown sample before the configuration is loaded
        if bank not in ("focused", "broad"):
            raise ValueError(
                f"unknown test sample {bank!r}; --bank takes focused or broad",
            )
        # NMODELS_EXAMPLES holds (example key, display label) pairs; the
        # N-models check of every project scans one example
        example = self.u.NMODELS_EXAMPLES[0][0]
        likelihood_name = self.u.EXAMPLES[example]["likelihood"]
        current_prior = getattr(
            self.u,
            "NMODELS_CURRENT_PRIOR",
            False,
        )
        if current_prior:
            # the example yaml with every Cobaya default filled in; the second
            # return value (the evaluate point) is not needed here
            info, unused_fiducial = nmodels_current_info(
                u=self.u,
                example=example,
                high_accuracy=False,
            )
            # the committed name of the yaml (a run's working copy is labelled
            # as its baseline yaml), so the record does not name a job folder
            from shared_test_units.baseline_yamls import stable_path

            # realpath: stable_path resolves symbolic links, so the project
            # folder is resolved too
            project_dir = os.path.realpath(os.path.dirname(self.TESTS_DIR))
            configuration = os.path.relpath(
                stable_path(os.path.join(project_dir, self.u.EXAMPLES[example]["provenance"])),
                project_dir,
            )
        else:
            # The manifest lists each tests/frozen/ file and its SHA-256 byte
            # fingerprint. Reject changed or missing inputs before using them.
            self.u.verify_frozen()
            info = self.u.load_frozen_info(
                example,
                tatt=False,
                high_accuracy=False,
            )
            configuration = os.path.join(
                "tests",
                "frozen",
                self.u.EXAMPLES[example]["frozen_module"],
            )
        info["theory"]["camb"]["extra_args"].update(self.u.NATIVE_SCAN_CAMB)
        shipped, _ = self.read_shipped_values(likelihood_name=likelihood_name)
        info["likelihood"][likelihood_name].update(shipped)
        # each table entry is (file name, pin); the point readers verify the
        # pin, so only the name is needed here
        if "focused" == bank:
            points, held = nmodels_focused_points(
                u=self.u,
                example=example,
            )
            table_name, _ = self.u.NMODELS_FOCUSED_POINT_TABLES[example]
        else:
            points, held = nmodels_draw(
                u=self.u,
                example=example,
            )
            table_name, _ = self.u.NMODELS_POINT_TABLES[example]
        from shared_test_units.baseline_yamls import tests_path

        archive = tests_path(self.u, table_name)
        return {
            "example": example,
            "info": info,
            "likelihood": likelihood_name,
            "configuration": configuration,
            "archive": os.path.join("tests", table_name),
            "archive_sha256": sha256_of_file(archive),
            "bank": bank,
            "points": points,
            "held": np.asarray(held, dtype=bool),
        }


    def check_camb_physics(
        self,
        info,  # the Cobaya input dictionary the model is built from
        configuration,  # its file name, for the error message
    ):
        """Refuse a configuration off the current physics standard.

        Golden rule 13: every configuration a long run reads is checked before
        the run starts. The CAMB block must state HMCode2020 and N_eff = 3.046
        explicitly; a missing key is an error, never replaced by CAMB's default.

        Arguments:
          info          = the Cobaya input dictionary the model is built from.
          configuration = its file name, for the error message.

        Returns:
          dict {key: value} of the checked CAMB settings, for the record.

        Raises:
          ValueError naming the key, its value and the required value.
        """
        # Explicit CAMB physics values are required; hidden defaults would make saved
        # scans incomparable.
        extra_args = info["theory"]["camb"]["extra_args"]
        checked = {}
        for key, required in (self.REQUIRED_CAMB_PHYSICS | self.u.NATIVE_SCAN_CAMB).items():
            if key not in extra_args:
                raise ValueError(
                    f"{configuration}: the CAMB extra_args do not state {key}; "
                    f"the run requires {key}: {required} written explicitly",
                )
            if extra_args[key] != required:
                raise ValueError(
                    f"{configuration}: CAMB {key} = {extra_args[key]!r}, the run "
                    f"requires {required!r}; move the configuration to the "
                    "current physics before scanning",
                )
            checked[key] = extra_args[key]
        return checked


    def read_shipped_values(self, likelihood_name):
        """Read the cap and tolerances of the Lambda-CDM example under test.

        Arguments:
          likelihood_name = the Cobaya likelihood name, e.g. "lsst_y1.combo_3x2pt";
                            its class yaml is likelihood/combo_3x2pt.yaml.

        Returns:
          (values, paths): {key: value} for SHIPPED_KEYS, and the class and
          example yaml paths relative to the project.

        Raises:
          KeyError naming a key the class yaml does not declare.
        """
        from cobaya.yaml import yaml_load_file

        # "lsst_y1.combo_3x2pt" -> "combo_3x2pt": the text after the last dot
        module_name = likelihood_name.split(".")[-1]
        path = os.path.join(
            os.path.dirname(self.TESTS_DIR),
            "likelihood",
            module_name + ".yaml",
        )
        declared = yaml_load_file(path)
        values = {}
        for key in self.SHIPPED_KEYS:
            if key not in declared:
                raise KeyError(
                    f"{path} does not declare {key}; every class yaml states "
                    "every CosmoLike option its likelihood reads",
                )
            values[key] = declared[key]
        example = self.u.NMODELS_EXAMPLES[0][0]
        source_path = os.path.join(os.path.dirname(self.TESTS_DIR),
                                   self.u.EXAMPLES[example]["provenance"])
        source = yaml_load_file(source_path)["likelihood"][likelihood_name]
        for key in self.SHIPPED_KEYS:
            if key in source:
                values[key] = source[key]
        adopt_limber_ss = int(source.get(
            "adopt_limber_ss", declared.get("adopt_limber_ss", 1)))
        if adopt_limber_ss == 0 and "nonlimber_tolerance_ss" in declared:
            values["nonlimber_tolerance_ss"] = source.get(
                "nonlimber_tolerance_ss", declared["nonlimber_tolerance_ss"])
        # the committed name of the yaml (a run's working copy is labelled as
        # its baseline yaml), so the record does not name a job folder;
        # realpath: stable_path resolves symbolic links
        from shared_test_units.baseline_yamls import stable_path

        project_dir = os.path.realpath(os.path.dirname(self.TESTS_DIR))
        source_label = os.path.relpath(stable_path(source_path), project_dir)
        return values, self.project_relative(path) + " + " + source_label


    @staticmethod
    def active_real_shear(like, ci, precision, space):
        """Detect retained FKEM shear rows without activating masked galaxy subsets."""
        if space != "real" or int(getattr(like, "adopt_limber_ss", 1)) != 0:
            return False
        sizes_method = ("compute_data_vector_cluster_sizes"
                        if getattr(like, "has_clusters", False)
                        else "compute_data_vector_3x2pt_real_sizes")
        if not hasattr(ci, sizes_method):
            raise ValueError(f"Cannot identify retained shear rows without {sizes_method}")
        sizes = tuple(int(x) for x in getattr(ci, sizes_method)())
        if not sizes or sum(sizes) != len(precision) or sizes[0] < 0:
            raise ValueError(f"Native shear layout {sizes} differs from precision rows")
        matrix = np.asarray(precision)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Mask selection requires a square precision matrix")
        retained = bool(np.any(matrix.diagonal()[:sizes[0]] > 0.0))
        if retained and not hasattr(like, "nonlimber_tolerance_ss"):
            raise ValueError("Active FKEM shear needs a declared production shear tolerance")
        if retained and not (hasattr(ci, "init_nonlimber_tolerance_ss")
                             and hasattr(ci, "get_nonlimber_tolerance_ss")):
            raise ValueError("Active FKEM shear needs both native shear tolerance methods")
        return retained


    def build_settings(self, space, shear_active=False, production_ss=None):
        """Pair each multipole cap with the requested stopping tolerances."""
        rows = self.SCAN_SETTINGS
        levels = ()
        if space == "real" and shear_active:
            rows = (*rows, *COMBINED_SHEAR_SCAN_SETTINGS)
            levels = {float(production_ss)} if production_ss is not None else set()
            levels.update(float(value) for row in self.SCAN_SETTINGS
                          for value in row[1:3] if value > 0.0)
            levels = tuple(sorted(value for value in levels if value > 0.0))
        return scan_helpers.build_settings(
            space=space,
            SCAN_SETTINGS=rows,
            REFERENCE_CAP=self.REFERENCE_CAP,
            shear_active=shear_active,
            ss_tolerances=levels,
        )


    @staticmethod
    def production_setting(recorded, shear_active, ci):
        """Read the initialized production controls of active scan blocks."""
        production = {
            "cap": int(recorded["lmax_nonlimber"]),
            "gs_tol": float(recorded["nonlimber_tolerance_gs"]),
            "gg_tol": float(recorded["nonlimber_tolerance_gg"]),
        }
        ss = recorded.get("nonlimber_tolerance_ss")
        if shear_active and ss is not None and hasattr(ci, "init_nonlimber_tolerance_ss"):
            production["ss_tol"] = float(ss)
        return production


    def reference_entry(
        self,
        inputs,  # the return value of load_scan_inputs
        recompute,  # True computes the reference again (--recompute-references)
    ):
        """Open the reference store and look up the reference of this sample.

        The key: the name of the example and its likelihood, the resolved
        likelihood block (Cobaya's update_info fills every class default),
        the CAMB extra_args, the points of the sample and the computation
        identity. In the block, the reference settings replace three or four
        values:
          - lmax_nonlimber = REFERENCE_CAP;
          - nonlimber_tolerance_gs and _gg = REFERENCE_PAIR, (0, 0) in the
            projects, so these exits are off;
          - nonlimber_tolerance_ss = 0, only when the block has that key.
        The MCMC cap and tolerances the likelihood is built with do not
        enter: the reference row sets its own with the compiled setters.

        Arguments:
          inputs    = the return value of load_scan_inputs.
          recompute = True turns the lookup into a miss.

        Returns:
          (store, key, entry): the store context, the key and the stored
          entry, or None when the reference is computed in this run.
        """
        # The reference store is keyed by resolved settings before any saved vector is
        # looked up.
        from copy import deepcopy
        from cobaya.input import update_info
        from shared_test_units import reference_store

        store = reference_store.open_store(
            tests_dir=self.TESTS_DIR,
            producer=os.path.abspath(self.source_file),
            recompute=recompute,
        )
        resolved = update_info(deepcopy(inputs["info"]))
        block = resolved["likelihood"][inputs["likelihood"]]
        block["lmax_nonlimber"] = self.REFERENCE_CAP
        block["nonlimber_tolerance_gg"] = self.REFERENCE_PAIR[1]
        block["nonlimber_tolerance_gs"] = self.REFERENCE_PAIR[0]
        if "nonlimber_tolerance_ss" in block:
            block["nonlimber_tolerance_ss"] = 0.0
        key = reference_store.reference_key(
            context=store,
            name=(f"nonlimber_settings_scan/{inputs['example']}/"
                  f"{inputs['likelihood']}/reference"),
            setting={
                "likelihood": block,
                "camb": resolved["theory"]["camb"]["extra_args"],
            },
            points=inputs["points"],
            physics_sha256=reference_store.physics_digest(
                info=resolved,
                cocoa_root=store["cocoa_root"],
            ),
        )
        entry = reference_store.lookup(context=store, key=key)
        print(f"reference store ({inputs['bank']} sample): {key['reason']}", flush=True)
        return store, key, entry


    def scan_point(
        self,
        model,  # the Cobaya model of the example
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        precision,  # (n, n) masked inverse covariance
        point,  # {sampled name: value}
        settings,  # the list of build_settings
        reference_index,  # position of the reference in settings
        production,  # the likelihood's own setting; "ss_tol" when the likelihood has one
        rotation,  # position of the first timed setting
        threads,  # OpenMP threads of the timed calls
        warm_up,  # True runs one untimed pass over the settings first
        stored_reference=None,  # the stored reference vector of the point, or None
    ):
        """Compare one cosmology across the projection settings on this rank."""
        # The helper receives this scan's evaluator so point settings are applied
        # consistently.
        return scan_helpers.scan_point(
            model=model,
            ci=ci,
            read_vector=read_vector,
            precision=precision,
            point=point,
            settings=settings,
            reference_index=reference_index,
            production=production,
            rotation=rotation,
            threads=threads,
            warm_up=warm_up,
            stored_reference=stored_reference,
            apply_setting=apply_setting,
            evaluate_point=self.evaluate_point,
        )


    def group_statistics(
        self,
        deltas,  # (n_points,) delta chi2 of one setting
        selected,  # (n_points,) boolean, the points of the group
    ):
        """Summarize the distances for just the selected subset of the points."""
        return scan_helpers.group_statistics(
            deltas=deltas,
            selected=selected,
            DELTA_CHI2_LIMIT=self.DELTA_CHI2_LIMIT,
        )


    def reference_stability(
        self,
        settings,  # the list of build_settings
        deltas,  # (n_points, n_settings) delta chi2 against the reference
        held,  # (n_points,) boolean held flags
    ):
        """Compare the reference with a shorter projection on the same rows."""
        return scan_helpers.reference_stability(
            settings=settings,
            deltas=deltas,
            held=held,
            STABILITY_CAP=self.STABILITY_CAP,
            REFERENCE_CAP=self.REFERENCE_CAP,
        )


    def choose_setting(
        self,
        settings,  # the list of build_settings
        deltas,  # (n_points, n_settings) delta chi2
        held,  # (n_points,) boolean held flags
        example,  # the example's setting, {"cap", "gg_tol", "gs_tol"[, "ss_tol"]}
        bank="broad",  # the test sample: "focused" or "broad"
    ):
        """Choose the setting of one test sample by the rule below.

        Keeps the eligible settings (eligible_positions: every setting on the
        focused sample; on the broad sample, those at least as strict as the
        example's, and with active FKEM shear only those with the shear early
        exit off, ss tolerance exactly 0), walks them in the cheapest-first
        order of selection_order and selects the first whose delta chi2 is below
        DELTA_CHI2_LIMIT at every point. The reference row is one of the settings
        and has delta chi2 = 0, so it is selected when every cheaper row fails.
        Its own error is in the stability line of the record. If a table without
        the reference row has no passing row, the rule still selects:
        on the broad sample the eligible setting with the smallest largest
        delta chi2 over the points (ties: the smaller median, then the earlier
        setting of the order), on the focused sample the one with the smallest
        median (ties: the earlier setting), together with a warning that lists
        every point at or above the limit for the selected setting. The times
        are not an argument: the selection must not depend on the load of the
        machine.

        On the broad sample, the rows with a positive ss tolerance keep
        their errors in the table but are never chosen. The example's MCMC
        setting is one of them when it is a scanned row with a positive ss
        tolerance.

        Arguments:
          settings = the settings in the declared scan order.
          deltas   = (n_points, n_settings) delta chi2 against the reference.
          held     = (n_points,) boolean, True for a point drawn with Omega_m, A_s
                     and the lens biases held at the fiducial; it only labels the
                     points of the warning.
          example  = the Lambda-CDM example's setting, from example_setting.
                     It has "ss_tol", the shipped shear tolerance, when the
                     scan has active shear and the example ships one; the
                     broad rule does not read it.
          bank     = "focused" or "broad".

        Returns:
          dict with
            "eligible" = list of the eligible positions, in scan order;
            "order"    = the eligible positions, cheapest first;
            "passing"  = list of the positions that pass, in scan order (settings
                         that are not eligible included, for the table);
            "chosen"   = the position of the selected setting;
            "chosen_note" = the table note of the selected row;
            "warning"  = list of warning lines, empty when a setting passes.

        Raises:
          ValueError when bank is neither "focused" nor "broad", or when no
          setting is eligible on the broad sample (eligible_positions).
        """
        return scan_helpers.choose_setting(
            settings=settings,
            deltas=deltas,
            held=held,
            example=example,
            bank=bank,
            eligible_positions=eligible_positions,
            selection_order=selection_order,
            DELTA_CHI2_LIMIT=self.DELTA_CHI2_LIMIT,
        )


    def write_record(
        self,
        header,  # list of header lines (settings of the run)
        settings,  # the list of build_settings
        in_use,  # list of (gg, gs) tolerances in use per setting, or None
        deltas,  # (n_points, n_settings) delta chi2
        seconds,  # (n_points, n_settings) time per evaluation [s]
        held,  # (n_points,) boolean held flags
        selection,  # the return value of choose_setting
        reference_index,  # position of the reference in settings
        footer,  # list of lines after the table (choice and verdict)
        record,  # path of the record to write
        example=None,  # shipped setting, to identify shear-only exclusions
    ):
        """Print the table and write it to record.

        Arguments:
          settings        = the list of build_settings.
          in_use          = list of (gg, gs) tolerances in use per setting (they
                            differ from the settings above accuracyboost 1), or None
                            in Fourier space.
          deltas          = (n_points, n_settings) delta chi2.
          seconds         = (n_points, n_settings) time per evaluation [s].
          held            = (n_points,) boolean held flags.
          selection       = the dictionary choose_setting returns; its "chosen" and
                            "passing" fill the last two columns.
          reference_index = position of the reference in settings.

          header          = list of header lines (settings of the run).
          footer          = list of lines after the table.

          record          = path of the record (by default the file of
                            RECORD_FILES[bank] with the same name in SCAN_OUTPUT).
          example         = the example's setting, or None. It only labels
                            the rows that are not eligible: a row excluded
                            only because its shear tolerance is positive
                            reads "shear early exit on, not eligible"; a
                            looser cap or gg/gs tolerance reads "looser than
                            the example, not eligible". The eligible rows
                            and the choice come from selection.

        Returns:
          nothing. Side effect: record is rewritten.
        """

        # Separate held and newly drawn points before computing each setting's score.
        chosen = selection["chosen"]
        passing = selection["passing"]
        n_points = deltas.shape[0]
        drawn = np.logical_not(held)
        everything = np.ones(n_points, dtype=bool)
        lines = []

        # The header carries the resolved scan settings into the saved record.
        for line in header:
            lines.append("# " + line)
        lines.append("")
        shear_rows = any("ss_tol" in setting for setting in settings)
        shear_heading = "| tol ss " if shear_rows else ""
        lines.append(
            "| cap | tol gs | tol gg " + shear_heading +
            ("| tol in use gg/gs/ss " if shear_rows else "| tol in use gg/gs ") +
            "| held: max / median / >= 0.2 "
            "| drawn: max / median / >= 0.2 "
            "| all: max | time [ms] | passes | note |",
        )
        lines.append("|---|---|---|" + ("---|" if shear_rows else "")
                     + "---|---|---|---|---|---|")

        # Each row compares one cap and tolerance pair against the same reference.
        for index in range(len(settings)):
            setting = settings[index]
            column = deltas[:, index]
            held_stats = self.group_statistics(
                deltas=column,
                selected=held,
            )
            drawn_stats = self.group_statistics(
                deltas=column,
                selected=drawn,
            )
            all_stats = self.group_statistics(
                deltas=column,
                selected=everything,
            )

            # Keep held and drawn failures separate because they serve different checks.
            if 0 == held_stats[3]:
                held_text = "no held points"
            else:
                held_text = (f"{format_number(held_stats[0])} / "
                             f"{format_number(held_stats[1])} / "
                             f"{held_stats[2]} of {held_stats[3]}")
            drawn_text = (f"{format_number(drawn_stats[0])} / "
                          f"{format_number(drawn_stats[1])} / "
                          f"{drawn_stats[2]} of {drawn_stats[3]}")

            # A stored reference has no timing; otherwise report mean and sampling error.
            milliseconds = 1000.0 * seconds[:, index]
            if np.isnan(milliseconds).all():
                # a reference row reused from the reference store is not timed
                time_text = "stored, not timed"
            else:
                if 1 == n_points:
                    error = 0.0
                else:
                    error = float(np.std(milliseconds, ddof=1)) / np.sqrt(n_points)
                time_text = f"{np.mean(milliseconds):.1f} +- {error:.1f}"
            if in_use is None:
                in_use_text = "-"
            else:
                in_use_text = "/".join(f"{value:g}" for value in in_use[index])
            notes = []

            # Mark ineligible and chosen settings without changing measured scores.
            if index == reference_index:
                notes.append("reference")
            if index not in selection["eligible"]:
                shear_only_exclusion = (
                    example is not None and setting.get("ss_tol", 0.0) > 0.0
                    and setting["cap"] >= example["cap"]
                    and setting["gg_tol"] <= example["gg_tol"]
                    and setting["gs_tol"] <= example["gs_tol"]
                )
                notes.append("shear early exit on, not eligible"
                             if shear_only_exclusion else
                             "looser than the example, not eligible")
            if index == chosen:
                notes.append(selection["chosen_note"])
            passes = "no"
            if index in passing:
                passes = "yes"
            lines.append(
                f"| {setting['cap']} | {setting['gs_tol']:g} | "
                f"{setting['gg_tol']:g} | " +
                (f"{setting['ss_tol']:g} | " if shear_rows else "") +
                f"{in_use_text} | {held_text} | "
                f"{drawn_text} | {format_number(all_stats[0])} | {time_text} | "
                f"{passes} | {', '.join(notes)} |",
            )

        # The footer records the selection verdict after the measured rows.
        lines.append("")
        for line in footer:
            lines.append("# " + line)
        # "\n".join puts one newline between the lines; the last one ends the file
        text = "\n".join(lines) + "\n"
        print(text, flush=True)

        # Write the same rendered text to stdout and the record file.
        parent = os.path.dirname(os.path.abspath(record))
        os.makedirs(parent, exist_ok=True)
        with open(record, "w") as f:
            f.write(text)
        print(f"record written: {self.project_relative(record)}", flush=True)


    def scan_local_points(
        self,
        model,  # the Cobaya model of the example
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        precision,  # (n, n) masked inverse covariance
        points,  # all stored points
        settings,  # the list of build_settings
        reference_index,  # position of the reference in settings
        production,  # the likelihood's own setting
        threads,  # OpenMP threads of the timed calls
        rank,  # this process's MPI rank (0 without MPI)
        size,  # number of MPI processes (1 without MPI)
        camb_physics,  # dict of checked CAMB settings, completed here
        stored=None,  # reference_store entry of the sample, or None
    ):
        """Evaluate this rank's rows and return their scores in point order."""
        # Local rows reuse the same point evaluator and reference checks as the
        # distributed scan.
        return scan_helpers.scan_local_points(
            model=model,
            ci=ci,
            read_vector=read_vector,
            precision=precision,
            points=points,
            settings=settings,
            reference_index=reference_index,
            production=production,
            threads=threads,
            rank=rank,
            size=size,
            camb_physics=camb_physics,
            stored=stored,
            scan_point=self.scan_point,
            REQUIRED_CAMB_PHYSICS=self.REQUIRED_CAMB_PHYSICS,
        )


    def summarize_scan(
        self,
        gathered,  # one (results, failure, CAMB settings) tuple per process
        inputs,  # the return value of load_scan_inputs
        settings,  # the list of build_settings
        reference_index,  # position of the reference in settings
        in_use,  # list of (gg, gs) tolerances in use per setting, or None
        recorded,  # the likelihood settings the example runs with
        space,  # "real" or "fourier"
        shipped,  # effective Lambda-CDM example controls
        class_yaml,  # class and example yaml paths, relative to the project
        threads,  # OpenMP threads per process
        size,  # number of processes
        camb_physics,  # dict of checked CAMB settings of this process
        record,  # path of the record to write
        reference_store_use,  # (store, key, entry, precision) of the reference
    ):
        """Assemble the results, choose the setting, write the record.

        Arguments:
          gathered            = one (results, failure, CAMB settings) tuple per
                                process; results is {point index: (deltas, seconds,
                                reference vector)} and failure None or the text of a
                                process's error.
          inputs              = the return value of load_scan_inputs.
          settings            = the list of build_settings.
          reference_index     = position of the reference in settings.
          in_use              = list of (gg, gs) tolerances in use per setting, or
                                None in Fourier space.
          reference_store_use = (store, key, entry, precision): the store context, the
                                key of the sample's reference, its stored entry (None:
                                the reference vectors of this run are written into the
                                store here) and the precision matrix of the run.

          recorded            = the likelihood settings the example runs with.
          space               = "real" or "fourier".
          shipped             = effective Lambda-CDM example controls.
          class_yaml          = class and example yaml paths, relative to the project.
          camb_physics        = dict of checked CAMB settings of this process.

          threads             = OpenMP threads per process.
          size                = number of processes.

          record              = path of the record to write.

        Returns:
          the exit status: 0 for a finished scan. The code returns 1 when no
          focused row passes, but the reference row always passes.

        Raises:
          RuntimeError when a process failed or a point has no result.
        """
        bank = inputs["bank"]
        points = inputs["points"]
        held = inputs["held"]
        n_points = len(points)
        status = 0
        failures = []
        deltas = np.zeros((n_points, len(settings)))
        seconds = np.zeros((n_points, len(settings)))
        references = [None] * n_points
        filled = np.zeros(n_points, dtype=bool)
        for part in gathered:
            (
                part_results,
                part_failure,
                part_physics,
            ) = part
            if part_failure is not None:
                failures.append(part_failure)
            for index in part_results:
                deltas[index] = part_results[index][0]
                seconds[index] = part_results[index][1]
                references[index] = part_results[index][2]
                filled[index] = True
            if "N_eff applied" in part_physics:
                camb_physics = part_physics
        if 0 < len(failures):
            raise RuntimeError("the scan failed:\n  " + "\n  ".join(failures))
        if not filled.all():
            raise RuntimeError(
                f"{int(np.sum(~filled))} of {n_points} points have no result",
            )
        # a reference computed in this run enters the store (rank 0 only)
        (
            store,
            store_key,
            store_entry,
            precision,
        ) = reference_store_use
        if store_entry is None:
            from shared_test_units import reference_store

            reference_store.save(
                context=store,
                key=store_key,
                vectors=np.vstack(references),
                precision=precision,
                mask=reference_store.mask_from_precision(precision=precision),
            )
        # the selection reads only the delta chi2 values; the times go to the
        # table for information
        shipped_setting = example_setting(
            shipped=shipped, shear_active="ss_tol" in settings[reference_index],
        )
        selection = self.choose_setting(
            settings=settings,
            deltas=deltas,
            held=held,
            example=shipped_setting,
            bank=bank,
        )
        chosen = settings[selection["chosen"]]
        n_held = int(np.sum(held))
        project = os.path.basename(os.path.dirname(self.TESTS_DIR))
        camb_text = []
        for key in camb_physics:
            camb_text.append(f"{key} {camb_physics[key]}")
        likelihood_text = []
        for key in recorded:
            likelihood_text.append(f"{key} {recorded[key]}")
        shipped_text = []
        for key in self.SHIPPED_KEYS:
            shipped_text.append(f"{key} {shipped[key]}")
        if "ss_tol" in settings[reference_index]:
            shipped_text.append(f"nonlimber_tolerance_ss {shipped['nonlimber_tolerance_ss']}")
        # the eligible settings in the order the selection walks them, written
        # in the order of a SCAN_SETTINGS row: (cap, gg tolerance, gs tolerance),
        # then the ss tolerance when the scan has active shear
        order_text = []
        for index in selection["order"]:
            setting = settings[index]
            order_text.append(
                f"({setting['cap']}, {setting['gg_tol']:g}, {setting['gs_tol']:g}" +
                (f", {setting['ss_tol']:g}" if "ss_tol" in setting else "") + ")",
            )
        if "focused" == bank:
            purpose = [
                f"Non-Limber settings scan: {project} {inputs['example']} "
                f"({space} space): errors at the focused points and the MCMC "
                "setting",
                "this scan chooses the MCMC setting the class yamls ship "
                "(--apply-selection writes it); every row is eligible",
            ]
            eligible_text = "eligible: every row (the MCMC setting itself is chosen)"
            chosen_label = "selected MCMC setting"
        else:
            purpose = [
                f"Non-Limber settings scan: {project} {inputs['example']} "
                f"({space} space): errors at the broad points and the "
                "postprocessing setting",
                "the MCMC setting is chosen on the focused points (--bank focused), "
                "not here; this scan reports broad-point errors and chooses the "
                "postprocessing setting among the rows at least as strict as the "
                "example's",
            ]
            eligible_text = (
                f"eligible: cap >= {shipped_setting['cap']}, tol gg <= "
                f"{shipped_setting['gg_tol']:g}, tol gs <= {shipped_setting['gs_tol']:g}" +
                (", tol ss = 0" if "ss_tol" in settings[reference_index]
                 else "") + " "
                "(at least as strict as the Lambda-CDM example)")
            chosen_label = "selected postprocessing setting"
        reference_text = (
            f"reference: lmax_nonlimber {self.REFERENCE_CAP}, tolerances (gs, gg) = "
            f"({self.REFERENCE_PAIR[0]:g}, {self.REFERENCE_PAIR[1]:g}), the exit off"
        )
        if "ss_tol" in settings[reference_index]:
            reference_text = (
                f"reference: lmax_nonlimber {self.REFERENCE_CAP}, tolerances "
                f"(gs, gg, ss) = ({self.REFERENCE_PAIR[0]:g}, "
                f"{self.REFERENCE_PAIR[1]:g}, 0), all exits off"
            )
        header = purpose + [
            "script: tests/data_vector/nonlimber_settings_scan.py",
            f"configuration: {inputs['configuration']}, the N-random-models "
            "example as that check evaluates it",
            f"points: {inputs['archive']} (sha256 {inputs['archive_sha256']}), "
            f"{n_points} points: {n_points - n_held} drawn, {n_held} held",
            "CAMB: " + ", ".join(camb_text),
            "likelihood before the trial setters: " + ", ".join(likelihood_text),
            f"threads: {threads} OpenMP per process, {size} process(es)",
            reference_text,
            "delta chi2 = (d - d_ref)^T C^-1 (d - d_ref), C^-1 the masked "
            f"inverse covariance; '>= 0.2' counts the points at or above {self.DELTA_CHI2_LIMIT}",
            "time: one cosmolike data-vector computation after a table "
            f"refresh, mean +- standard error over the {n_points} points; "
            "reported only, the selection does not read it",
            eligible_text,
            "selection order of the eligible rows, cheapest first, as " +
            ("(cap, tol gg, tol gs, tol ss): " if "ss_tol" in settings[reference_index]
             else "(cap, tol gg, tol gs): ") + ", ".join(order_text),
        ]
        # every CosmoLike and CAMB setting of the scanned configuration, class
        # defaults included, before the trial setters change the cap and the
        # tolerances of each row
        header.extend(self.u.settings_lines(
            info=inputs["info"],
            likelihood_name=inputs["likelihood"],
        ))
        fallback = ("the smallest median delta chi2 over the points (a tie goes "
                    "to the earlier row of the order)")
        if "broad" == bank:
            fallback = ("the smallest largest delta chi2 over the points (a tie goes "
                        "to the smaller median, then to the earlier row of the order)")
        footer = [
            "rule: walk the selection order of the eligible rows and select the "
            f"first with delta chi2 < {self.DELTA_CHI2_LIMIT} at every one of the "
            f"{n_points} points; when none passes, select the eligible row with "
            f"{fallback} and warn",
            f"{chosen_label}: lmax_nonlimber "
            f"{chosen['cap']}, nonlimber_tolerance_gs {chosen['gs_tol']:g}, "
            f"nonlimber_tolerance_gg {chosen['gg_tol']:g}" +
            (f", nonlimber_tolerance_ss {chosen['ss_tol']:g}"
             if "ss_tol" in chosen else ""),
        ]
        # the warning of choose_setting (empty when a setting passes) goes into
        # the record right after the selected setting it explains
        for line in selection["warning"]:
            footer.append(line)
        # the reference-store entry of the reference rows, reused or written
        from shared_test_units.reference_store import usage_lines

        for line in usage_lines(context=store):
            footer.append(line)
        footer.append(
            f"Lambda-CDM example, the shipped MCMC setting ({class_yaml}): "
            + ", ".join(shipped_text),
        )
        # the shipped setting's errors are stated for information; they set
        # the exit status of neither sample
        if shipped_setting not in settings:
            footer.append("Lambda-CDM example setting: not one of the scanned rows")
        else:
            shipped_index = settings.index(shipped_setting)
            largest = float(deltas[:, shipped_index].max())
            footer.append(f"Lambda-CDM example setting: maximum delta chi2 {largest:.4g} "
                          f"over the {n_points} {bank} points against cap "
                          f"{self.REFERENCE_CAP} with "
                          + ("gg, gs, and ss exits off" if "ss_tol" in settings[reference_index]
                             else "both exits off"))
        # the reference itself: the STABILITY_CAP row against it (a report)
        stability_lines = self.reference_stability(
            settings=settings,
            deltas=deltas,
            held=held,
        )
        for line in stability_lines:
            footer.append(line)
        if "focused" == bank:
            # 1 when no row passes and choose_setting selected the eligible
            # row with the smallest median instead (the warning above)
            status = int(selection["chosen"] not in selection["passing"])
        self.write_record(
            header=header,
            settings=settings,
            in_use=in_use,
            deltas=deltas,
            seconds=seconds,
            held=held,
            selection=selection,
            reference_index=reference_index,
            footer=footer,
            record=record,
            example=shipped_setting,
        )
        return status


    def main(
        self,
        argv=None,  # the command-line arguments, or None for sys.argv[1:]
    ):
        """Run the scan, choose the setting and write the record, or publish one.

        Unless the project specifies a default bank, scan focused then broad
        (one call of main per sample, with --bank added). It stops after the
        focused sample when that scan fails or when its selection differs
        from the shipped MCMC setting (--apply-selection first).

        Returns:
          the process exit status: 0 for a finished scan of either sample,
          and for --apply-selection and --install-record; without --bank the
          focused status when it is not 0, 1 when the focused selection is
          not shipped, else the broad status.
        """
        parser = argparse.ArgumentParser(
            description="Scan the non-Limber early exit and cap on the "
                        "N-random-models points",
        )
        parser.add_argument(
            "--mpi",
            action="store_true",
            help="split the points over the MPI processes of mpirun",
        )
        parser.add_argument(
            "--bank",
            choices=("broad", "focused"),
            default=None,
            help="Choose a broad (postprocessing) or focused (MCMC) sample. "
                 "Omitting --bank uses the project's scan order.",
        )
        parser.add_argument(
            "--record",
            default=None,
            help="record to write (scan default chains/nonlimber_settings_scan/"
                 "nonlimber_settings_scan_focused.txt for --bank focused, "
                 "nonlimber_settings_scan.txt for --bank broad; publishing modes "
                 "use the project’s published record by default)",
        )
        parser.add_argument(
            "--install-record",
            metavar="PATH",
            default=None,
            help="no scan: copy the broad record PATH onto --record and print "
                 "whether the postprocessing choice changed",
        )
        parser.add_argument(
            "--apply-selection",
            metavar="PATH",
            default=None,
            help="no scan: report the yaml lines the MCMC setting of the focused "
                 "record PATH changes in the class yamls and every pinning yaml; "
                 "with --write-yamls write them and copy PATH onto --record "
                 "(default the published focused record)",
        )
        parser.add_argument(
            "--change-log",
            default=None,
            help="--apply-selection: tab-separated log of every yaml change "
                 "(or recommendation)",
        )
        parser.add_argument(
            "--write-yamls",
            action="store_true",
            help="--apply-selection: write the yamls and publish the record "
                 "(default: report the changes only)",
        )
        parser.add_argument(
            "--project",
            default=None,
            help="--apply-selection: project folder to write (default this "
                 "project; a copy in dry runs)",
        )
        parser.add_argument(
            "--yamls",
            default=None,
            metavar="WORKING_COPIES",
            help="--apply-selection: write the working copies of a test run "
                 "(RUN/yamls) instead; nothing is published",
        )
        parser.add_argument(
            "--recompute-references",
            action="store_true",
            help="scan: compute the reference rows again and rewrite their "
                 "reference-store entry",
        )
        if argv is None:
            argv = sys.argv[1:]
        args = parser.parse_args(argv)
        if args.install_record is not None and args.apply_selection is not None:
            parser.error("--install-record and --apply-selection are separate steps")
        if args.recompute_references and (args.install_record is not None
                                          or args.apply_selection is not None):
            parser.error("--recompute-references belongs to a scan; drop the "
                         "publishing option or --recompute-references")
        if args.install_record is not None:
            if args.bank not in (None, "broad"):
                parser.error("--install-record publishes a broad record; a focused "
                             "record is published by --apply-selection")
            target = args.record
            if target is None:
                target = self.RECORD_FILES["broad"]
            return self.install_record(source=args.install_record, target=target)
        if args.apply_selection is not None:
            project = args.project
            if project is None:
                project = os.path.dirname(self.TESTS_DIR)
            target = args.record
            if target is None:
                target = os.path.join(project, os.path.relpath(self.RECORD_FILES["focused"],
                                                               os.path.dirname(self.TESTS_DIR)))
            if args.yamls is not None and (args.write_yamls or args.project is not None):
                parser.error("--yamls writes only the working copies; drop "
                             "--write-yamls and --project")
            return self.apply_selection(source=args.apply_selection, target=target,
                                   project=project, change_log=args.change_log,
                                   write=args.write_yamls, yamls=args.yamls)
        if (args.change_log is not None or args.project is not None or args.write_yamls
                or args.yamls is not None):
            parser.error("--change-log, --project, --write-yamls and --yamls belong "
                         "to --apply-selection")
        if args.bank is None:
            args.bank = self.default_bank
        if args.bank is None:
            # the README order: the focused sample (MCMC setting), then the
            # broad one (postprocessing setting)
            if args.record is not None:
                parser.error("--record names the record of one sample; give --bank "
                             "focused or --bank broad with it")
            status = self.main(argv=[*argv, "--bank", "focused"])
            if 0 != status:
                print("No setting passes at the focused points; the broad scan "
                      "does not run.", flush=True)
                return status
            # The broad scan chooses among the settings at least as strict as
            # the shipped MCMC setting, so a new MCMC setting is shipped first.
            focused = os.path.join(self.SCAN_OUTPUT, os.path.basename(self.RECORD_FILES["focused"]))
            text = self.recorded_selection(path=focused, bank="focused")
            if text is None:
                raise ValueError(f"{focused} names no selected MCMC setting")
            likelihood = self.load_scan_inputs(bank="broad")["likelihood"]
            shipped, _ = self.read_shipped_values(likelihood_name=likelihood)
            if self.parse_selection(text) != shipped:
                print(f"The focused selection ({text}) differs from the shipped MCMC "
                      f"setting {shipped}. Run --apply-selection {focused} "
                      "--write-yamls first (as run_end_to_end.sh does), then "
                      "--bank broad.", flush=True)
                return 1
            return self.main(argv=[*argv, "--bank", "broad"])
        # a scan writes into chains/ unless --record names a file; only
        # --install-record and --apply-selection write the published records
        record = args.record
        if record is None:
            name = os.path.basename(self.RECORD_FILES[args.bank])
            record = os.path.join(self.SCAN_OUTPUT, name)
            os.makedirs(self.SCAN_OUTPUT, exist_ok=True)
        communicator = None
        rank = 0
        size = 1
        if args.mpi:
            from mpi4py import MPI

            communicator = MPI.COMM_WORLD
            rank = communicator.Get_rank()
            size = communicator.Get_size()
        else:
            # the launchers of Open MPI, MPICH, PMIx and MVAPICH set one of
            # these variables; without --mpi every process would repeat the scan
            launched = 1
            for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE",
                        "MV2_COMM_WORLD_SIZE"):
                launched = max(launched, int(os.environ.get(key, "1")))
            if 1 < launched:
                parser.error("use --mpi under mpirun, or every process repeats the scan")
        threads = required_omp_threads()

        # every check below runs before the model is built; it also moves the
        # process to ROOTDIR, the folder the yaml paths are relative to
        self.prepare_environment()
        inputs = self.load_scan_inputs(bank=args.bank)
        camb_physics = self.check_camb_physics(
            info=inputs["info"],
            configuration=inputs["configuration"],
        )
        (
            shipped,
            class_yaml,
        ) = self.read_shipped_values(likelihood_name=inputs["likelihood"])
        points = inputs["points"]
        # the stored reference rows: rank 0 opens the store and looks up the
        # entry, then every process receives it
        store = None
        store_key = None
        stored = None
        if 0 == rank:
            (
                store,
                store_key,
                stored,
            ) = self.reference_entry(
                inputs=inputs,
                recompute=args.recompute_references,
            )
        if communicator is not None:
            stored = communicator.bcast(stored, root=0)

        if 0 == rank:
            print(
                f"building the model of {inputs['example']} "
                f"({inputs['configuration']}) in {size} process(es) ...",
                flush=True,
            )
        local = {}
        failure = None
        with self.build_model(info=inputs["info"]) as model:
            like = model.likelihood[inputs["likelihood"]]
            sampled = set(model.parameterization.sampled_params())
            if sampled != set(points[0]):
                raise AssertionError(
                    "the stored points and the model sample different parameters:\n"
                    f"  only in the model: {sorted(sampled - set(points[0]))}\n"
                    f"  only in the points: {sorted(set(points[0]) - sampled)}\n"
                    "regenerate the archive with generate_frozen_reference.py "
                    "--nmodels",
                )
            recorded = {}
            for key in self.RECORDED_LIKELIHOOD_KEYS:
                if not hasattr(like, key):
                    if key in ("adopt_limber_ss", "nonlimber_tolerance_ss"):
                        continue
                    raise AttributeError(
                        f"the likelihood {inputs['likelihood']} has no {key}; "
                        f"declare it in {class_yaml}",
                    )
                recorded[key] = getattr(like, key)
            (
                ci,
                read_vector,
                precision,
                space,
            ) = self.vector_reader(model=model)
            shear_active = self.active_real_shear(like, ci, precision, space)
            production = self.production_setting(recorded, shear_active, ci)
            (
                settings,
                reference_index,
            ) = self.build_settings(
                space=space,
                shear_active=shear_active,
                production_ss=production.get("ss_tol"),
            )
            # stop before the hours of scanning when no row could be chosen;
            # every MPI process raises here alike, so none waits in the gather
            eligible_positions(
                settings=settings,
                example=example_setting(
                    shipped=shipped, shear_active="ss_tol" in settings[reference_index],
                ),
                bank=args.bank,
            )
            if stored is not None:
                # a stored reference belongs to this run's precision, mask
                # and points; check_entry stops every process alike otherwise
                from shared_test_units import reference_store

                reference_store.check_entry(
                    entry=stored,
                    precision=precision,
                    mask=reference_store.mask_from_precision(precision=precision),
                    count=len(points),
                )

            # the tolerances in use (divided by 1 + 2 (accuracyboost - 1) above
            # accuracyboost 1), read back from cosmolike for every real-space
            # setting
            in_use = None
            if "real" == space:
                in_use = []
                try:
                    for setting in settings:
                        apply_setting(ci=ci, setting=setting)
                        effective = ci.get_nonlimber_tolerance()
                        row = (float(effective[0]), float(effective[1]))
                        if "ss_tol" in setting:
                            row += (float(ci.get_nonlimber_tolerance_ss()),)
                        in_use.append(row)
                finally:
                    apply_setting(ci=ci, setting=production)

            try:
                local = self.scan_local_points(
                    model=model,
                    ci=ci,
                    read_vector=read_vector,
                    precision=precision,
                    points=points,
                    settings=settings,
                    reference_index=reference_index,
                    production=production,
                    threads=threads,
                    rank=rank,
                    size=size,
                    camb_physics=camb_physics,
                    stored=stored,
                )
            except Exception as error:
                if communicator is None:
                    raise
                # under MPI every process must reach the gather below, or the
                # others wait forever; rank 0 raises the error after it
                traceback.print_exc()
                failure = f"rank {rank}: {type(error).__name__}: {error}"

        if communicator is not None:
            gathered = communicator.gather(
                (local, failure, camb_physics),
                root=0,
            )
        else:
            gathered = [(local, failure, camb_physics)]
        status = 0
        summary_error = None
        if 0 == rank:
            try:
                status = self.summarize_scan(
                    gathered=gathered,
                    inputs=inputs,
                    settings=settings,
                    reference_index=reference_index,
                    in_use=in_use,
                    recorded=recorded,
                    space=space,
                    shipped=shipped,
                    class_yaml=class_yaml,
                    threads=threads,
                    size=size,
                    camb_physics=camb_physics,
                    record=os.path.abspath(record),
                    reference_store_use=(store, store_key, stored, precision),
                )
            except Exception:
                if communicator is None:
                    raise
                # the other processes wait in the broadcast below; they leave
                # with this error instead of waiting forever
                traceback.print_exc()
                summary_error = "rank 0 could not summarize the scan (traceback above)"
        if communicator is not None:
            # every process leaves with rank 0's verdict
            (
                status,
                summary_error,
            ) = communicator.bcast(
                (status, summary_error),
                root=0,
            )
            if summary_error is not None:
                raise RuntimeError(summary_error)
        return status


# Check whether a non-Limber reference converges with cap and radial grid.
#
# The settings scan compares candidate data vectors with a reference. This
# driver checks that reference itself by increasing its maximum non-Limber
# multipole and the radial-grid density. It uses the broad points where the
# settings-scan reference changed most and writes their covariance-weighted
# delta chi2 values. Project scripts provide the survey scan and call
# ``ReferenceConvergence.main``.

# The caps: the settings-scan reference (800), then 1.5x and 2x it, so a
# step of the cap is as large as the step 400 -> 600 -> 800 the settings
# scan already reports.
CAPS = (800, 1200, 1600)
# The radial-grid boosts: each doubles NL_Nchi. 4, 8 and 16 are the top
# of the boost scan's ladder (its reference is 8 and its finer reference
# 16), so these cells repeat the scan's best-converged grids.
BOOSTS = (4.0, 8.0, 16.0)
# The corner: the largest cap with the finest grid, the best-converged cell.
CORNER = (CAPS[-1], BOOSTS[-1])
# The cap whose cells enter the reference store (the most expensive ones).
STORED_CAP = CAPS[-1]
# The number of points: six points where the reference moved most keep a
# full run within minutes, and the record can list every value.
N_SELECTED = 6
# init_lmax_nonlimber refuses a cap below 32 (two blocks of 16 multipoles).
SMALLEST_CAP = 32
# set_nl_nchi refuses a radial-grid factor above 1024.
LARGEST_GRID_FACTOR = 1024.0

# The likelihood settings of the record, read back from the initialized
# likelihood: the MCMC settings every cell shares, and the cap, boost and
# tolerances the cells replace. lmax is the largest multipole of the C_l
# tables (Ntable.LMAX), the upper limit of the cap.
REFERENCE_RECORDED_KEYS = (
    "accuracyboost",
    "integration_accuracy",
    "nonlimber_accuracyboost",
    "nonlimber_lowrank_gg",
    "adopt_limber_gg",
    "adopt_limber_gs",
    "adopt_limber_ss",
    "lmax_nonlimber",
    "nonlimber_tolerance_gg",
    "nonlimber_tolerance_gs",
    "nonlimber_tolerance_ss",
    "nonlimber_zmax",
    "lmax",
)
RECORD_NAME = "nonlimber_reference_convergence.txt"
# The lines of the broad settings-scan record this script reads.
RECORD_POINTS_PREFIX = "# points: "
RECORD_STABILITY_PREFIX = "# reference stability: delta chi2 per point (h = held): "


class ReferenceConvergence:
    """Compare reference cap and grid cells at selected broad-sample points."""

    def __init__(
        self,
        scan,  # project settings-scan module
        project_name,  # name printed in the record
        source_file,  # path of the project wrapper
        module_doc,  # project wrapper's help text
    ):
        """Bind the reference check to one project's settings scan.

        Arguments:
          scan         = project settings-scan module.
          project_name = name printed in the record.
          source_file  = path of the project wrapper.
          module_doc   = wrapper text used for command help.
        """
        self.scan = scan
        self.project_label = project_name
        self.source_file = source_file
        self.module_doc = module_doc

    def project_name(self):
        """Return the project name supplied by the thin project wrapper."""
        return self.project_label


    def cell_text(self,
        cell,  # (cap, boost)
    ):
        """Return "cap 800, boost 4" for a cell, the form of the record."""
        return f"cap {cell[0]}, boost {cell[1]:g}"


    def read_stability_record(self,
        path,  # the broad settings-scan record
        archive_sha256,  # SHA-256 of the points archive this run loads
        held,  # (n_points,) boolean held flags of the archive
    ):
        """Read the per-point cap-600-against-cap-800 delta chi2 of the record.

        The record must name the loaded archive by its SHA-256 digest, and its
        held-point marks must agree with the archive's held flags.

        Arguments:
          path           = the broad record (scan.RECORD_FILES["broad"]).
          archive_sha256 = the digest of the archive this run loads.
          held           = the archive's held flags, one per point.

        Returns:
          float64 array (n_points,): the record's value at every point.

        Raises:
          FileNotFoundError when the record is missing;
          ValueError when the record names another archive, has no per-point
          stability line, or lists another number of points or held flags.
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"{path} is missing; run nonlimber_settings_scan.py --bank broad first",
            )
        # the summary line names the two caps the per-point values compare
        summary = (f"# reference stability: cap {self.scan.STABILITY_CAP} against the "
                   f"reference cap {self.scan.REFERENCE_CAP} ")
        record_sha256 = None
        stability = None
        has_summary = False
        with open(path) as f:
            for line in f:
                if line.startswith(summary):
                    has_summary = True
                if line.startswith(RECORD_POINTS_PREFIX):
                    # "... (sha256 <digest>), ..." -> the word after "sha256"
                    words = line.replace("(", " ").replace(")", " ").split()
                    if "sha256" in words:
                        record_sha256 = words[words.index("sha256") + 1].rstrip(",")
                if line.startswith(RECORD_STABILITY_PREFIX):
                    stability = line[len(RECORD_STABILITY_PREFIX):].split()
        if record_sha256 != archive_sha256:
            raise ValueError(
                f"{path} scores the points of archive sha256 {record_sha256}; this "
                f"run loads sha256 {archive_sha256}. Rerun nonlimber_settings_scan.py "
                "--bank broad on the current archive first",
            )
        if stability is None or not has_summary:
            raise ValueError(
                f"{path} lacks a line starting with {summary!r} or with "
                f"{RECORD_STABILITY_PREFIX!r}; rerun nonlimber_settings_scan.py --bank broad",
            )
        if len(stability) != len(held):
            raise ValueError(
                f"{path} lists {len(stability)} per-point values; the archive has "
                f"{len(held)} points",
            )
        values = np.zeros(len(stability))
        for row in range(len(stability)):
            text = stability[row]
            marked = text.endswith("h")
            if marked:
                text = text[:-1]
            if marked != bool(held[row]):
                raise ValueError(
                    f"{path}: row {row} is marked held={marked} in the record and "
                    f"held={bool(held[row])} in the archive; the rows disagree",
                )
            values[row] = float(text)
        return values


    def select_rows(self,
        values,  # (n_points,) the record's delta chi2 per point
        count,  # the number of rows to select
    ):
        """Return the rows with the largest values, largest first.

        A tie goes to the earlier row: the sort key is (-value, row), so equal
        values keep the archive order.

        Arguments:
          values = float array (n_points,), the record's delta chi2 per point.
          count  = number of rows to select, at most n_points.

        Returns:
          list of int, count rows of the archive.
        """
        keys = []
        for row in range(len(values)):
            keys.append((-float(values[row]), row))
        keys.sort()
        rows = []
        for position in range(count):
            rows.append(keys[position][1])
        return rows


    def grid_cells(self,
        settings_reference,  # (cap, boost) of the settings-scan reference
    ):
        """List the evaluated cells: the grid, cap-major, then the extra cell.

        The extra cell is the settings-scan reference when its boost (the
        example's own) is not one of BOOSTS.

        Returns:
          list of (cap, boost) tuples.
        """
        cells = []
        for cap in CAPS:
            for boost in BOOSTS:
                cells.append((cap, boost))
        if settings_reference not in cells:
            cells.append(settings_reference)
        return cells


    def check_cells(self,
        cells,  # list of (cap, boost)
        table_lmax,  # the likelihood's lmax (Ntable.LMAX)
        accuracy_boost,  # the likelihood's accuracyboost
    ):
        """Refuse a cell the compiled setters would reject, before any setter runs.

        init_lmax_nonlimber accepts 32 <= cap <= Ntable.LMAX and
        set_nl_nchi accepts a radial-grid factor (accuracyboost x boost,
        rounded up to a power of two) of at most 1024; both stop the process
        with exit(1) otherwise. Checking in Python first gives an error
        message instead of a dead MPI process.

        Arguments:
          cells          = list of (cap, boost) tuples.
          table_lmax     = the likelihood's lmax (Ntable.LMAX), the largest
                           allowed cap.
          accuracy_boost = the likelihood's accuracyboost, which multiplies the
                           boost in the radial-grid factor.

        Raises:
          ValueError naming the cell, the value and the allowed range.
        """
        # Cap and radial-grid limits are checked before a native allocation can exceed
        # its supported table.
        for cap, boost in cells:
            if cap < SMALLEST_CAP or cap > table_lmax:
                raise ValueError(
                    f"cap {cap} is outside {SMALLEST_CAP} .. lmax = {table_lmax} "
                    "(Ntable.LMAX); raise the likelihood's lmax or drop the cap",
                )
            factor = accuracy_boost * boost
            rounded = 1.0
            if factor > 1.0:
                rounded = 2.0 ** math.ceil(math.log2(factor))
            if rounded > LARGEST_GRID_FACTOR:
                raise ValueError(
                    f"boost {boost:g} at accuracyboost {accuracy_boost:g} gives the "
                    f"radial-grid factor {rounded:g} > {LARGEST_GRID_FACTOR:g}",
                )


    def apply_cell(self,
        ci,  # the project's compiled interface
        cell,  # (cap, boost)
    ):
        """Send one cell to cosmolike: every early exit off, the boost, then the cap.

        The gg and gs tolerances are always set to 0. When the compiled
        interface has init_nonlimber_tolerance_ss, the cosmic-shear tolerance
        is set to 0 too and read back.

        The boost and the cap setters both draw a new table nonce, so every
        cosmolike table rebuilds at the next data-vector request.

        Arguments:
          ci   = the project's compiled interface.
          cell = (cap, boost): lmax_nonlimber and nonlimber_accuracyboost.

        Returns:
          nothing; cosmolike's global non-Limber settings change.

        Raises:
          AssertionError when the cosmic-shear tolerance reads back nonzero.
        """
        ci.init_nonlimber_tolerance(
            gg_tol=0.0,
            gs_tol=0.0,
        )
        if hasattr(ci, "init_nonlimber_tolerance_ss"):
            ci.init_nonlimber_tolerance_ss(ss_tol=0.0)
            if ci.get_nonlimber_tolerance_ss() != 0.0:
                raise AssertionError("Reference cell retained a shear early exit")
        ci.init_nonlimber_accuracy_boost(nonlimber_boost=cell[1])
        ci.init_lmax_nonlimber(lmax=cell[0])


    def apply_production(self,
        ci,  # the project's compiled interface
        production,  # {"cap", "boost", "gg_tol", "gs_tol"}, optional "ss_tol"
    ):
        """Send the likelihood's own cap, boost and tolerances back to cosmolike.

        The gg and gs tolerances are always restored. The cosmic-shear
        tolerance is restored only when production has "ss_tol" and the
        compiled interface has init_nonlimber_tolerance_ss. The cap goes last.

        Arguments:
          ci         = the project's compiled interface.
          production = dict with "cap", "boost", "gg_tol" and "gs_tol", the
                       likelihood's own values, and optionally "ss_tol", its
                       cosmic-shear tolerance.

        Returns:
          nothing; cosmolike's global non-Limber settings change.
        """
        ci.init_nonlimber_tolerance(
            gg_tol=production["gg_tol"],
            gs_tol=production["gs_tol"],
        )
        if "ss_tol" in production and hasattr(ci, "init_nonlimber_tolerance_ss"):
            ci.init_nonlimber_tolerance_ss(ss_tol=production["ss_tol"])
        ci.init_nonlimber_accuracy_boost(nonlimber_boost=production["boost"])
        ci.init_lmax_nonlimber(lmax=production["cap"])


    def vector_at(self,
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        cell,  # (cap, boost)
    ):
        """Set one cell and return the data vector of the loaded cosmology.

        Arguments:
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory
                        vector.
          cell        = (cap, boost).

        Returns:
          float64 array (n_data,), masked entries 0.

        Raises:
          AssertionError when the vector is not finite.
        """
        self.apply_cell(
            ci=ci,
            cell=cell,
        )
        vector = np.array(read_vector(), dtype="float64")
        if not np.isfinite(vector).all():
            raise AssertionError(f"{self.cell_text(cell)}: the data vector is not finite")
        return vector


    def check_tolerances(self,
        ci,  # the project's compiled interface
        cells,  # list of (cap, boost)
        production=None,  # restore these controls after the readback sweep
    ):
        """Read back the early-exit tolerances in use at every cell.

        The cells must differ only in cap and radial grid, so the tolerances
        in use must be 0 (the exit off) at every cell.

        Arguments:
          ci    = the project's compiled interface.
          cells = list of (cap, boost) tuples.

        Returns:
          the record line of the check.

        Raises:
          AssertionError naming the cell whose tolerances are not 0.
        """
        try:
            for cell in cells:
                self.apply_cell(ci=ci, cell=cell)
                gg_tol, gs_tol = ci.get_nonlimber_tolerance()
                if 0.0 != float(gg_tol) or 0.0 != float(gs_tol):
                    raise AssertionError(
                        f"{self.cell_text(cell)}: tolerances in use (gg, gs) = "
                        f"({gg_tol}, {gs_tol}), required (0, 0)",
                    )
                if (hasattr(ci, "get_nonlimber_tolerance_ss")
                        and float(ci.get_nonlimber_tolerance_ss()) != 0.0):
                    raise AssertionError(f"{self.cell_text(cell)}: shear early exit stayed on")
        finally:
            if production is not None:
                self.apply_production(ci=ci, production=production)
        return "early-exit tolerances in use (gg, gs, ss when exposed) = 0 at every cell, read back"


    def check_leftover_state(self,
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
    ):
        """Evaluate the smallest cell, then the corner, then the smallest again.

        Arguments:
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory
                        vector.

        Returns:
          the record line of the check.

        Raises:
          AssertionError when the two vectors of the smallest cell differ in
          any bit (a table kept the corner's cap or grid), or when the corner
          vector equals them (the setters did not force a rebuild).
        """

        # The A/B/A sequence tests whether native setters clear prior table state.
        smallest = (CAPS[0], BOOSTS[0])
        first = self.vector_at(
            ci=ci,
            read_vector=read_vector,
            cell=smallest,
        )
        other = self.vector_at(
            ci=ci,
            read_vector=read_vector,
            cell=CORNER,
        )

        # The return to the smallest cell is the check for leaked native table state.
        again = self.vector_at(
            ci=ci,
            read_vector=read_vector,
            cell=smallest,
        )

        # The first and last vectors must match; the corner must differ.
        if np.array_equal(first, other):
            raise AssertionError(
                f"the corner ({self.cell_text(CORNER)}) gave the vector of "
                f"{self.cell_text(smallest)} bit for bit: the setters did not rebuild",
            )
        if not np.array_equal(first, again):
            largest = float(np.max(np.abs(first - again)))
            raise AssertionError(
                f"A/B/A: {self.cell_text(smallest)} after the corner differs from its "
                f"first vector by up to {largest:.3e}: a cached table keeps the "
                "corner's cap or grid, so the check is not valid",
            )
        return (f"A/B/A at the first point: {self.cell_text(smallest)}, then "
                f"{self.cell_text(CORNER)}, then {self.cell_text(smallest)}: the two vectors "
                "of the smallest cell are identical bit for bit; the corner differs")


    def check_applied(self,
        model,  # the Cobaya model, after one evaluation
        ci,  # the project's compiled interface
        threads,  # the requested OpenMP threads
        camb_physics,  # dict of checked CAMB settings, completed here
    ):
        """Check the OpenMP team and the N_eff CAMB applied; add N_eff to the record.

        Arguments:
          model        = the Cobaya model, after one evaluation (CAMB has run).
          ci           = the project's compiled interface.
          threads      = the requested OpenMP threads (OMP_NUM_THREADS).
          camb_physics = dict of the checked CAMB settings of the record.

        Raises:
          AssertionError when either differs from the requested value.

        Side effects:
          adds the key "N_eff applied" to camb_physics.
        """
        # CDLL opens the library already loaded, so this is the OpenMP team
        # in use
        native = omp_max_threads(CDLL(ci.__file__))
        if native != threads:
            raise AssertionError(
                f"cosmolike runs {native} OpenMP threads, OMP_NUM_THREADS asks {threads}",
            )
        # the first return value (CAMB's results object) is not needed
        unused_results, transfer = model.theory["camb.transfers"].get_CAMB_transfers()
        neff = float(transfer.Params.N_eff)
        required = self.scan.REQUIRED_CAMB_PHYSICS["nnu"]
        if not abs(neff - required) <= 1e-6:
            raise AssertionError(f"CAMB ran with N_eff = {neff}, the run requires {required}")
        camb_physics["N_eff applied"] = round(neff, 6)


    def _scan_point_impl(self,
        model,  # the Cobaya model of the example
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        point,  # {sampled name: value}
        cells,  # list of (cap, boost), the evaluation order
        production,  # the likelihood's own settings
        threads,  # OpenMP threads of the timed calls
        first,  # True at the first point of the process: the A/B/A check
        stored,  # {cell: stored vector of this point} for the stored cells
    ):
        """Evaluate one point with Cobaya once, then every cell without CAMB.

        Arguments:
          model       = the Cobaya model of the example.
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory
                        vector.

          point       = dict {sampled parameter name: value}.
          cells       = list of (cap, boost), the evaluation order.
          production  = dict with "cap", "boost", "gg_tol" and "gs_tol", the
                        likelihood's own values, and optionally "ss_tol", its
                        cosmic-shear tolerance (main always supplies it).
                        apply_production restores "ss_tol" only when the
                        interface has init_nonlimber_tolerance_ss.
          stored      = {cell: vector of this point} for the cells read from
                        the reference store; these cells are not computed.

          threads     = OpenMP threads of the timed calls.
          first       = True at the first point of this process: run the A/B/A
                        check.

        Returns:
          (vectors, seconds, abba): {cell: float64 (n_data,)}; {cell: time of
          one data-vector computation [s], NaN when stored}; the A/B/A record
          line, or None after the first point.

        Raises:
          AssertionError when a vector is not finite, when the A/B/A check
          fails, or when the likelihood's settings, restored after the cells,
          do not give back the Cobaya vector bit for bit.
        """
        # the full evaluation (CAMB, then the likelihood) at the likelihood's
        # own settings; it loads the cosmology every cell below reuses
        self.apply_production(
            ci=ci,
            production=production,
        )
        self.scan.evaluate_point(
            model=model,
            point=point,
        )
        cobaya_vector = np.array(read_vector(), dtype="float64")
        abba = None
        if first:
            abba = self.check_leftover_state(
                ci=ci,
                read_vector=read_vector,
            )
        vectors = {}
        seconds = {}
        for cell in cells:
            if cell in stored:
                vectors[cell] = np.array(stored[cell], dtype="float64")
                seconds[cell] = np.nan
                continue
            self.apply_cell(
                ci=ci,
                cell=cell,
            )
            # some libraries reset the OpenMP team; every timed call starts
            # from the same thread count
            ci.set_omp_threads(n=threads)
            start = time.perf_counter()
            vector = read_vector()
            seconds[cell] = time.perf_counter() - start
            vectors[cell] = np.array(vector, dtype="float64")
            if not np.isfinite(vectors[cell]).all():
                raise AssertionError(f"{self.cell_text(cell)}: non-finite vector at {point}")
        self.apply_production(
            ci=ci,
            production=production,
        )
        returned = np.array(read_vector(), dtype="float64")
        if not np.array_equal(returned, cobaya_vector):
            raise AssertionError(
                f"the likelihood's settings {production}, restored, gave another "
                f"vector than the Cobaya evaluation at {point}: the setter path "
                "does not reproduce the likelihood",
            )
        return vectors, seconds, abba


    def scan_point(self, model, ci, read_vector, point, cells, production,
            threads, first, stored):
        """Restore the likelihood's controls after any failed reference cell."""
        try:
            return self._scan_point_impl(model, ci, read_vector, point,
                cells, production, threads, first, stored)
        finally:
            self.apply_production(ci=ci, production=production)


    def delta_chi2(self,
        first,  # float64 (n_data,)
        second,  # float64 (n_data,)
        precision,  # (n_data, n_data) masked inverse covariance
    ):
        """Return (first - second)^T C^-1 (first - second).

        Arguments:
          first, second = float64 data vectors (n_data,).
          precision     = (n_data, n_data) masked inverse covariance C^-1.

        Returns:
          float, the delta chi2 of the two vectors.
        """
        difference = first - second
        return float(difference @ precision @ difference)


    def reference_key(self,
        store,  # the reference-store context
        inputs,  # the return value of scan.load_scan_inputs
        points,  # the selected points, in evaluation order
        cell,  # (cap, boost)
    ):
        """Return the store key of one stored cell.

        The key parts are those of the settings scan's reference: the resolved
        likelihood block (every class default filled), the CAMB extra_args,
        the selected points and the physics digest. In the block, the cell
        replaces these values:
          - lmax_nonlimber and nonlimber_accuracyboost = the cell's cap and
            boost;
          - nonlimber_tolerance_gg and _gs = 0;
          - nonlimber_tolerance_ss = 0, only when the block has that key.

        Arguments:
          store  = the reference-store context of reference_store.open_store.
          inputs = the return value of scan.load_scan_inputs.
          points = list of the selected points ({name: value}), in evaluation
                   order.
          cell   = (cap, boost) of the stored cell.

        Returns:
          the store key of reference_store.reference_key (a dict; its
          "reason" says whether a stored entry matches).
        """
        # The reference key includes the selected cap and resolved physics for this
        # cell.
        from copy import deepcopy
        from cobaya.input import update_info
        from shared_test_units import reference_store

        resolved = update_info(deepcopy(inputs["info"]))
        block = resolved["likelihood"][inputs["likelihood"]]
        block["lmax_nonlimber"] = cell[0]
        block["nonlimber_accuracyboost"] = cell[1]
        block["nonlimber_tolerance_gg"] = 0.0
        block["nonlimber_tolerance_gs"] = 0.0
        if "nonlimber_tolerance_ss" in block:
            block["nonlimber_tolerance_ss"] = 0.0
        setting = {
            "likelihood": block,
            "camb": resolved["theory"]["camb"]["extra_args"],
        }
        physics = reference_store.physics_digest(
            info=resolved,
            cocoa_root=store["cocoa_root"],
        )
        return reference_store.reference_key(
            context=store,
            name=(f"nonlimber_reference_convergence/{inputs['example']}/"
                  f"{inputs['likelihood']}/cap{cell[0]}_boost{cell[1]:g}"),
            setting=setting,
            points=points,
            physics_sha256=physics,
        )


    def score_column(self,
        results,  # {point position: ({cell: vector}, {cell: seconds})}
        first,  # (cap, boost)
        second,  # (cap, boost)
        precision,  # (n_data, n_data) masked inverse covariance
    ):
        """Return delta chi2 (first, second) at every selected point.

        Arguments:
          results   = {point position: ({cell: vector}, {cell: seconds})}.
          first     = (cap, boost) of the first cell.
          second    = (cap, boost) of the second cell.
          precision = (n_data, n_data) masked inverse covariance C^-1.

        Returns:
          float64 array (n_selected,), in the order of the selected rows.
        """
        values = np.zeros(len(results))
        for index in range(len(results)):
            vectors = results[index][0]
            values[index] = self.delta_chi2(
                first=vectors[first],
                second=vectors[second],
                precision=precision,
            )
        return values


    def peak_memory_gb(self):
        """Return the peak resident memory of this process so far [GB].

        getrusage reports ru_maxrss in bytes on macOS and in kilobytes on
        Linux.
        """
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if "darwin" == sys.platform:
            return peak / 1e9
        return peak * 1024.0 / 1e9


    def value_columns(self,
        values,  # (n_selected,) delta chi2 per point
    ):
        """Return the table cells "max | median | v_1 | ... | v_K" (4 digits)."""
        cells = [f"{float(np.max(values)):.4g}", f"{float(np.median(values)):.4g}"]
        for value in values:
            cells.append(f"{float(value):.4g}")
        return " | ".join(cells)


    def write_record(self,
        header,  # list of header lines
        rows,  # the selected archive rows, the column order
        corner_rows,  # list of (cell, (n_selected,) delta chi2 against the corner)
        step_rows,  # list of (axis, fixed, step, (n_selected,) delta chi2)
        footer,  # list of lines after the tables
        record,  # path of the record
    ):
        """Print the two tables and write the record (the file is rewritten).

        Arguments:
          header      = list of header lines; each is written after "# ".
          rows        = the selected archive rows, the order of the value
                        columns.
          corner_rows = list of (cell, (n_selected,) delta chi2 against the
                        corner).
          step_rows   = list of (axis, fixed value, step, (n_selected,) delta
                        chi2), one per step along the cap or the boost axis.
          footer      = list of lines after the tables; each is written after
                        "# ".
          record      = path of the record.
        """

        # Column titles preserve the archived point order across both tables.
        row_titles = []
        for row in rows:
            row_titles.append(f"row {row}")

        # The first table compares every cell with the strict corner.
        lines = []
        for line in header:
            lines.append("# " + line)
        lines.append("")
        lines.append(f"| cap | boost | against the corner: max | median | "
                     f"{' | '.join(row_titles)} |")
        lines.append("|---" * (4 + len(rows)) + "|")
        for cell, values in corner_rows:
            lines.append(f"| {cell[0]} | {cell[1]:g} | {self.value_columns(values)} |")

        # The second table isolates cap and boost changes along each axis.
        lines.append("")
        lines.append(f"| axis | at | step | max | median | {' | '.join(row_titles)} |")
        lines.append("|---" * (5 + len(rows)) + "|")
        for axis, fixed, step, values in step_rows:
            lines.append(f"| {axis} | {fixed} | {step} | {self.value_columns(values)} |")
        lines.append("")

        # The footer and saved file carry the same verdict printed to the terminal.
        for line in footer:
            lines.append("# " + line)
        text = "\n".join(lines) + "\n"
        print(text, flush=True)
        os.makedirs(os.path.dirname(record), exist_ok=True)
        with open(record, "w") as f:
            f.write(text)
        print(f"record written: {record}", flush=True)


    def summarize(self,
        gathered,  # one (results, failure, A/B/A line, CAMB settings) per process
        inputs,  # the return value of scan.load_scan_inputs
        selection,  # dict: "rows", "values", "record", "record_sha256"
        cells,  # the evaluated cells
        settings_reference,  # (cap, boost) of the settings-scan reference
        precision,  # (n, n) masked inverse covariance
        store_use,  # (store, keys, stored) of the stored cells
        context,  # dict of the header facts: recorded, tolerance_line, ...
    ):
        """Score the cells, store the largest-cap cells and write the record (rank 0).

        Arguments:
          gathered           = list with one (results, failure, A/B/A line,
                               CAMB settings) per process; failure = None or
                               the error text of the process.
          inputs             = the return value of scan.load_scan_inputs.
          selection          = dict with "rows", "values", "record" and
                               "record_sha256" of the point rule.
          cells              = list of the evaluated (cap, boost) cells.
          settings_reference = (cap, boost) of the settings-scan reference.
          precision          = (n_data, n_data) masked inverse covariance C^-1.

          store_use          = (store, keys, stored): the store context, the
                               store key and the stored entry (or None) of
                               each stored cell.
          context            = dict of the header facts: camb_physics,
                               recorded, tolerance_line, cap_line, space,
                               threads, size and record.

        Raises:
          RuntimeError when a process failed or a point has no result.

        Side effects:
          saves the stored cells this run computed into the reference store;
          writes and prints the record; prints the times.
        """
        from shared_test_units import reference_store

        rows = selection["rows"]
        n_selected = len(rows)
        results = {}
        abba_line = None
        camb_physics = context["camb_physics"]
        for part in gathered:
            (
                part_results,
                part_failure,
                part_abba,
                part_physics,
            ) = part
            if part_failure is not None:
                raise RuntimeError(f"the run failed: {part_failure}")
            results.update(part_results)
            if part_abba is not None:
                abba_line = part_abba
                camb_physics = part_physics
        if len(results) != n_selected:
            raise RuntimeError(f"{n_selected - len(results)} points have no result")

        # Step 1: the cells against the corner (the corner itself scores 0 and
        # is left out), then the steps along each axis.
        corner_rows = []
        for cell in cells:
            if CORNER == cell:
                continue
            values = self.score_column(
                results=results,
                first=cell,
                second=CORNER,
                precision=precision,
            )
            corner_rows.append((cell, values))
        step_rows = []
        for boost in BOOSTS:
            for position in range(len(CAPS) - 1):
                low = (CAPS[position], boost)
                high = (CAPS[position + 1], boost)
                values = self.score_column(
                    results=results,
                    first=low,
                    second=high,
                    precision=precision,
                )
                step_rows.append((
                    "cap",
                    f"boost {boost:g}",
                    f"{low[0]} -> {high[0]}",
                    values,
                ))
        for cap in CAPS:
            for position in range(len(BOOSTS) - 1):
                low = (cap, BOOSTS[position])
                high = (cap, BOOSTS[position + 1])
                values = self.score_column(
                    results=results,
                    first=low,
                    second=high,
                    precision=precision,
                )
                step_rows.append((
                    "boost",
                    f"cap {cap}",
                    f"{low[1]:g} -> {high[1]:g}",
                    values,
                ))

        # Step 2: the stored cells computed in this run enter the store.
        store, keys, stored = store_use
        mask = reference_store.mask_from_precision(precision=precision)
        for cell in keys:
            if stored[cell] is None:
                vectors = []
                for index in range(n_selected):
                    vectors.append(results[index][0][cell])
                reference_store.save(
                    context=store,
                    key=keys[cell],
                    vectors=np.vstack(vectors),
                    precision=precision,
                    mask=mask,
                )

        # Step 3: the "converged?" lines: the last step of each axis, at every
        # value of the other axis; numbers only.
        last_cap = []
        for boost in BOOSTS:
            values = self.score_column(
                results=results,
                first=(CAPS[-2], boost),
                second=(CAPS[-1], boost),
                precision=precision,
            )
            last_cap.append(f"boost {boost:g}: max {float(np.max(values)):.4g}, "
                            f"median {float(np.median(values)):.4g}")
        last_boost = []
        for cap in CAPS:
            values = self.score_column(
                results=results,
                first=(cap, BOOSTS[-2]),
                second=(cap, BOOSTS[-1]),
                precision=precision,
            )
            last_boost.append(f"cap {cap}: max {float(np.max(values)):.4g}, "
                              f"median {float(np.median(values)):.4g}")
        reference_values = self.score_column(
            results=results,
            first=settings_reference,
            second=CORNER,
            precision=precision,
        )

        # Step 4: the record.
        camb_text = []
        for key in camb_physics:
            camb_text.append(f"{key} {camb_physics[key]}")
        likelihood_text = []
        for key in context["recorded"]:
            likelihood_text.append(f"{key} {context['recorded'][key]}")
        selected_text = []
        for position in range(n_selected):
            row = rows[position]
            selected_text.append(f"row {row} ({selection['values'][row]:.4g})")
        cap_text = []
        for cap in CAPS:
            cap_text.append(f"{cap}")
        boost_text = []
        for boost in BOOSTS:
            boost_text.append(f"{boost:g}")
        n_points = len(inputs["points"])
        header = [
            f"non-Limber reference convergence: {self.project_name()} {inputs['example']} "
            f"({context['space']} space): cap and radial grid of the settings-scan "
            "reference",
            "script: tests/data_vector/nonlimber_reference_convergence.py",
            f"configuration: {inputs['configuration']}, the N-random-models example",
            f"points: {inputs['archive']} (sha256 {inputs['archive_sha256']}), "
            f"{n_points} broad points; rows counted from 0",
            f"rule: the {n_selected} rows with the largest cap-{self.scan.STABILITY_CAP}-against-"
            f"cap-{self.scan.REFERENCE_CAP} delta chi2 of {selection['record']} (sha256 "
            f"{selection['record_sha256']}, per-point reference-stability line); a tie "
            "goes to the earlier row",
            "selected rows (record value): " + ", ".join(selected_text),
            "CAMB: " + ", ".join(camb_text),
            "likelihood (the MCMC settings every cell shares, read back; each cell "
            "replaces the cap, the boost and the tolerances): " + ", ".join(likelihood_text),
            context["tolerance_line"],
            context["cap_line"],
            f"grid: lmax_nonlimber {', '.join(cap_text)} x nonlimber_accuracyboost "
            f"{', '.join(boost_text)}, both early exits off; corner {self.cell_text(CORNER)}",
            "the boost sets only the radial grid, NL_Nchi = 511 m + 1 with m = "
            "accuracyboost x boost rounded up to a power of two (cosmolike set_nl_nchi)",
            f"threads: {context['threads']} OpenMP per process, "
            f"{context['size']} process(es)",
            "delta chi2 (a, b) = (d_a - d_b)^T C^-1 (d_a - d_b), C^-1 the masked "
            "inverse covariance; values with 4 significant digits",
            abba_line,
        ]
        footer = [
            f"settings-scan reference ({self.cell_text(settings_reference)}, the example's "
            f"boost) against the corner: max {float(np.max(reference_values)):.4g}, "
            f"median {float(np.median(reference_values)):.4g}",
            f"converged? cap axis, last step {CAPS[-2]} -> {CAPS[-1]}: "
            + "; ".join(last_cap) + "; reported, no limit applied",
            f"converged? boost axis, last step {BOOSTS[-2]:g} -> {BOOSTS[-1]:g}: "
            + "; ".join(last_boost) + "; reported, no limit applied",
        ]
        footer.extend(reference_store.usage_lines(context=store))
        self.write_record(
            header=header,
            rows=rows,
            corner_rows=corner_rows,
            step_rows=step_rows,
            footer=footer,
            record=context["record"],
        )

        # Step 5: the times, printed only (they change with the machine load).
        print("time of one data-vector computation per cell [ms], mean over the "
              "points this run computed:", flush=True)
        for cell in cells:
            times = []
            for index in range(n_selected):
                times.append(results[index][1][cell])
            times = np.array(times)
            if np.isnan(times).all():
                print(f"  {self.cell_text(cell)}: stored, not timed", flush=True)
                continue
            print(f"  {self.cell_text(cell)}: {1000.0 * np.nanmean(times):.1f}", flush=True)


    def _dry_run_impl(self,
        model,  # the Cobaya model of the example
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        point,  # the first selected point
        cells,  # the evaluated cells
        production,  # the likelihood's own settings
        threads,  # OpenMP threads
        camb_physics,  # dict of checked CAMB settings
        n_selected,  # number of selected points
    ):
        """Check every cell and time one evaluation of each at one point.

        Steps: the Cobaya evaluation at the likelihood's settings, the run-time
        checks (OpenMP team, N_eff), the A/B/A check, one untimed pass over the
        cells (each accepted by the setters, each vector finite), one timed
        pass, then the likelihood's settings restored and compared with the
        Cobaya vector bit for bit. Nothing is written.

        Arguments:
          model        = the Cobaya model of the example.
          ci           = the project's compiled interface.
          read_vector  = zero-argument function returning the masked theory
                         vector.

          point        = dict {sampled parameter name: value}, the first
                         selected point.
          cells        = list of the evaluated (cap, boost) cells.
          production   = dict with "cap", "boost", "gg_tol" and "gs_tol", the
                         likelihood's own values, and optionally "ss_tol", its
                         cosmic-shear tolerance (main always supplies it).
                         apply_production restores "ss_tol" only when the
                         interface has init_nonlimber_tolerance_ss.

          threads      = OpenMP threads.
          camb_physics = dict of the checked CAMB settings; check_applied adds
                         "N_eff applied".
          n_selected   = number of selected points, for the run-time estimate.

        Raises:
          AssertionError from the checks, or when the restored settings do not
          give back the Cobaya vector bit for bit.
        """
        start = time.perf_counter()
        self.apply_production(
            ci=ci,
            production=production,
        )
        self.scan.evaluate_point(
            model=model,
            point=point,
        )
        cobaya_seconds = time.perf_counter() - start
        cobaya_vector = np.array(read_vector(), dtype="float64")
        self.check_applied(
            model=model,
            ci=ci,
            threads=threads,
            camb_physics=camb_physics,
        )
        print(f"N_eff applied by CAMB: {camb_physics['N_eff applied']}", flush=True)
        abba_start = time.perf_counter()
        print(self.check_leftover_state(ci=ci, read_vector=read_vector), flush=True)
        abba_seconds = time.perf_counter() - abba_start
        for cell in cells:
            self.vector_at(
                ci=ci,
                read_vector=read_vector,
                cell=cell,
            )
            print(f"  accepted: {self.cell_text(cell)} (finite vector)", flush=True)
        timing = {}
        for cell in cells:
            self.apply_cell(
                ci=ci,
                cell=cell,
            )
            ci.set_omp_threads(n=threads)
            start = time.perf_counter()
            read_vector()
            timing[cell] = time.perf_counter() - start
        self.apply_production(
            ci=ci,
            production=production,
        )
        returned = np.array(read_vector(), dtype="float64")
        if not np.array_equal(returned, cobaya_vector):
            raise AssertionError("the likelihood's settings, restored, gave another "
                                 "vector than the Cobaya evaluation")
        print(f"first point: Cobaya evaluation (CAMB + likelihood) {cobaya_seconds:.2f} s; "
              f"A/B/A check {abba_seconds:.2f} s", flush=True)
        per_point = cobaya_seconds
        for cell in cells:
            per_point = per_point + timing[cell]
            ratio = timing[cell] / timing[(CAPS[0], BOOSTS[0])]
            print(f"  {self.cell_text(cell)}: {1000.0 * timing[cell]:.1f} ms, "
                  f"{ratio:.2f} x {self.cell_text((CAPS[0], BOOSTS[0]))}", flush=True)
        # every cell computed (no stored cell), plus one A/B/A per process
        for size in (1, 2):
            share = math.ceil(n_selected / size)
            estimate = share * per_point + abba_seconds
            print(f"estimate with {size} process(es) of {threads} threads: "
                  f"{share} points each, about {estimate / 60.0:.1f} min after the "
                  "model build", flush=True)
        print(f"peak resident memory of this process: {self.peak_memory_gb():.2f} GB "
              "(the corner sets it; each MPI process needs about as much)", flush=True)
        print("dry run: nothing written", flush=True)


    def dry_run(self, model, ci, read_vector, point, cells, production,
            threads, camb_physics, n_selected):
        """Restore the likelihood's controls after a failed dry-run cell."""
        try:
            return self._dry_run_impl(model, ci, read_vector, point, cells,
                production, threads, camb_physics, n_selected)
        finally:
            self.apply_production(ci=ci, production=production)


    def main(self):
        """Run the convergence check (or the dry run).

        Returns:
          the exit status: 0 once every point has a result (no limit applied).
        """
        parser = argparse.ArgumentParser(description=self.module_doc.split("\n")[0])
        parser.add_argument("--output-dir", default=None,
                            help="folder of the record (default "
                                 "chains/nonlimber_reference_convergence)")
        parser.add_argument("--recompute-references", action="store_true",
                            help=f"compute the cap-{STORED_CAP} cells again")
        parser.add_argument("--dry-run", action="store_true",
                            help="check every cell and time each at the first "
                                 "point; write nothing")
        parser.add_argument("--mpi", action="store_true",
                            help="split the points over the MPI processes of mpirun")
        args = parser.parse_args()
        output_dir = args.output_dir
        if output_dir is None:
            output_dir = os.path.join(os.path.dirname(self.scan.TESTS_DIR), "chains",
                                      "nonlimber_reference_convergence")
        record = os.path.join(os.path.abspath(output_dir), RECORD_NAME)
        if args.dry_run and args.mpi:
            parser.error("--dry-run runs in one process; drop --mpi")
        communicator = None
        rank = 0
        size = 1
        if args.mpi:
            from mpi4py import MPI

            communicator = MPI.COMM_WORLD
            rank = communicator.Get_rank()
            size = communicator.Get_size()
        else:
            # the launchers of Open MPI, MPICH, PMIx and MVAPICH set one of
            # these; without --mpi every process would repeat the run
            for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE",
                        "MV2_COMM_WORLD_SIZE"):
                if 1 < int(os.environ.get(key, "1")):
                    parser.error("use --mpi under mpirun")
        threads = required_omp_threads()

        # Step 1: the configuration, the broad points, the CAMB physics check
        # (golden rule 13) and the point rule, before the model is built.
        self.scan.prepare_environment()
        inputs = self.scan.load_scan_inputs(bank="broad")
        camb_physics = self.scan.check_camb_physics(
            info=inputs["info"],
            configuration=inputs["configuration"],
        )
        record_path = self.scan.RECORD_FILES["broad"]
        values = self.read_stability_record(
            path=record_path,
            archive_sha256=inputs["archive_sha256"],
            held=inputs["held"],
        )
        rows = self.select_rows(
            values=values,
            count=N_SELECTED,
        )
        points = []
        for row in rows:
            points.append(inputs["points"][row])
        selection = {
            "rows": rows,
            "values": values,
            "record": self.scan.project_relative(record_path),
            "record_sha256": self.scan.sha256_of_file(record_path),
        }
        if 0 == rank:
            for row in rows:
                print(f"selected row {row}: record delta chi2 {values[row]:.4g}", flush=True)

        # Step 2: the stored cells; rank 0 looks them up, every process
        # receives them.
        stored_cells = []
        for boost in BOOSTS:
            stored_cells.append((STORED_CAP, boost))
        store = None
        keys = {}
        stored = {}
        for cell in stored_cells:
            stored[cell] = None
        if 0 == rank:
            from shared_test_units import reference_store

            store = reference_store.open_store(
                tests_dir=self.scan.TESTS_DIR,
                producer=os.path.abspath(self.source_file),
                recompute=args.recompute_references,
            )
            for cell in stored_cells:
                keys[cell] = self.reference_key(
                    store=store,
                    inputs=inputs,
                    points=points,
                    cell=cell,
                )
                stored[cell] = reference_store.lookup(context=store, key=keys[cell])
                print(f"reference store, {self.cell_text(cell)}: {keys[cell]['reason']}",
                      flush=True)
        if communicator is not None:
            # bcast sends rank 0's dict to every process; on the other ranks it
            # replaces their own dict, which holds None for every cell
            stored = communicator.bcast(stored, root=0)

        # Step 3: the model, the settings every cell shares and the checks.
        local = {}
        failure = None
        abba_line = None
        with self.scan.build_model(info=inputs["info"]) as model:
            like = model.likelihood[inputs["likelihood"]]
            sampled = set(model.parameterization.sampled_params())
            if sampled != set(points[0]):
                raise AssertionError(
                    "the stored points and the model sample different parameters: "
                    f"only in the model {sorted(sampled - set(points[0]))}, only in "
                    f"the points {sorted(set(points[0]) - sampled)}",
                )
            recorded = {}
            for key in REFERENCE_RECORDED_KEYS:
                if not hasattr(like, key):
                    raise AttributeError(
                        f"the likelihood {inputs['likelihood']} has no {key}",
                    )
                recorded[key] = getattr(like, key)
            production = {
                "cap": int(recorded["lmax_nonlimber"]),
                "boost": float(recorded["nonlimber_accuracyboost"]),
                "gg_tol": float(recorded["nonlimber_tolerance_gg"]),
                "gs_tol": float(recorded["nonlimber_tolerance_gs"]),
                "ss_tol": float(recorded["nonlimber_tolerance_ss"]),
            }
            # the settings scan's reference: cap REFERENCE_CAP at the example's
            # own boost (it scans only the cap and the tolerances)
            settings_reference = (self.scan.REFERENCE_CAP, production["boost"])
            cells = self.grid_cells(settings_reference=settings_reference)
            self.check_cells(
                cells=cells,
                table_lmax=int(recorded["lmax"]),
                accuracy_boost=float(recorded["accuracyboost"]),
            )
            cap_line = (f"caps checked before the setters: {SMALLEST_CAP} <= cap <= lmax "
                        f"= {int(recorded['lmax'])} (Ntable.LMAX, the init_lmax_nonlimber "
                        "range)")
            (
                ci,
                read_vector,
                precision,
                space,
            ) = self.scan.vector_reader(model=model)
            for cell in stored:
                if stored[cell] is not None:
                    from shared_test_units import reference_store

                    reference_store.check_entry(
                        entry=stored[cell],
                        precision=precision,
                        mask=reference_store.mask_from_precision(precision=precision),
                        count=len(points),
                    )
            tolerance_line = self.check_tolerances(
                ci=ci,
                cells=cells,
                production=production,
            )
            cell_list = []
            for cell in cells:
                cell_list.append(f"({cell[0]}, {cell[1]:g})")
            if 0 == rank:
                print(f"plan: {len(points)} broad points ({inputs['archive']}), {space} "
                      f"space, cells (cap, boost) {', '.join(cell_list)}, {threads} "
                      f"OpenMP threads x {size} process(es); record {record}", flush=True)
                likelihood_text = []
                for key in recorded:
                    likelihood_text.append(f"{key} {recorded[key]}")
                print("likelihood: " + ", ".join(likelihood_text), flush=True)
                camb_text = []
                for key in camb_physics:
                    camb_text.append(f"{key} {camb_physics[key]}")
                print("CAMB: " + ", ".join(camb_text), flush=True)
                print(cap_line, flush=True)
                print(tolerance_line, flush=True)
            if args.dry_run:
                self.dry_run(
                    model=model,
                    ci=ci,
                    read_vector=read_vector,
                    point=points[0],
                    cells=cells,
                    production=production,
                    threads=threads,
                    camb_physics=camb_physics,
                    n_selected=len(points),
                )
                return 0

            # Step 4: this process's points: rank, rank + size, ... Every MPI
            # process runs this same code; the stride hands each point to
            # exactly one process.
            try:
                for index in range(rank, len(points), size):
                    start = time.perf_counter()
                    row_stored = {}
                    for cell in stored:
                        if stored[cell] is not None:
                            row_stored[cell] = stored[cell]["vectors"][index]
                    (
                        vectors,
                        seconds,
                        abba,
                    ) = self.scan_point(
                        model=model,
                        ci=ci,
                        read_vector=read_vector,
                        point=points[index],
                        cells=cells,
                        production=production,
                        threads=threads,
                        first=(0 == len(local)),
                        stored=row_stored,
                    )
                    if abba is not None:
                        abba_line = abba
                        self.check_applied(
                            model=model,
                            ci=ci,
                            threads=threads,
                            camb_physics=camb_physics,
                        )
                    local[index] = (vectors, seconds)
                    print(f"  rank {rank}: point {index + 1}/{len(points)} (row "
                          f"{rows[index]}, {time.perf_counter() - start:.1f} s, peak "
                          f"memory {self.peak_memory_gb():.2f} GB)", flush=True)
            except Exception as error:
                if communicator is None:
                    raise
                # every process must reach the gather below, or the others wait
                traceback.print_exc()
                failure = f"rank {rank}: {type(error).__name__}: {error}"

        # Step 5: rank 0 scores and writes the record. gather is a collective
        # call: every process sends its tuple, rank 0 receives the list of all
        # of them (in rank order) and the others receive None.
        gathered = [(local, failure, abba_line, camb_physics)]
        if communicator is not None:
            gathered = communicator.gather(gathered[0], root=0)
        status = 0
        if 0 == rank:
            try:
                self.summarize(
                    gathered=gathered,
                    inputs=inputs,
                    selection=selection,
                    cells=cells,
                    settings_reference=settings_reference,
                    precision=precision,
                    store_use=(store, keys, stored),
                    context={
                        "camb_physics": camb_physics,
                        "recorded": recorded,
                        "tolerance_line": tolerance_line,
                        "cap_line": cap_line,
                        "space": space,
                        "threads": threads,
                        "size": size,
                        "record": record,
                    },
                )
            except Exception:
                if communicator is None:
                    raise
                # the other processes wait in the broadcast below; -1 tells
                # them to stop with an error instead of waiting forever
                traceback.print_exc()
                status = -1
        if communicator is not None:
            status = communicator.bcast(status, root=0)
        if 0 > status:
            raise RuntimeError("rank 0 could not summarize the run (traceback above)")
        return status


# Scan the radial-grid density of non-Limber projection.
#
# The nonlimber_accuracyboost control refines the radial integration grid.
# This driver reuses one cosmology while comparing grid densities with a
# reference and a finer reference. Covariance-weighted delta chi2 determines
# whether a candidate passes each stored point. Project scripts supply survey
# settings and invoke ``BoostScan.main`` for focused or broad samples.
#
# The two samples check the reference and select differently
# (BoostScan.summarize):
# - focused (the MCMC setting): the reference must stay below
#   DELTA_CHI2_LIMIT from the finer reference at every point, or the scan
#   stops; then the first candidate below DELTA_CHI2_LIMIT at every point;
# - broad (the postprocessing setting): a point where the reference moves
#   by at least BROAD_STABILITY_LIMIT (common.py) from the finer reference
#   is left out and saved as a warning; common.post_choice then chooses
#   among the candidates at or above the MCMC setting.
#
# The ladder below is the default. A project wrapper may pass its own
# candidates, reference and finer boost to BoostScan.

# The candidates, in the order the selection walks them (cheapest first).
CANDIDATES = (1.0, 2.0, 4.0)
# The reference: twice the grid density of the largest candidate.
REFERENCE = 8.0
# Every bank that evaluates this finer grid checks reference stability.
FINER = 16.0
# The samples that evaluate FINER at every point. One boost-16 evaluation
# costs about 1.8x a boost-8 one (dry run, 5 threads), below the 5x at
# which only the focused sample would evaluate it.
FINER_BANKS = ("focused", "broad")

# The likelihood settings of the record, read back from the initialized
# likelihood: everything the rows share, and the boost the example ships.
BOOST_RECORDED_KEYS = (
    "accuracyboost",
    "integration_accuracy",
    "nonlimber_accuracyboost",
    "nonlimber_lowrank_gg",
    "adopt_limber_gg",
    "adopt_limber_gs",
    "adopt_limber_ss",
    "lmax_nonlimber",
    "nonlimber_tolerance_gg",
    "nonlimber_tolerance_gs",
    "nonlimber_tolerance_ss",
    "nonlimber_zmax",
)
BOOST_RECORD_NAMES = {
    "focused": "nonlimber_boost_scan_focused.txt",
    "broad": "nonlimber_boost_scan.txt",
}
# The record line of the focused choice; the broad run reads it back.
MCMC_PREFIX = "# selected MCMC setting: nonlimber_accuracyboost "


class BoostScan:
    """Select the radial-grid boost from covariance-weighted point errors."""

    def __init__(
        self,
        scan,  # project settings-scan module
        project_name,  # name printed in the record
        source_file,  # path of the project wrapper
        module_doc,  # project wrapper's help text
        candidates=CANDIDATES,  # boosts to select from, cheapest first
        reference=REFERENCE,  # boost every candidate is scored against
        finer=FINER,  # boost that checks the reference
    ):
        """Bind the radial-grid scan to one project's inputs.

        Arguments:
          scan         = project settings-scan module.
          project_name = name printed in the record.
          source_file  = path of the project wrapper.
          module_doc   = wrapper text used for command help.
          candidates   = tuple of nonlimber_accuracyboost values in the
                         order the selection walks them, cheapest first.
          reference    = the boost every candidate is scored against.
          finer        = the boost of the finer reference, which checks the
                         reference at every point.
        """
        self.scan = scan
        self.project_name = project_name
        self.source_file = source_file
        self.module_doc = module_doc
        self.candidates = candidates
        self.reference = reference
        self.finer = finer

    @staticmethod
    def zero_exits(ci, production_tolerances):
        """Hold every available non-Limber exit at zero and restore its base."""
        from contextlib import nullcontext
        from cosmolike_notebook_utils.fisher import nonlimber_derivative_mode

        # Legacy callers without early-exit controls vary only the boost.
        # A live interface must supply its unscaled production settings.
        if production_tolerances is None:
            if hasattr(ci, "get_nonlimber_tolerance_ss"):
                raise ValueError("Supply the production early-exit tolerances")
            return nullcontext()
        return nonlimber_derivative_mode(
            interface=ci,
            production_gg=production_tolerances["gg_tol"],
            production_gs=production_tolerances["gs_tol"],
            production_ss=production_tolerances.get("ss_tol"),
        )

    def vector_at(self,
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        boost,  # nonlimber_accuracyboost
    ):
        """Set the boost and return the data vector of the loaded cosmology.

        init_nonlimber_accuracy_boost redraws the table nonce, so the vector
        comes from rebuilt tables, as at a new MCMC step.

        Arguments:
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory
                        vector.
          boost       = float, the nonlimber_accuracyboost to install.

        Returns:
          float64 array (n_data,), masked entries 0.
        """
        ci.init_nonlimber_accuracy_boost(nonlimber_boost=boost)
        return np.array(read_vector(), dtype="float64")


    def check_leftover_state(self,
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
    ):
        """Evaluate boost 1, then the reference, then 1 again (A/B/A).

        Arguments:
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory
                        vector.

        Returns:
          the record line of the check.

        Raises:
          AssertionError when the two boost-1 vectors differ in any bit (a
          table kept the reference grid), or when the reference vector equals
          them (the setter did not force a rebuild).
        """

        # A/B/A catches a retained grid after the boost changes and returns.
        first = self.vector_at(ci=ci, read_vector=read_vector, boost=self.candidates[0])
        other = self.vector_at(ci=ci, read_vector=read_vector, boost=self.reference)
        again = self.vector_at(ci=ci, read_vector=read_vector, boost=self.candidates[0])

        # The first and last boost-one vectors must match bit for bit.
        if np.array_equal(first, other):
            raise AssertionError(
                f"boost {self.reference:g} gave the boost-{self.candidates[0]:g} vector bit "
                "for bit: init_nonlimber_accuracy_boost did not rebuild the tables",
            )
        if not np.array_equal(first, again):
            largest = float(np.max(np.abs(first - again)))
            raise AssertionError(
                f"A/B/A: boost {self.candidates[0]:g} after {self.reference:g} differs from "
                f"the first boost-{self.candidates[0]:g} vector by up to {largest:.3e}: "
                "a cached table keeps the old grid, so the scan is not valid",
            )
        return (f"A/B/A at the first point: boosts {self.candidates[0]:g}, {self.reference:g}, "
                f"{self.candidates[0]:g}: the two boost-{self.candidates[0]:g} vectors are "
                f"identical bit for bit; boost {self.reference:g} differs from them")


    def _scan_point_impl(self,
        model,  # the Cobaya model of the example
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        point,  # {sampled name: value}
        boosts,  # the evaluated values, in table order
        production,  # the likelihood's own nonlimber_accuracyboost
        rotation,  # position of the first timed value
        threads,  # OpenMP threads of the timed calls
        first,  # True at the first point of the process: A/B/A and a warm-up
        stored,  # {boost: stored vector of this point, or None}
    ):
        """Evaluate one point with Cobaya once, then every boost without CAMB.

        The order of the timed boosts rotates from point to point, so an order
        effect spreads over all of them; the first point runs one untimed pass
        first, so first-time allocations stay out of the times.

        Arguments:
          model       = the Cobaya model of the example.
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory
                        vector.

          point       = dict {sampled parameter name: value}.
          boosts      = list of the evaluated boosts, in table order.
          production  = float, the likelihood's own nonlimber_accuracyboost.
          stored      = {boost: vector of this point read from the reference
                        store, or None (computed here)}.

          rotation    = index into boosts of the first timed value.
          threads     = OpenMP threads of the timed calls.
          first       = True at the first point of this process: run the A/B/A
                        check and one untimed warm-up pass.

        Returns:
          (vectors, seconds, abba): {boost: float64 (n_data,)}; {boost: time
          of one data-vector computation [s], NaN when stored}; the A/B/A
          record line, or None after the first point.

        Raises:
          AssertionError when a vector is not finite, when the A/B/A check
          fails, or when the likelihood's boost, restored after the scan, does
          not give back the Cobaya vector bit for bit.
        """
        # the full evaluation (CAMB, then the likelihood) at the likelihood's
        # own boost; it loads the cosmology every boost below reuses
        ci.init_nonlimber_accuracy_boost(nonlimber_boost=production)
        restored = False
        try:
            self.scan.evaluate_point(model=model, point=point)
            cobaya_vector = np.array(read_vector(), dtype="float64")
            abba = None
            if first:
                abba = self.check_leftover_state(ci=ci, read_vector=read_vector)
                for boost in boosts:
                    if stored[boost] is None:
                        self.vector_at(ci=ci, read_vector=read_vector, boost=boost)
            vectors = {}
            seconds = {}
            for step in range(len(boosts)):
                # the modulo wraps the index: rotation 2 of 5 boosts times the
                # boosts in the order 2, 3, 4, 0, 1
                boost = boosts[(rotation + step) % len(boosts)]
                if stored[boost] is not None:
                    vectors[boost] = np.array(stored[boost], dtype="float64")
                    seconds[boost] = np.nan
                    continue
                ci.init_nonlimber_accuracy_boost(nonlimber_boost=boost)
                # some libraries reset the OpenMP team; every timed call starts
                # from the same thread count
                ci.set_omp_threads(n=threads)
                start = time.perf_counter()
                vector = read_vector()
                seconds[boost] = time.perf_counter() - start
                vectors[boost] = np.array(vector, dtype="float64")
                if not np.isfinite(vectors[boost]).all():
                    raise AssertionError(f"boost {boost:g}: non-finite vector at {point}")
            returned = self.vector_at(ci=ci, read_vector=read_vector, boost=production)
            restored = True
            if not np.array_equal(returned, cobaya_vector):
                raise AssertionError(
                    f"the likelihood's boost {production:g}, restored, gave another "
                    f"vector than the Cobaya evaluation at {point}: the setter path "
                    "does not reproduce the likelihood",
                )
            return vectors, seconds, abba
        finally:
            if not restored:
                ci.init_nonlimber_accuracy_boost(nonlimber_boost=production)

    def scan_point(self, model, ci, read_vector, point, boosts, production,
            rotation, threads, first, stored, production_tolerances=None):
        """Compare boosts with fixed exits and restore production on failure."""
        with self.zero_exits(ci, production_tolerances):
            return self._scan_point_impl(model, ci, read_vector, point,
                boosts, production, rotation, threads, first, stored)


    def select_boost(self,
        deltas,  # (n_points, n_boosts) delta chi2 against the reference
        boosts,  # the evaluated values, the column order of deltas
        lower_bound,  # the smallest candidate allowed
    ):
        """Return the first candidate >= lower_bound passing at every point, or None.

        This is the strict rule of the focused sample: every point counts and
        none is left out. The broad sample uses common.post_choice instead
        (summarize).

        Arguments:
          deltas      = (n_points, n_boosts) delta chi2 against the reference.
          boosts      = list of the evaluated boosts, the column order of
                        deltas.
          lower_bound = float, the smallest candidate allowed.
        """
        for candidate in self.candidates:
            if candidate < lower_bound:
                continue
            column = deltas[:, boosts.index(candidate)]
            if np.all(column < self.scan.DELTA_CHI2_LIMIT):
                return candidate
        return None


    def apply_selection(self,
        source,  # a focused record of this scan
        yamls,  # the working copies of a test run (RUN/yamls)
        change_log,  # tab-separated log of every yaml change, or None
    ):
        """Write the MCMC setting of a focused record into the working copies.

        apply_selected_settings.apply_working writes nonlimber_accuracyboost into
        every block of the classes with non-Limber spectra
        (nonlimber_settings_scan.NONLIMBER_DEFAULTS).

        Arguments:
          source     = the focused record (nonlimber_boost_scan_focused.txt).
          yamls      = the working copies of the run.
          change_log = the run's working_changes.tsv, or None.

        Returns:
          0.

        Raises:
          ValueError when the record names no selected MCMC setting.
        """
        # apply_selected_settings.py sits next to this script (the folder
        # Python puts first on the import path when it runs a script)
        from apply_selected_settings import apply_working

        value = None
        with open(source) as f:
            for line in f:
                if line.startswith(MCMC_PREFIX):
                    value = line[len(MCMC_PREFIX):].split()[0]
        if value is None or "none" == value:
            raise ValueError(f"{source} names no selected MCMC setting; rerun --bank focused")
        made = apply_working(
            folder=yamls,
            likelihoods=self.scan.NONLIMBER_DEFAULTS,
            values={"nonlimber_accuracyboost": float(value)},
            selection="nonlimber_boost_scan.py --bank focused",
            change_log=change_log,
        )
        print(f"working copies: MCMC nonlimber_accuracyboost {value} ({len(made)} yaml "
              f"lines changed in {yamls})", flush=True)
        return 0


    def mcmc_lower_bound(self,
        output_dir,  # folder of the records
        example_value,  # the example's nonlimber_accuracyboost
    ):
        """Return (lower bound, its source) of the postprocessing selection.

        The bound is the MCMC setting of the focused record in output_dir.
        Only an absent file falls back to the example's own value. An existing
        record must name exactly one recognized candidate. The broad
        selection walks only the candidates at or above this bound.

        Arguments:
          output_dir    = folder of the records.
          example_value = float, the example's nonlimber_accuracyboost.
        """
        path = os.path.join(output_dir, BOOST_RECORD_NAMES["focused"])
        if not os.path.isfile(path):
            return example_value, (f"the example's value: {BOOST_RECORD_NAMES['focused']} "
                                   "is absent")
        with open(path) as source:
            choices = [line[len(MCMC_PREFIX):].strip() for line in source
                       if line.startswith(MCMC_PREFIX)]
        if len(choices) == 1:
            try:
                chosen = float(choices[0])
            except ValueError:
                chosen = None
            if chosen in self.candidates:
                return chosen, f"the MCMC setting of {BOOST_RECORD_NAMES['focused']}"
        raise ValueError(f"{path} has focused choices {choices!r}. Expected one "
                         "recognized MCMC boost. Repeat the focused scan.")


    def reference_key(self,
        store,  # the reference-store context
        inputs,  # the return value of scan.load_scan_inputs
        boost,  # reference or finer boost
    ):
        """Return the store key of one reference value.

        The key parts are those of the settings scan's reference: the resolved
        likelihood block (every class default filled) with the reference
        boost, the CAMB extra_args, the points and the physics digest.

        Arguments:
          store  = the reference-store context of reference_store.open_store.
          inputs = the return value of scan.load_scan_inputs.
          boost  = reference or finer boost.

        Returns:
          the store key of reference_store.reference_key (a dict; its
          "reason" says whether a stored entry matches).
        """
        # The boost reference key must change when the radial quadrature setting
        # changes.
        from copy import deepcopy
        from cobaya.input import update_info
        from shared_test_units import reference_store

        resolved = update_info(deepcopy(inputs["info"]))
        block = resolved["likelihood"][inputs["likelihood"]]
        block["nonlimber_accuracyboost"] = boost
        block["nonlimber_tolerance_gg"] = 0.0
        block["nonlimber_tolerance_gs"] = 0.0
        if "nonlimber_tolerance_ss" in block:
            block["nonlimber_tolerance_ss"] = 0.0
        setting = {
            "likelihood": block,
            "camb": resolved["theory"]["camb"]["extra_args"],
        }
        physics = reference_store.physics_digest(
            info=resolved,
            cocoa_root=store["cocoa_root"],
        )
        return reference_store.reference_key(
            context=store,
            name=(f"nonlimber_boost_scan/{inputs['example']}/"
                  f"{inputs['likelihood']}/boost{boost:g}"),
            setting=setting,
            points=inputs["points"],
            physics_sha256=physics,
        )


    def write_record(self,
        header,  # list of header lines
        boosts,  # the evaluated values
        deltas,  # (n_points, n_boosts) delta chi2
        seconds,  # (n_points, n_boosts) time per evaluation [s]
        held,  # (n_points,) boolean held flags
        bank,  # "focused" or "broad"
        footer,  # list of lines after the table
        record,  # path of the record
    ):
        """Print the table and write the record (the file is rewritten).

        Arguments:
          header  = list of header lines; each is written after "# ".
          boosts  = list of the evaluated boosts, the row order.
          deltas  = (n_points, n_boosts) delta chi2 against the reference.
          seconds = (n_points, n_boosts) time per evaluation [s], NaN for a
                    stored boost.
          held    = (n_points,) boolean, True for a held point.
          bank    = "focused" or "broad"; the broad table splits the points
                    into held and drawn.
          footer  = list of lines after the table; each is written after "# ".
          record  = path of the record.
        """

        # Broad records split held and drawn points to show both error populations.
        groups = [(bank, np.ones(len(held), dtype=bool))]
        if "broad" == bank:
            groups = [("held", held), ("drawn", np.logical_not(held))]
        titles = []

        # Build one statistics column for each point population.
        for name, unused_selected in groups:
            titles.append(f"{name}: max / median / >= 0.2")
        lines = []
        for line in header:
            lines.append("# " + line)
        lines.append("")
        lines.append(f"| boost | role | {' | '.join(titles)} | all: max | time [ms] |")
        lines.append("|---" * (4 + len(groups)) + "|")

        # Candidate roles distinguish the strict reference and finer diagnostic.
        for position in range(len(boosts)):
            boost = boosts[position]
            column = deltas[:, position]
            role = "candidate"
            if self.reference == boost:
                role = "reference"
            if self.finer == boost:
                role = "finer reference, stability check"

            # Each point group contributes a separate max, median, and failure count.
            cells = []
            for name, selected in groups:
                (
                    largest,
                    median,
                    above,
                    count,
                ) = self.scan.group_statistics(deltas=column, selected=selected)
                cells.append(f"{self.scan.format_number(largest)} / "
                             f"{self.scan.format_number(median)} / {above} of {count}")

            # Stored timings remain unknown rather than being reported as zero.
            milliseconds = 1000.0 * seconds[:, position]
            time_text = "stored, not timed"
            if not np.isnan(milliseconds).all():
                # standard error of the mean: the sample standard deviation
                # (ddof=1 divides by n - 1) over sqrt(n)
                if 1 == len(milliseconds):
                    error = 0.0
                else:
                    error = float(np.std(milliseconds, ddof=1)) / np.sqrt(len(milliseconds))
                time_text = f"{np.mean(milliseconds):.1f} +- {error:.1f}"
            lines.append(f"| {boost:g} | {role} | {' | '.join(cells)} | "
                         f"{self.scan.format_number(float(column.max()))} | {time_text} |")
        lines.append("")

        # Append the decision after all measured rows, then save the rendered table.
        for line in footer:
            lines.append("# " + line)
        text = "\n".join(lines) + "\n"
        print(text, flush=True)
        os.makedirs(os.path.dirname(record), exist_ok=True)
        with open(record, "w") as f:
            f.write(text)
        print(f"record written: {record}", flush=True)


    def summarize(self,
        gathered,  # one (results, failure, A/B/A line, CAMB settings) per process
        inputs,  # the return value of scan.load_scan_inputs
        boosts,  # the evaluated values
        precision,  # (n, n) masked inverse covariance
        store_use,  # (store, keys, stored) of the references
        context,  # dict of the header facts: recorded, tolerance_line, ...
    ):
        """Score, select, store the references and write the record (rank 0).

        The distances of the reference from the finer reference decide what
        the selection may use:
        - focused sample: every distance must be finite, nonnegative and below
          DELTA_CHI2_LIMIT, or nothing is selected and the scan raises;
        - broad sample: every distance must be finite and nonnegative, or
          nothing is selected and the scan raises. A point at or above
          BROAD_STABILITY_LIMIT (0.02, common.py) is left out of the
          selection, listed in the record footer and saved as a warning.

        The focused selection is select_boost. The broad selection
        (common.post_choice) walks the candidates at or above the MCMC
        setting of the focused record (mcmc_lower_bound): the first one below
        DELTA_CHI2_LIMIT at every point left in is chosen; if none passes, the
        one with the smallest median distance over those points, the earlier
        (cheaper) one on a tie, and a WARNING line of the footer lists the
        points left in that it still fails. If every point is left out, the
        first of these candidates is chosen, and the warning file lists every
        point.

        Arguments:
          gathered  = list with one (results, failure, A/B/A line, CAMB
                      settings) per process; failure = None or the error text
                      of the process.
          inputs    = the return value of scan.load_scan_inputs.
          boosts    = list of the evaluated boosts.
          precision = (n_data, n_data) masked inverse covariance C^-1.
          store_use = (store, keys, stored): the store context, the store key
                      and the stored entry (or None) of each reference.
          context   = dict of the header facts: camb_physics, recorded,
                      production, tolerance_line, space, threads, size and
                      record.

        Returns:
          the exit status: 1 when the focused sample selects nothing, else 0.

        Raises:
          RuntimeError when a process failed or a point has no result, and
          "Unconverged reference" (after the record is written) when the
          reference check above fails.
          ValueError, before the record is written, when a candidate distance
          at any point is NaN, infinite or negative, or when the focused
          record names no recognized boost (mcmc_lower_bound).

        Side effects:
          saves the references this run computed into the reference store;
          writes and prints the record. On the broad sample with a converged
          reference, it replaces broad_warnings/nonlimber_boost_broad.json of
          the run folder COCOA_TEST_RUN with the points left out, or removes
          the file when no point is left out (common.write_broad_warning;
          nothing when COCOA_TEST_RUN is unset or empty).
        """
        from shared_test_units import reference_store

        points = inputs["points"]
        bank = inputs["bank"]
        results = {}
        abba_line = None
        camb_physics = context["camb_physics"]
        for part in gathered:
            (
                part_results,
                part_failure,
                part_abba,
                part_physics,
            ) = part
            if part_failure is not None:
                raise RuntimeError(f"the scan failed: {part_failure}")
            results.update(part_results)
            if part_abba is not None:
                abba_line = part_abba
                camb_physics = part_physics
        if len(results) != len(points):
            raise RuntimeError(f"{len(points) - len(results)} points have no result")
        # Step 1: delta chi2 of every row against the reference, and the times.
        deltas = np.zeros((len(points), len(boosts)))
        seconds = np.zeros((len(points), len(boosts)))
        for index in range(len(points)):
            vectors, times = results[index]
            for position in range(len(boosts)):
                difference = vectors[boosts[position]] - vectors[self.reference]
                # @ is the matrix product: d^T C^-1 d, one number
                deltas[index, position] = float(difference @ precision @ difference)
                seconds[index, position] = times[boosts[position]]
        # Step 2: the references computed in this run enter the store.
        store, keys, stored = store_use
        mask = reference_store.mask_from_precision(precision=precision)
        for boost in keys:
            if stored[boost] is None:
                rows = []
                for index in range(len(points)):
                    rows.append(results[index][0][boost])
                reference_store.save(
                    context=store,
                    key=keys[boost],
                    vectors=np.vstack(rows),
                    precision=precision,
                    mask=mask,
                )
        # Step 3: the selection (it reads only delta chi2).
        label = "MCMC"
        lower_bound = self.candidates[0]
        bound_source = "the smallest candidate"
        if "broad" == bank:
            label = "postprocessing"
            lower_bound, bound_source = self.mcmc_lower_bound(
                output_dir=os.path.dirname(context["record"]),
                example_value=context["production"],
            )
        # The reference check: column = delta chi2 of the reference from the
        # finer reference at each point. A NaN, infinite or negative value is
        # an error on both samples. The focused sample also needs every value
        # below DELTA_CHI2_LIMIT; the broad sample instead leaves out the
        # points at or above BROAD_STABILITY_LIMIT (excluded, zero-based).
        stable = True
        excluded = []
        if self.finer in boosts:
            column = deltas[:, boosts.index(self.finer)]
            stable = bool(np.all(np.isfinite(column) & (column >= 0)))
            if bank == "focused":
                stable = stable and bool(np.all(column < self.scan.DELTA_CHI2_LIMIT))
            elif stable:
                excluded = [i for i, value in enumerate(column)
                            if value >= BROAD_STABILITY_LIMIT]
        selected = None
        # failing = the stable broad points at or above DELTA_CHI2_LIMIT for
        # the selected boost; nonempty only after the smallest-median fallback
        failing = []
        if stable:
            # every candidate distance must be a finite nonnegative number at
            # every point before any selection reads it
            for candidate in self.candidates:
                values = deltas[:, boosts.index(candidate)]
                if not values.size or not np.all(np.isfinite(values) & (values >= 0)):
                    raise ValueError(f"Invalid candidate distances for boost {candidate:g}")
            # broad: post_choice over the candidates at or above the MCMC
            # setting, on the points left in (rows); focused: the strict
            # select_boost over every point
            if bank == "broad":
                eligible = [c for c in self.candidates if c >= lower_bound]
                if eligible:
                    scores = {c: deltas[:, boosts.index(c)] for c in eligible}
                    rows = stable_broad_rows(excluded, start=0, stop=len(points))
                    selected = post_choice(scores, eligible, rows,
                                           limit=self.scan.DELTA_CHI2_LIMIT)
                    failing = [f"{i}: {scores[selected][i]:.3g}" for i in rows
                               if scores[selected][i] >= self.scan.DELTA_CHI2_LIMIT]
            else:
                selected = self.select_boost(
                    deltas=deltas, boosts=boosts, lower_bound=lower_bound,
                )
        status = 0
        selected_text = "none (no candidate passes at every point)"
        if selected is not None:
            selected_text = f"{selected:g}"
        elif "focused" == bank:
            status = 1
        # Step 4: the record.
        camb_text = []
        for key in camb_physics:
            camb_text.append(f"{key} {camb_physics[key]}")
        likelihood_text = []
        for key in context["recorded"]:
            likelihood_text.append(f"{key} {context['recorded'][key]}")
        candidate_text = []
        for candidate in self.candidates:
            candidate_text.append(f"{candidate:g}")
        n_held = int(np.sum(inputs["held"]))
        finer_text = "evaluated at every point"
        if self.finer not in boosts:
            finer_text = "not evaluated on this sample"
        header = [
            f"nonlimber_accuracyboost scan: {self.project_name} {inputs['example']} "
            f"({context['space']} space): the {label} setting from the {bank} points",
            "script: tests/data_vector/nonlimber_boost_scan.py",
            f"configuration: {inputs['configuration']}, the N-random-models example",
            f"points: {inputs['archive']} (sha256 {inputs['archive_sha256']}), "
            f"{len(points)} points: {len(points) - n_held} drawn, {n_held} held",
            "CAMB: " + ", ".join(camb_text),
            "likelihood, shared by every row but for the boost: "
            + ", ".join(likelihood_text),
            context["tolerance_line"],
            "the boost sets only the radial grid, NL_Nchi = 511 m + 1 with m = "
            "accuracyboost x boost rounded up to a power of two, and the FFTLog "
            "padding that scales with it (cosmolike set_nl_nchi)",
            f"threads: {context['threads']} OpenMP per process, "
            f"{context['size']} process(es)",
            f"reference: nonlimber_accuracyboost {self.reference:g}; finer reference "
            f"{self.finer:g}, {finer_text}",
            "delta chi2 = (d - d_ref)^T C^-1 (d - d_ref), C^-1 the masked inverse "
            f"covariance; '>= 0.2' counts the points at or above {self.scan.DELTA_CHI2_LIMIT}",
            "time: one cosmolike data-vector computation after the table refresh, "
            "mean +- standard error over the points; reported only",
            abba_line,
        ]
        footer = [
            f"rule: the first of {', '.join(candidate_text)} at least {lower_bound:g} "
            f"({bound_source}) with delta chi2 < {self.scan.DELTA_CHI2_LIMIT} at every one "
            f"of the {len(points)} points; none passing selects nothing",
        ]
        if bank == "broad":
            footer[0] = (f"rule: first eligible candidate passing every stable broad row "
                         f"at delta chi2 < {self.scan.DELTA_CHI2_LIMIT:g}; otherwise "
                         "smallest median distance on stable rows; if none remain, "
                         "the first eligible candidate")
            footer.append("excluded broad reference rows (0-based): "
                          + (", ".join(map(str, excluded)) if excluded else "none"))
        if self.finer in boosts:
            column = deltas[:, boosts.index(self.finer)]
            footer.append(f"reference to finer: boost {self.reference:g} against {self.finer:g}: "
                          f"maximum delta chi2 {column.max():.4g}, median "
                          f"{np.median(column):.4g}; "
                          + (f"exclude rows >= {BROAD_STABILITY_LIMIT:g} after "
                             "finite/nonnegative validation" if bank == "broad" else
                             f"require 0 <= delta chi2 < {self.scan.DELTA_CHI2_LIMIT:g}"))
        if stable:
            footer.append(f"selected {label} setting: nonlimber_accuracyboost {selected_text}")
            if failing:
                footer.append(f"WARNING: no eligible boost brings every stable broad row below "
                              f"{self.scan.DELTA_CHI2_LIMIT:g}. Selected nonlimber_accuracyboost "
                              f"{selected:g} (smallest median delta chi2) still fails at broad "
                              f"rows (0-based, with delta chi2) {', '.join(failing)}")
        else:
            footer.append("Unconverged reference. No boost selection is valid.")
            if bank == "broad":
                footer.append("selected postprocessing setting: "
                              "nonlimber_accuracyboost none (unconverged reference)")
        footer.extend(reference_store.usage_lines(context=store))
        self.write_record(
            header=header,
            boosts=boosts,
            deltas=deltas,
            seconds=seconds,
            held=inputs["held"],
            bank=bank,
            footer=footer,
            record=context["record"],
        )
        # The points left out become the warning file of the step, one entry
        # per point with its reference-to-finer delta chi2; an empty list
        # removes the file of an earlier run. publication_guard.py then
        # refuses to publish the run until --accept-failed names the step.
        if bank == "broad" and stable:
            entries = [{"probe": "3x2pt", "reason": "reference_unstable", "row": i,
                        "delta_chi2": float(column[i])} for i in excluded]
            write_broad_warning(os.environ.get("COCOA_TEST_RUN"),
                                "nonlimber_boost_broad", "nonlimber_boost", entries)
        if not stable:
            raise RuntimeError(
                f"Unconverged reference in {context['record']}. Refine the radial grid."
            )
        return status


    def _dry_run_impl(self,
        model,  # the Cobaya model of the example
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        point,  # the first point of the sample
        production,  # the likelihood's own nonlimber_accuracyboost
    ):
        """Run the A/B/A check and time one evaluation per boost at one point.

        Every value, the finer boost included, is timed after one untimed
        pass, so the times compare as in the scan. Nothing is written.

        Arguments:
          model       = the Cobaya model of the example.
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory
                        vector.
          point       = dict {sampled parameter name: value}, the first point
                        of the sample.
          production  = float, the likelihood's own nonlimber_accuracyboost.
        """
        # The dry run restores production controls even when a trial raises, leaving
        # native state ready for later work.
        start = time.perf_counter()
        ci.init_nonlimber_accuracy_boost(nonlimber_boost=production)
        try:
            self.scan.evaluate_point(model=model, point=point)
            cobaya_seconds = time.perf_counter() - start
            print(self.check_leftover_state(ci=ci, read_vector=read_vector), flush=True)
            every_boost = list(self.candidates) + [self.reference, self.finer]
            for boost in every_boost:
                self.vector_at(ci=ci, read_vector=read_vector, boost=boost)
            timing = {}
            for boost in every_boost:
                start = time.perf_counter()
                self.vector_at(ci=ci, read_vector=read_vector, boost=boost)
                timing[boost] = time.perf_counter() - start
            print(f"first point: Cobaya evaluation (CAMB + likelihood) {cobaya_seconds:.2f} s")
            for boost in every_boost:
                ratio = timing[boost] / timing[self.reference]
                print(f"  boost {boost:g}: {1000.0 * timing[boost]:.1f} ms, "
                      f"{ratio:.2f} x boost {self.reference:g}")
            print("dry run: nothing written", flush=True)
        finally:
            ci.init_nonlimber_accuracy_boost(nonlimber_boost=production)

    def dry_run(self, model, ci, read_vector, point, production,
            production_tolerances=None):
        """Time boosts with fixed exits and restore production on failure."""
        with self.zero_exits(ci, production_tolerances):
            return self._dry_run_impl(model, ci, read_vector, point,
                production)


    def main(self):
        """Run the scan (or the dry run) of one sample.

        Returns:
          the exit status: 1 when the focused sample selects nothing, else 0.
        """
        parser = argparse.ArgumentParser(description=self.module_doc.split("\n")[0])
        parser.add_argument("--bank", choices=("focused", "broad"), default="focused",
                            help="25 focused points (MCMC) or 50 broad (postprocessing)")
        parser.add_argument("--output-dir", default=None,
                            help="folder of the records "
                                 "(default chains/nonlimber_boost_scan)")
        parser.add_argument("--recompute-references", action="store_true",
                            help="compute the reference and finer vectors again")
        parser.add_argument("--dry-run", action="store_true",
                            help="check and time each boost at the first point; "
                                 "write nothing")
        parser.add_argument("--mpi", action="store_true",
                            help="split the points over the MPI processes of mpirun")
        parser.add_argument("--apply-selection", default=None, metavar="RECORD",
                            help="write the MCMC setting of a focused record into the "
                                 "working copies --yamls (no model)")
        parser.add_argument("--yamls", default=None,
                            help="--apply-selection: the working copies of a test run")
        parser.add_argument("--change-log", default=None,
                            help="--apply-selection: tab-separated log of every yaml change")
        args = parser.parse_args()
        if args.apply_selection is not None:
            if args.yamls is None:
                parser.error("--apply-selection needs --yamls, the working copies "
                             "of a test run")
            return self.apply_selection(
                source=args.apply_selection,
                yamls=args.yamls,
                change_log=args.change_log,
            )
        output_dir = args.output_dir
        if output_dir is None:
            output_dir = os.path.join(os.path.dirname(self.scan.TESTS_DIR), "chains",
                                      "nonlimber_boost_scan")
        record = os.path.join(os.path.abspath(output_dir), BOOST_RECORD_NAMES[args.bank])
        if args.dry_run and args.mpi:
            parser.error("--dry-run runs in one process; drop --mpi")
        communicator = None
        rank = 0
        size = 1
        if args.mpi:
            from mpi4py import MPI

            communicator = MPI.COMM_WORLD
            rank = communicator.Get_rank()
            size = communicator.Get_size()
        else:
            # the launchers of Open MPI, MPICH, PMIx and MVAPICH set one of
            # these; without --mpi every process would repeat the scan
            for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE",
                        "MV2_COMM_WORLD_SIZE"):
                if 1 < int(os.environ.get(key, "1")):
                    parser.error("use --mpi under mpirun")
        threads = required_omp_threads()

        # Step 1: the configuration, the points and the CAMB physics check
        # (golden rule 13), before the model is built.
        self.scan.prepare_environment()
        inputs = self.scan.load_scan_inputs(bank=args.bank)
        camb_physics = self.scan.check_camb_physics(
            info=inputs["info"],
            configuration=inputs["configuration"],
        )
        points = inputs["points"]
        boosts = list(self.candidates) + [self.reference]
        if args.bank in FINER_BANKS:
            boosts.append(self.finer)

        # Step 2: the stored references; rank 0 looks them up, every process
        # receives them.
        store = None
        keys = {}
        stored = {}
        for boost in boosts:
            stored[boost] = None
        if 0 == rank:
            from shared_test_units import reference_store

            store = reference_store.open_store(
                tests_dir=self.scan.TESTS_DIR,
                producer=os.path.abspath(self.source_file),
                recompute=args.recompute_references,
            )
            for boost in (self.reference, self.finer):
                if boost not in boosts:
                    continue
                keys[boost] = self.reference_key(store=store, inputs=inputs, boost=boost)
                stored[boost] = reference_store.lookup(context=store, key=keys[boost])
                print(f"reference store, boost {boost:g}: {keys[boost]['reason']}",
                      flush=True)
        if communicator is not None:
            # bcast sends rank 0's dict to every process; on the other ranks it
            # replaces their own dict, which holds None for every boost
            stored = communicator.bcast(stored, root=0)

        # Step 3: the model and the settings every row shares.
        local = {}
        failure = None
        abba_line = None
        with self.scan.build_model(info=inputs["info"]) as model:
            like = model.likelihood[inputs["likelihood"]]
            recorded = {}
            for key in BOOST_RECORDED_KEYS:
                if hasattr(like, key):
                    recorded[key] = getattr(like, key)
                elif key not in ("adopt_limber_ss", "nonlimber_tolerance_ss"):
                    raise AttributeError(f"{inputs['likelihood']} has no {key}")
            production = float(recorded["nonlimber_accuracyboost"])
            production_tolerances = {
                "gg_tol": float(recorded["nonlimber_tolerance_gg"]),
                "gs_tol": float(recorded["nonlimber_tolerance_gs"]),
            }
            if "nonlimber_tolerance_ss" in recorded:
                production_tolerances["ss_tol"] = float(recorded["nonlimber_tolerance_ss"])
            (
                ci,
                read_vector,
                precision,
                space,
            ) = self.scan.vector_reader(model=model)
            for boost in stored:
                if stored[boost] is not None:
                    from shared_test_units import reference_store

                    reference_store.check_entry(
                        entry=stored[boost],
                        precision=precision,
                        mask=reference_store.mask_from_precision(precision=precision),
                        count=len(points),
                    )
            # the early-exit tolerances in use: equal at every boost, or the
            # rows would differ in more than the radial grid
            tolerances = {}
            try:
                with self.zero_exits(ci, production_tolerances):
                    for boost in list(self.candidates) + [self.reference, self.finer]:
                        ci.init_nonlimber_accuracy_boost(nonlimber_boost=boost)
                        gg_tol, gs_tol = ci.get_nonlimber_tolerance()
                        row = (float(gg_tol), float(gs_tol))
                        if "ss_tol" in production_tolerances:
                            row += (float(ci.get_nonlimber_tolerance_ss()),)
                        if any(value != 0.0 for value in row):
                            raise AssertionError(f"Boost {boost:g} kept an early exit {row}")
                        tolerances[boost] = row
            finally:
                ci.init_nonlimber_accuracy_boost(nonlimber_boost=production)
            if 1 != len(set(tolerances.values())):
                raise AssertionError(
                    f"the tolerances in use change with the boost: {tolerances}; "
                    "the rows would not differ only in the radial grid",
                )
            tolerance_line = (f"early-exit tolerances in use (gg, gs"
                              f"{', ss' if 'ss_tol' in production_tolerances else ''}) "
                              f"{tolerances[self.reference]} at every boost, read back")
            print(f"plan: {args.bank} sample, {len(points)} points ({inputs['archive']}), "
                  f"{space} space, boosts {boosts}, {threads} OpenMP threads x "
                  f"{size} process(es); record {record}", flush=True)
            print("likelihood: " + ", ".join(f"{k} {recorded[k]}" for k in recorded))
            print("CAMB: " + ", ".join(f"{k} {camb_physics[k]}" for k in camb_physics))
            print(tolerance_line, flush=True)
            if args.dry_run:
                self.dry_run(
                    model=model,
                    ci=ci,
                    read_vector=read_vector,
                    point=points[0],
                    production=production,
                    production_tolerances=production_tolerances,
                )
                return 0

            # Step 4: this process's points: rank, rank + size, ... Every MPI
            # process runs this same code; the stride hands each point to
            # exactly one process.
            try:
                for index in range(rank, len(points), size):
                    start = time.perf_counter()
                    row = {}
                    for boost in boosts:
                        row[boost] = None
                        if stored[boost] is not None:
                            row[boost] = stored[boost]["vectors"][index]
                    (
                        vectors,
                        seconds,
                        abba,
                    ) = self.scan_point(
                        model=model,
                        ci=ci,
                        read_vector=read_vector,
                        point=points[index],
                        boosts=boosts,
                        production=production,
                        production_tolerances=production_tolerances,
                        rotation=index % len(boosts),
                        threads=threads,
                        first=(0 == len(local)),
                        stored=row,
                    )
                    if abba is not None:
                        abba_line = abba
                        # CDLL opens the library already loaded, so this is the
                        # OpenMP team in use; then the N_eff CAMB applied
                        native = omp_max_threads(CDLL(ci.__file__))
                        if native != threads:
                            raise AssertionError(f"cosmolike runs {native} OpenMP "
                                                 f"threads, OMP_NUM_THREADS asks {threads}")
                        # the first return value (CAMB's results) is not needed
                        unused_results, transfer = (
                            model.theory["camb.transfers"].get_CAMB_transfers()
                        )
                        neff = float(transfer.Params.N_eff)
                        required = self.scan.REQUIRED_CAMB_PHYSICS["nnu"]
                        if not abs(neff - required) <= 1e-6:
                            raise AssertionError(
                                f"CAMB ran with N_eff = {neff}, the run requires {required}"
                            )
                        camb_physics["N_eff applied"] = round(neff, 6)
                    local[index] = (vectors, seconds)
                    print(f"  rank {rank}: point {index + 1}/{len(points)} "
                          f"({time.perf_counter() - start:.1f} s)", flush=True)
            except Exception as error:
                if communicator is None:
                    raise
                # every process must reach the gather below, or the others wait
                traceback.print_exc()
                failure = f"rank {rank}: {type(error).__name__}: {error}"

        # Step 5: rank 0 scores, selects and writes the record. gather is a
        # collective call: every process sends its tuple, rank 0 receives the
        # list of all of them (in rank order) and the others receive None.
        gathered = [(local, failure, abba_line, camb_physics)]
        if communicator is not None:
            gathered = communicator.gather(gathered[0], root=0)
        status = 0
        if 0 == rank:
            try:
                status = self.summarize(
                    gathered=gathered,
                    inputs=inputs,
                    boosts=boosts,
                    precision=precision,
                    store_use=(store, keys, stored),
                    context={
                        "camb_physics": camb_physics,
                        "recorded": recorded,
                        "production": production,
                        "tolerance_line": tolerance_line,
                        "space": space,
                        "threads": threads,
                        "size": size,
                        "record": record,
                    },
                )
            except Exception:
                if communicator is None:
                    raise
                # the other processes wait in the broadcast below; -1 tells
                # them to stop with an error instead of waiting forever
                traceback.print_exc()
                status = -1
        if communicator is not None:
            status = communicator.bcast(status, root=0)
        if 0 > status:
            raise RuntimeError("rank 0 could not summarize the scan (traceback above)")
        return status


# Measure the cost of using Limber projection for each optical observable.
#
# Limber projection replaces the explicit low-multipole non-Limber calculation.
# This driver switches galaxy-galaxy lensing, galaxy clustering and cosmic
# shear separately, but only those whose blocks the likelihood computes
# (limber_observables). It scores each resulting data vector against the
# non-Limber baseline with the masked inverse covariance.
#
# With cosmic shear, it also scores every combination of the switches, so
# the cross terms between blocks enter. Project scripts supply survey inputs
# and invoke ``LimberScan.main``; its record holds the selected switches.

# The galaxy observables with a Limber switch: (likelihood key, name in the
# record). The rows and the record list them in this order, then
# SHEAR_SWITCH, each only when the likelihood computes its block.
OBSERVABLES = (
    ("adopt_limber_gs", "galaxy-galaxy lensing"),
    ("adopt_limber_gg", "galaxy clustering"),
)
# The likelihood settings of the record, read back from the initialized
# likelihood: everything the rows share.
LIMBER_RECORDED_KEYS = (
    "accuracyboost",
    "integration_accuracy",
    "nonlimber_accuracyboost",
    "nonlimber_lowrank_gg",
    "adopt_limber_gg",
    "adopt_limber_gs",
    "adopt_limber_ss",
    "lmax_nonlimber",
    "nonlimber_tolerance_gg",
    "nonlimber_tolerance_gs",
    "nonlimber_tolerance_ss",
)
# The record of each sample, in --output-dir and in figures/.
LIMBER_RECORD_NAMES = {
    "focused": "nonlimber_limber_scan_focused.txt",
    "broad": "nonlimber_limber_scan.txt",
}
# The record line of each decision; the broad run and --install read them.
SELECTION_PREFIXES = {
    "focused": "# selected MCMC setting: ",
    "broad": "# selected postprocessing setting: ",
}



# The cosmic-shear Limber switch, (likelihood key, name in the record).
SHEAR_SWITCH = ("adopt_limber_ss", "cosmic shear")


def limber_observables(probe):
    """Select only spectra present in the prediction, in record order."""
    from .survey_driver import BLOCKS

    kind = probe.rsplit(".", 1)[-1]
    extra = {
        "shear": ("ss",), "3x2pt": ("ss", "gs", "gg"),
        "2x2pt": ("gs", "gg"), "combo_xi_gg": ("ss", "gg"),
        "combo_xi_ggl": ("ss", "gs"), "combo_2x2pt_ss_sg": ("ss", "gs"),
        "combo_2x2pt_ss_sk": ("ss",), "combo_3x2pt_ss_sk_sk": ("ss",),
    }
    blocks = BLOCKS.get(kind, extra.get(kind))
    if not blocks:
        raise ValueError(f"No optical projection layout for {probe!r}")
    return tuple(
        item for item in (*OBSERVABLES, SHEAR_SWITCH)
        if item[0].removeprefix("adopt_limber_") in blocks
    )


class LimberScan:
    """Score each Limber switch against the same non-Limber baseline."""

    def __init__(
        self,
        scan,  # project settings-scan module
        project_name,  # name printed in the record
        source_file,  # path of the project wrapper
        module_doc,  # project wrapper's help text
    ):
        """Bind the Limber comparison to one project's inputs.

        Arguments:
          scan         = project settings-scan module.
          project_name = name printed in the record.
          source_file  = path of the project wrapper.
          module_doc   = wrapper text used for command help.
        """
        self.scan = scan
        self.project_name = project_name
        self.source_file = source_file
        self.module_doc = module_doc
        # Older published decisions contain gg and gs only. A model
        # run resolves its actual likelihood before taking any measurements.
        self.observables = OBSERVABLES
        self.shear_tolerance = 0.0

    def set_limber(self,
        ci,  # the project's compiled interface
        key,  # "adopt_limber_gs", "adopt_limber_gg" or "adopt_limber_ss"
        value,  # 1 = Limber at every multipole, 0 = the non-Limber calculation
    ):
        """Send one Limber switch to CosmoLike.

        Arguments:
          ci    = the project's compiled interface.
          key   = the likelihood key of the observable.
          value = 1 (Limber at every multipole) or 0 (non-Limber below the cap).

        Returns:
          nothing; CosmoLike's global flag changes, and the cache of the
          observable rebuilds at the next data-vector request (the cache keys
          on the flag).

        Raises:
          ValueError when key is not adopt_limber_gs, adopt_limber_gg or
          adopt_limber_ss.
        """
        if "adopt_limber_gs" == key:
            ci.init_adopt_limber_gs(adopt_limber_gs=value)
        elif "adopt_limber_ss" == key:
            ci.init_adopt_limber_ss(adopt_limber_ss=value)
        elif "adopt_limber_gg" == key:
            ci.init_adopt_limber_gg(adopt_limber_gg=value)
        else:
            raise ValueError(f"unknown Limber switch {key!r}; use adopt_limber_gs "
                             "adopt_limber_ss or adopt_limber_gg")


    def scan_point(self,
        model,  # the Cobaya model of the example, built as the baseline (see main)
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        precision,  # (n, n) masked inverse covariance
        point,  # {sampled name: value}
    ):
        """Evaluate one point with Cobaya once, then Limber for each observable.

        CAMB runs once per point: the Limber rows reuse the cosmology the
        Cobaya evaluation loaded into CosmoLike. They change only the
        switches and, with cosmic shear, its early-exit tolerance.

        The baseline has every switch of self.observables at 0. With cosmic
        shear it also has nonlimber_tolerance_ss = 0 (main builds the model
        that way, with lmax_nonlimber at least 400). The steps:
          1. One switch at 1 at a time; with cosmic shear, its tolerance
             stays 0. These rows give the decision of each switch.
          2. With cosmic shear only: every combination of the switches, so
             the cross terms between blocks enter. A combination with FKEM
             shear (adopt_limber_ss 0) uses self.shear_tolerance; one with
             Limber shear uses 0.
          3. The baseline settings again: the vector must equal the
             baseline bit for bit.

        main sets self.shear_tolerance from the sample, with
        shear_tolerance_for_bank:
          - focused sample (MCMC decision): the shipped
            nonlimber_tolerance_ss (the example's value, else the class
            yaml's), so the combined scores include the shear early exit
            of the MCMC setting;
          - broad sample (postprocessing decision): 0, the shear early exit
            off, the only ss tolerance the broad selection of
            RealSettingsScan accepts (nonlimber_checks.eligible_positions).
        The scan only sends these values to CosmoLike; the class yaml and
        the example keep their nonlimber_tolerance_ss.

        Arguments:
          model       = the Cobaya model, built with every switch of
                        self.observables at 0 (see main).
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory vector of
                        the state loaded in CosmoLike.
          precision   = (n, n) masked inverse covariance.
          point       = {sampled name: value}.

        Returns:
          {likelihood key: delta chi2 of Limber against the baseline}. With
          cosmic shear, the key "joint" also holds {switch values, a tuple
          in the order of self.observables: delta chi2} for every
          combination.

        Raises:
          AssertionError when a vector or a score is not finite, when a
          one-switch vector equals the baseline (the flag did not reach the C
          code), when the shear tolerance reads back nonzero after it was set
          to 0, or when the baseline settings, restored, do not give back the
          Cobaya vector bit for bit.
        """
        from itertools import product

        keys = tuple(key for key, _ in self.observables)
        shear = "adopt_limber_ss" in keys

        def configure(flags, ss_tol):
            for key, flag in zip(keys, flags):
                self.set_limber(ci=ci, key=key, value=flag)
            if shear:
                ci.init_nonlimber_tolerance_ss(ss_tol=ss_tol)
                if ss_tol == 0.0 and ci.get_nonlimber_tolerance_ss() != 0.0:
                    raise AssertionError("Shear reference retained an early exit")

        # The cap stays fixed across the comparison. No CAMB recalculation
        # is needed when changing only projection switches and tolerances.
        exact = (0,) * len(keys)
        configure(exact, 0.0)
        self.scan.evaluate_point(model=model, point=point)
        baseline = np.array(read_vector(), dtype="float64")
        if not np.isfinite(baseline).all():
            raise AssertionError(f"Non-finite FKEM reference at {point}")

        def distance(flags, ss_tol):
            configure(flags, ss_tol)
            difference = np.asarray(read_vector(), dtype="float64") - baseline
            score = float(difference @ precision @ difference)
            if not np.isfinite(score):
                raise AssertionError(f"Non-finite projection score at {point}")
            return score, bool(np.any(difference))

        deltas = {}
        joint = {}
        try:
            # Vary one switch at a time for the individual decisions.
            for index, (key, name) in enumerate(self.observables):
                flags = tuple(int(j == index) for j in range(len(keys)))
                score, changed = distance(flags, 0.0)
                if not changed:
                    raise AssertionError(
                        f"{key} 1 gave the baseline vector bit for bit at "
                        f"{point}. Check the {name} switch and cache.",
                    )
                deltas[key] = score
                joint[flags] = score

            # The bank-wide selection is unknown until MPI gathers the
            # scores. Save the full masked distance for each combination,
            # including cross terms, while this cosmology is still loaded.
            if shear:
                for flags in product((0, 1), repeat=len(keys)):
                    tol = 0.0 if flags[-1] else self.shear_tolerance
                    if flags not in joint or tol != 0.0:
                        joint[flags], _ = distance(flags, tol)
                deltas["joint"] = joint
        finally:
            configure(exact, 0.0)
        returned = np.array(read_vector(), dtype="float64")
        if not np.array_equal(returned, baseline):
            largest = float(np.max(np.abs(returned - baseline)))
            raise AssertionError(
                f"After restoring FKEM the vector changed by {largest:.3e} "
                f"at {point}. Check the projection caches.",
            )
        return deltas

    def joint_scores(self, results, selected, bank):
        """Reject a failed joint selection even if individual scores passed."""
        flags = tuple(selected[key] for key, _ in self.observables)
        exact = (0,) * len(flags)
        values = []
        for i in range(len(results)):
            scores = results[i]["joint"]
            for setting in dict.fromkeys((exact, flags)):
                score = float(scores[setting])
                if not np.isfinite(score) or score >= self.scan.DELTA_CHI2_LIMIT:
                    label = "FKEM" if setting == exact else "combined projection"
                    raise AssertionError(
                        f"{bank} point {i + 1}: {label} {setting} has "
                        f"delta chi2 {score:.8g}, required < "
                        f"{self.scan.DELTA_CHI2_LIMIT}",
                    )
            values.append(scores[flags])
        return np.asarray(values)

    def decide(self,
        deltas,  # {likelihood key: float array (n_points,) of delta chi2}
        bank,  # "focused" (MCMC) or "broad" (postprocessing)
        mcmc=None,  # {likelihood key: 0 or 1}, the MCMC decision; broad only
    ):
        """Decide, per observable, whether the non-Limber calculation is needed.

        One point at or above scan.DELTA_CHI2_LIMIT is enough: the decision
        protects the worst point, not the typical one. On the broad sample the
        MCMC decision is a lower bound, because postprocessing must be at
        least as strict as the MCMC run it follows.

        Arguments:
          deltas = {likelihood key: float array (n_points,)}, one entry per observable
                   of self.observables.
          bank   = "focused" or "broad".
          mcmc   = {likelihood key: 0 or 1} on the broad sample; ignored on the
                   focused sample.

        Returns:
          {likelihood key: 0 (the non-Limber calculation is needed) or 1
          (Limber at every multipole suffices)}.

        Raises:
          ValueError when bank is unknown, when an observable has no points
          or a non-finite delta chi2, or when the broad sample has no MCMC
          decision for an observable.
        """
        if bank not in ("focused", "broad"):
            raise ValueError(f"unknown test sample {bank!r}; use focused or broad")
        selected = {}
        for key, unused_name in self.observables:
            column = np.asarray(deltas[key], dtype="float64")
            if 0 == column.size:
                raise ValueError(f"{key}: no delta chi2; every point needs a result")
            if not np.isfinite(column).all():
                raise ValueError(f"{key}: non-finite delta chi2 {column}")
            # 1 (Limber) unless one point reaches the limit
            value = 1
            if np.any(self.scan.DELTA_CHI2_LIMIT <= column):
                value = 0
            if "broad" == bank:
                if mcmc is None or mcmc.get(key) not in (0, 1):
                    raise ValueError(f"{key}: the broad decision needs the MCMC "
                                     f"value 0 or 1, got {mcmc}")
                if 0 == mcmc[key]:
                    value = 0
            selected[key] = value
        return selected


    def format_selection(self, selected):
        """Return the text of a decision, e.g. "adopt_limber_gs 0, adopt_limber_gg 0".

        Arguments:
          selected = {likelihood key: 0 or 1}, the return value of decide.

        Returns:
          the keys of selected in the order of OBSERVABLES, then
          SHEAR_SWITCH, each followed by its value.
        """
        parts = []
        for key, unused_name in (*OBSERVABLES, SHEAR_SWITCH):
            if key in selected:
                parts.append(f"{key} {selected[key]}")
        return ", ".join(parts)


    def parse_selection(self, text):
        """Read back a decision written by format_selection.

        Arguments:
          text = the text after a SELECTION_PREFIXES line.

        Returns:
          {likelihood key: 0 or 1}.

        Raises:
          ValueError when the text does not name every observable once with
          the value 0 or 1.
        """
        # Every observable needs exactly one binary decision; missing or repeated names
        # make selection ambiguous.
        selected = {}
        for part in text.strip().split(","):
            words = part.split()
            if (2 != len(words) or words[1] not in ("0", "1")
                    or words[0] in selected):
                raise ValueError(f"cannot read the decision {text!r}: each part must "
                                 "be a unique '<key> 0' or '<key> 1'; correct "
                                 "the record selection")
            selected[words[0]] = int(words[1])
        # Installation can run without a model. Accept the two-key
        # historical format and exactly the supported optical layouts.
        gs, gg = (item[0] for item in OBSERVABLES)
        ss = SHEAR_SWITCH[0]
        if set(selected) not in ({gs, gg}, {gs, gg, ss}, {ss}, {gg}, {gs, ss}, {gg, ss}):
            raise ValueError(f"Unexpected projection switches in {text!r}")
        return selected


    def recorded_selection(self,
        path,  # a record of this script
        bank,  # "focused" or "broad"
    ):
        """Return the decision of a record as {key: value}, or None when absent.

        Arguments:
          path = a record of this script.
          bank = the sample of the record; picks the SELECTION_PREFIXES line.

        Returns:
          the parsed decision, or None when the file is missing or has no line.
        """
        prefix = SELECTION_PREFIXES[bank]
        if not os.path.isfile(path):
            return None
        with open(path) as handle:
            for line in handle:
                if line.startswith(prefix):
                    return self.parse_selection(text=line[len(prefix):])
        return None


    def install(self,
        output_dir,  # the folder of the two records of a run
    ):
        """Copy both records into the published figures folder.

        The target is tests/data_vector/figures/, or the run's copy of it when
        run_end_to_end.sh sets COCOA_TEST_RUN (baseline_yamls.test_output).

        Arguments:
          output_dir = the folder of the two records.

        Returns:
          0; a changed decision prints a line that starts with "CHANGED".

        Raises:
          ValueError when a record is missing or names no decision.
        """
        from shared_test_units.baseline_yamls import test_output

        # check both records before copying either
        for bank in ("focused", "broad"):
            source = os.path.join(output_dir, LIMBER_RECORD_NAMES[bank])
            if self.recorded_selection(path=source, bank=bank) is None:
                raise ValueError(f"{source} is missing or names no decision; run "
                                 f"--bank {bank} with --output-dir {output_dir} first")
        for bank in ("focused", "broad"):
            source = os.path.join(output_dir, LIMBER_RECORD_NAMES[bank])
            target = test_output(
                tests_dir=self.scan.TESTS_DIR,
                relative=os.path.join("data_vector", "figures", LIMBER_RECORD_NAMES[bank]),
            )
            new = self.recorded_selection(path=source, bank=bank)
            old = self.recorded_selection(path=target, bank=bank)
            old_text = "none"
            if old is not None:
                old_text = self.format_selection(old)
            if os.path.abspath(source) != os.path.abspath(target):
                shutil.copyfile(source, target)
                print(f"Installed {target}", flush=True)
            if new == old:
                print(f"{bank}: decision unchanged: {self.format_selection(new)}", flush=True)
            else:
                print(f"CHANGED: {bank}: {self.format_selection(new)}; replaced record: "
                      f"{old_text}. The README section Limber at every multipole "
                      "quotes it.", flush=True)
        return 0


    def mcmc_bound(self,
        output_dir,  # folder of the records
    ):
        """Return (the MCMC decision, its source) for the broad decision.

        The non-Limber calculation is on by default: without the focused
        record the bound keeps it on for every observable of
        self.observables, and only a check that passes at every point turns
        it off.

        With cosmic shear, a focused record without an adopt_limber_ss
        decision gives adopt_limber_ss 0 (FKEM shear): no score in that
        record tested Limber shear.

        Arguments:
          output_dir = the folder of the focused record.

        Returns:
          ({likelihood key: 0 or 1}, text naming where it came from).
        """
        path = os.path.join(output_dir, LIMBER_RECORD_NAMES["focused"])
        selected = self.recorded_selection(path=path, bank="focused")
        if selected is not None:
            if SHEAR_SWITCH in self.observables:
                # No old score can certify the Limber shear approximation.
                selected.setdefault("adopt_limber_ss", 0)
            return selected, f"the MCMC decision of {LIMBER_RECORD_NAMES['focused']}"
        default = {key: 0 for key, unused_name in self.observables}
        return default, f"non-Limber, the default: {LIMBER_RECORD_NAMES['focused']} is absent"


    def write_record(self,
        header,  # list of header lines
        deltas,  # {likelihood key: (n_points,) delta chi2}
        held,  # (n_points,) boolean held flags
        bank,  # "focused" or "broad"
        footer,  # list of lines after the tables
        record,  # path of the record
    ):
        """Print the per-point table and the summary, and write the record.

        Arguments:
          header = list of header lines; each is written after "# ".
          deltas = {likelihood key: (n_points,) delta chi2 of Limber against
                   the baseline}.
          held   = (n_points,) boolean, True for a held point.
          bank   = "focused" or "broad"; the broad summary splits the points
                   into drawn and held.
          footer = list of lines after the tables; each is written after "# ".
          record = path of the record.

        Returns:
          nothing; the record file is rewritten.
        """

        # Broad records split held and drawn points before the per-observable summary.
        groups = [(bank, np.ones(len(held), dtype=bool))]
        if "broad" == bank:
            groups = [("drawn", np.logical_not(held)), ("held", held)]
        lines = []
        for line in header:
            lines.append("# " + line)
        lines.append("")
        # the per-point table, in the order of the point table

        # The first table preserves each point and observable in its original order.
        titles = []
        for key, name in self.observables:
            titles.append(f"{name} ({key} 1)")
        lines.append(f"| point | sample | {' | '.join(titles)} |")
        lines.append("|---" * (2 + len(self.observables)) + "|")

        # Each row labels whether the point was held or newly drawn.
        for index in range(len(held)):
            sample = bank
            if "broad" == bank:
                sample = "drawn"
                if held[index]:
                    sample = "held"
            cells = []
            for key, unused_name in self.observables:
                cells.append(f"{deltas[key][index]:.4g}")
            lines.append(f"| {index + 1} | {sample} | {' | '.join(cells)} |")
        lines.append("")
        # the summary: per observable and group, the largest, the median and
        # the count at or above the limit

        # The second table summarizes the same errors by observable and point group.
        group_titles = []
        for name, unused_selected in groups:
            group_titles.append(f"{name}: max / median / >= 0.2")
        lines.append(f"| observable | {' | '.join(group_titles)} | all: max |")
        lines.append("|---" * (2 + len(groups)) + "|")

        # Each observable gets a row of statistics over the same selected groups.
        for key, name in self.observables:
            cells = []
            for unused_group, selected in groups:
                (
                    largest,
                    median,
                    above,
                    count,
                ) = self.scan.group_statistics(deltas=deltas[key], selected=selected)
                cells.append(f"{self.scan.format_number(largest)} / "
                             f"{self.scan.format_number(median)} / {above} of {count}")
            lines.append(f"| {name} | {' | '.join(cells)} | "
                         f"{self.scan.format_number(float(np.max(deltas[key])))} |")
        lines.append("")

        # Append the verdict after both tables and save exactly what was printed.
        for line in footer:
            lines.append("# " + line)
        text = "\n".join(lines) + "\n"
        print(text, flush=True)
        parent = os.path.dirname(os.path.abspath(record))
        os.makedirs(parent, exist_ok=True)
        with open(record, "w") as f:
            f.write(text)
        print(f"record written: {record}", flush=True)


    def summarize(self,
        gathered,  # one (results, failure) per process
        inputs,  # the return value of scan.load_scan_inputs
        context,  # dict of the header facts: recorded, shipped, space, ...
    ):
        """Collect the scores, decide and write the record (rank 0).

        Arguments:
          gathered = list with one (results, failure) per process; results =
                     {point index: {likelihood key: delta chi2}}, plus "joint"
                     with cosmic shear (see scan_point), failure = None or
                     the error text of the process.
          inputs   = the return value of scan.load_scan_inputs.
          context  = dict of the header facts: camb_physics, recorded,
                     shipped, space, threads, size and record.

        Returns:
          0.

        Raises:
          RuntimeError when a process failed or a point has no result.
        """
        points = inputs["points"]
        bank = inputs["bank"]
        results = {}
        for part_results, part_failure in gathered:
            if part_failure is not None:
                raise RuntimeError(f"the scan failed: {part_failure}")
            results.update(part_results)
        if len(results) != len(points):
            raise RuntimeError(f"{len(points) - len(results)} points have no result")
        # Step 1: one column of delta chi2 per observable, in point order.
        deltas = {}
        for key, unused_name in self.observables:
            column = np.zeros(len(points))
            for index in range(len(points)):
                column[index] = results[index][key]
            deltas[key] = column
        # Step 2: the decision (it reads only delta chi2).
        label = "MCMC"
        mcmc = None
        bound_line = "bound: none (the focused points decide MCMC alone)"
        rule_tail = ""
        if "broad" == bank:
            label = "postprocessing"
            mcmc, source = self.mcmc_bound(output_dir=os.path.dirname(context["record"]))
            bound_line = f"bound: {self.format_selection(mcmc)} ({source})"
            rule_tail = ", or when the bound sets its key to 0"
        selected = self.decide(deltas=deltas, bank=bank, mcmc=mcmc)
        joint = None
        if SHEAR_SWITCH in self.observables:
            joint = self.joint_scores(results, selected, bank)
        # Step 3: the record.
        camb_text = []
        for key in context["camb_physics"]:
            camb_text.append(f"{key} {context['camb_physics'][key]}")
        likelihood_text = []
        for key in context["recorded"]:
            likelihood_text.append(f"{key} {context['recorded'][key]}")
        n_held = int(np.sum(inputs["held"]))
        header = [
            f"Limber at every multipole: {self.project_name} {inputs['example']} "
            f"({context['space']} space): the {label} decision from the {bank} points",
            "script: tests/data_vector/nonlimber_limber_scan.py",
            f"configuration: {inputs['configuration']}, the N-random-models example",
            f"points: {inputs['archive']} (sha256 {inputs['archive_sha256']}), "
            f"{len(points)} points: {len(points) - n_held} drawn, {n_held} held",
            "CAMB: " + ", ".join(camb_text),
            "baseline likelihood (active projection switches 0): "
            + ", ".join(likelihood_text),
            f"the example ships {self.format_selection(context['shipped'])}",
            f"threads: {context['threads']} OpenMP per process, {context['size']} "
            "process(es); no times are measured",
            "delta chi2 = (d_Limber - d)^T C^-1 (d_Limber - d): d the baseline, "
            "d_Limber the same with one switch at 1, C^-1 the masked inverse "
            f"covariance; '>= 0.2' counts the points at or above {self.scan.DELTA_CHI2_LIMIT}",
            "state checks at every point: each Limber vector differs from the "
            "baseline, and the restored switches give back the Cobaya vector bit for bit",
        ]
        footer = [
            f"rule: an observable needs the non-Limber calculation (its key 0) when "
            f"delta chi2 >= {self.scan.DELTA_CHI2_LIMIT} at any of the {len(points)} "
            f"points{rule_tail}",
            bound_line,
        ]
        for key, name in self.observables:
            above = int(np.sum(self.scan.DELTA_CHI2_LIMIT <= deltas[key]))
            verdict = "Limber suffices"
            if 0 == selected[key]:
                verdict = "the non-Limber calculation is needed"
            footer.append(f"{name}: {above} of {len(points)} points at or above "
                          f"{self.scan.DELTA_CHI2_LIMIT}; {label}: {verdict} ({key} "
                          f"{selected[key]})")
        # the prefix without its leading "# ", which write_record adds back
        if joint is not None:
            footer.append(f"combined selection: max delta chi2 {max(joint):.8g} "
                          f"at {bank} point {int(np.argmax(joint)) + 1}")
            for i, score in enumerate(joint):
                footer.append(f"combined {bank} point {i + 1}: {score:.8g}")
        footer.append(SELECTION_PREFIXES[bank][2:] + self.format_selection(selected))
        self.write_record(
            header=header,
            deltas=deltas,
            held=inputs["held"],
            bank=bank,
            footer=footer,
            record=context["record"],
        )
        return 0


    def main(self):
        """Run the scan of one sample, the dry run, or the installer.

        Returns:
          the exit status: 0 once every point has a result.
        """
        parser = argparse.ArgumentParser(description=self.module_doc.split("\n")[0])
        parser.add_argument("--bank", choices=("focused", "broad"), default="focused",
                            help="25 focused points (MCMC) or 50 broad and held "
                                 "(postprocessing)")
        parser.add_argument("--output-dir", default=None,
                            help="folder of the records "
                                 "(default chains/nonlimber_limber_scan)")
        parser.add_argument("--dry-run", action="store_true",
                            help="score the first point only; write nothing")
        parser.add_argument("--install", action="store_true",
                            help="copy both records of --output-dir into figures/; "
                                 "no model")
        parser.add_argument("--mpi", action="store_true",
                            help="split the points over the MPI processes of mpirun")
        args = parser.parse_args()
        output_dir = args.output_dir
        if output_dir is None:
            output_dir = os.path.join(os.path.dirname(self.scan.TESTS_DIR), "chains",
                                      "nonlimber_limber_scan")
        output_dir = os.path.abspath(output_dir)
        record = os.path.join(output_dir, LIMBER_RECORD_NAMES[args.bank])
        if args.dry_run and args.mpi:
            parser.error("--dry-run runs in one process; drop --mpi")
        if args.install and (args.dry_run or args.mpi):
            parser.error("--install only copies records; drop --dry-run and --mpi")
        if args.install:
            return self.install(output_dir=output_dir)
        communicator = None
        rank = 0
        size = 1
        if args.mpi:
            from mpi4py import MPI

            communicator = MPI.COMM_WORLD
            rank = communicator.Get_rank()
            size = communicator.Get_size()
        else:
            # the launchers of Open MPI, MPICH, PMIx and MVAPICH set one of
            # these; without --mpi every process would repeat the scan
            for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE",
                        "MV2_COMM_WORLD_SIZE"):
                if 1 < int(os.environ.get(key, "1")):
                    parser.error("use --mpi under mpirun")
        threads = required_omp_threads()

        # Step 1: the configuration, the points and the CAMB physics check
        # (golden rule 13), before the model is built.
        self.scan.prepare_environment()
        inputs = self.scan.load_scan_inputs(bank=args.bank)
        camb_physics = self.scan.check_camb_physics(
            info=inputs["info"],
            configuration=inputs["configuration"],
        )
        points = inputs["points"]
        # The values the example ships (update_info fills in the defaults of
        # the class yaml), then the baseline: every switch of the blocks the
        # likelihood computes at 0, non-Limber.
        #
        # With cosmic shear, the baseline also sets nonlimber_tolerance_ss to
        # 0 and lmax_nonlimber to at least 400. shear_tolerance_for_bank
        # gives the shear tolerance of the combined scores of scan_point:
        # the shipped nonlimber_tolerance_ss on the focused sample (MCMC),
        # 0 on the broad sample (postprocessing). These are scan settings
        # only; the class yaml and the example keep their values, and the
        # record's decision gives the choice for MCMC or postprocessing.
        from copy import deepcopy
        from cobaya.input import update_info

        resolved = update_info(deepcopy(inputs["info"]))
        block = inputs["info"]["likelihood"][inputs["likelihood"]]
        self.observables = limber_observables(inputs["likelihood"])
        options = resolved["likelihood"][inputs["likelihood"]]
        if SHEAR_SWITCH in self.observables:
            self.shear_tolerance = shear_tolerance_for_bank(options, args.bank)
            block["nonlimber_tolerance_ss"] = 0.0
            block["lmax_nonlimber"] = max(400, options["lmax_nonlimber"])
        shipped = {}
        for key, unused_name in self.observables:
            shipped[key] = int(resolved["likelihood"][inputs["likelihood"]][key])
            block[key] = 0

        # Step 2: the model and the settings every row shares.
        local = {}
        failure = None
        with self.scan.build_model(info=inputs["info"]) as model:
            like = model.likelihood[inputs["likelihood"]]
            recorded = {}
            for key in LIMBER_RECORDED_KEYS:
                if key.endswith("_ss") and SHEAR_SWITCH not in self.observables:
                    continue
                recorded[key] = getattr(like, key)
            for key, _ in self.observables:
                if recorded[key] != 0:
                    raise AssertionError(f"Reference retained {key} = {recorded[key]}")
            if SHEAR_SWITCH in self.observables and recorded["nonlimber_tolerance_ss"] != 0.0:
                raise AssertionError("Shear reference retained an early exit")
            (
                ci,
                read_vector,
                precision,
                space,
            ) = self.scan.vector_reader(model=model)
            print(f"plan: {args.bank} sample, {len(points)} points ({inputs['archive']}), "
                  f"{space} space, {threads} OpenMP threads x {size} process(es); "
                  f"record {record}", flush=True)
            recorded_text = []
            for key in recorded:
                recorded_text.append(f"{key} {recorded[key]}")
            print("baseline likelihood: " + ", ".join(recorded_text), flush=True)
            print(f"the example ships {self.format_selection(shipped)}", flush=True)
            if args.dry_run:
                deltas = self.scan_point(
                    model=model,
                    ci=ci,
                    read_vector=read_vector,
                    precision=precision,
                    point=points[0],
                )
                for key, name in self.observables:
                    print(f"first point: {name} ({key} 1): delta chi2 {deltas[key]:.4g}")
                print("dry run: nothing written", flush=True)
                return 0

            # Step 3: this process's points: rank, rank + size, ...
            try:
                for index in range(rank, len(points), size):
                    local[index] = self.scan_point(
                        model=model,
                        ci=ci,
                        read_vector=read_vector,
                        precision=precision,
                        point=points[index],
                    )
                    print(f"  rank {rank}: point {index + 1}/{len(points)} done",
                          flush=True)
            except Exception as error:
                if communicator is None:
                    raise
                # every process must reach the gather below, or the others wait
                traceback.print_exc()
                failure = f"rank {rank}: {type(error).__name__}: {error}"

        # Step 4: rank 0 decides and writes the record.
        gathered = [(local, failure)]
        if communicator is not None:
            gathered = communicator.gather(gathered[0], root=0)
        status = 0
        if 0 == rank:
            try:
                status = self.summarize(
                    gathered=gathered,
                    inputs=inputs,
                    context={
                        "camb_physics": camb_physics,
                        "recorded": recorded,
                        "shipped": shipped,
                        "space": space,
                        "threads": threads,
                        "size": size,
                        "record": record,
                    },
                )
            except Exception:
                if communicator is None:
                    raise
                # the other processes wait in the broadcast below; -1 tells
                # them to stop with an error instead of waiting forever
                traceback.print_exc()
                status = -1
        if communicator is not None:
            status = communicator.bcast(status, root=0)
        if 0 > status:
            raise RuntimeError("rank 0 could not summarize the scan (traceback above)")
        return status
