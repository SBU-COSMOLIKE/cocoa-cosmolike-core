"""Load an explicitly selected three-point binding and project test inputs.

How to read this module
-----------------------
Read selected_module for the compiled extension selection, then
selected_helper for its project input file. Python finds the extension by
its import name on sys.path. Supply the helper as a file path. A missing name skips
optional native tests, while a missing helper path raises an input error.
"""

import importlib
import importlib.util
import os
from pathlib import Path
import sys

import pytest


def selected_module():
    """Return the selected extension or skip an optional native check.

    The import name comes from the caller's process environment. A compiled
    extension must already be on the import path for this check.
    """
    name = os.environ.get("COCOA_3PCF_MODULE")
    if not name:
        pytest.skip(
            "Set COCOA_3PCF_MODULE to run this optional native check",
            allow_module_level=True,
        )
    return importlib.import_module(name)


def selected_helper():
    """Load the project input module from its explicit path once per process.

    The fixed module name keeps all users in this process on one controlled
    input module. Run another project in a separate process.
    """
    # Resolve a single explicit helper path so tests cannot pick up another
    # project's input helper from the module search path.
    name = os.environ.get("COCOA_3PCF_TEST_HELPER")
    if not name:
        raise ValueError(
            "COCOA_3PCF_TEST_HELPER is unset; give the project input file path"
        )
    path = Path(name).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"COCOA_3PCF_TEST_HELPER={path} is not a file; select the "
            "project's controlled-input Python module"
        )
    module_name = "cocoa_selected_3pcf_test_helper"
    if module_name not in sys.modules:
        # Register before execution so imports within the helper see this same
        # module object. Remove it if execution fails to avoid a partial cache.
        specification = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(specification)
        sys.modules[module_name] = module
        try:
            specification.loader.exec_module(module)
        except BaseException:
            del sys.modules[module_name]
            raise
    return sys.modules[module_name]
