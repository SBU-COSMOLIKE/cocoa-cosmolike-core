"""Find Clang and the headers for documentation without building the library."""

from functools import lru_cache
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig

from clang.cindex import Config
from hawkmoth.util import readthedocs
import pybind11
from sphinx.domains.c import CFunctionObject
from sphinx.domains.cpp import CPPFunctionObject


def _output(*args):
    return subprocess.check_output(args, text=True).strip()


def _compiler():
    # Prefer the version installed by the two Ubuntu jobs. On a Mac, use the
    # compiler that belongs to libclang so its intrinsic headers agree.
    if os.environ.get("DOCS_CLANG"):
        return Path(os.environ["DOCS_CLANG"]).resolve()
    if clang := shutil.which("clang-18"):
        return Path(clang).resolve()
    if sys.platform == "darwin":
        for packages in (Path("/opt/homebrew/opt"), Path("/usr/local/opt")):
            prefixes = [packages / "llvm@18", packages / "llvm"]
            prefixes.extend(sorted(packages.glob("llvm@[0-9]*"), reverse=True))
            for prefix in prefixes:
                candidate = prefix / "bin/clang"
                if candidate.is_file():
                    return candidate.resolve()
    if clang := shutil.which("clang"):
        return Path(clang).resolve()
    raise FileNotFoundError("Install Clang or set DOCS_CLANG to its executable.")


def _library(compiler):
    if os.environ.get("READTHEDOCS") and shutil.which("llvm-config"):
        readthedocs.clang_setup()
    # Some Ubuntu images install only the versioned llvm-config binary.
    directories = [compiler.parent.parent / "lib"]
    if os.environ.get("LIBCLANG_PATH"):
        directories.insert(0, Path(os.environ["LIBCLANG_PATH"]))
    llvm = shutil.which("llvm-config-18") or shutil.which("llvm-config")
    if llvm:
        directories.append(Path(_output(llvm, "--libdir")))
    for directory in directories:
        for name in ("libclang.dylib", "libclang.so", "libclang.so.1"):
            path = directory / name
            if path.is_file():
                Config.set_library_file(str(path))
                return
    # Otherwise let the Python bindings use the system library search path.


def configure(docs, source, config):
    """Let Hawkmoth choose C or C++ header mode from the directive and suffix."""
    compiler = _compiler()
    _library(compiler)
    config["hawkmoth_compiler"] = str(compiler)
    config["hawkmoth_root"] = str(source)
    includes = [Path("/usr/include/hdf5/serial")]
    extra = os.environ.get("DOCS_INCLUDE_DIRS", "")
    includes.extend(Path(p) for p in extra.split(os.pathsep) if p)
    # OpenMP headers can live with the compiler or in the LLVM prefix.
    resource = Path(_output(compiler, "-print-resource-dir"))
    for directory in (resource / "include", compiler.parent.parent / "include"):
        if (directory / "omp.h").is_file():
            includes.append(directory)
            break
    # The staged directory is created later, in the builder-inited hook.
    # Its include path is required on the first build as well as on rebuilds.
    config["hawkmoth_clang"] = [
        f"-I{source}",
        "-fopenmp", "-DHAVE_INLINE", "-DLOG_USE_COLOR", "-DMAX_SIZE_ARRAYS=128",
        *(f"-I{path}" for path in includes if path.is_dir()),
    ]
    # Several C headers hide complex values and SIMD declarations in C++.
    config["hawkmoth_clang_c"] = ["-std=gnu99"]
    config["hawkmoth_clang_cpp"] = [
        "-std=c++23", "-DARMA", "-DARMA_DONT_PRINT_FAST_MATH_WARNING",
        "-DPYBIND11", "-DCOSMOLIKE_STANDALONE_EXCEPTIONS",
        f"-I{docs / '_stubs'}", f"-I{pybind11.get_include()}",
        f"-I{sysconfig.get_path('include')}",
    ]


# Hawkmoth prints the element type and array bound before the pointer.
# Recover the C spelling of a pointer to a row, e.g. int (*terms)[Ncols].
class CFunction(CFunctionObject):
    def handle_signature(self, sig, signode):
        sig = re.sub(r"\bint\[(\w+)\] \*(\w+)", r"int (*\2)[\1]", sig)
        return super().handle_signature(sig, signode)


@lru_cache(maxsize=1)
def _method_names(source):
    """Index class-qualified definitions by the line of their comment."""
    lines = Path(source).read_text(encoding="utf-8").splitlines()
    names = {}
    comment = None
    for number, line in enumerate(lines, 1):
        if line.lstrip().startswith("/**"):
            comment = number
        if comment is None or line.lstrip().startswith("*"):
            continue
        match = re.search(r"\b((?:\w+::)+)(~?\w+)\s*\(", line)
        if match:
            names[comment] = match.groups()
        if match or "{" in line or ";" in line:
            comment = None
    return names


class CppFunction(CPPFunctionObject):
    def handle_signature(self, sig, signode):
        # For out-of-line definitions Hawkmoth omits the owner, making get()
        # on the 3PCF physics model look identical to get() on its grid.
        if signode.source and signode.source.endswith(".cpp"):
            method = _method_names(signode.source).get(signode.line + 1)
            if method:
                owner, name = method
                sig = re.sub(rf"(?<!:)\b{re.escape(name)}(?=\()", owner + name, sig, count=1)
        return super().handle_signature(sig, signode)


def setup(app):
    app.add_directive_to_domain("c", "function", CFunction, override=True)
    app.add_directive_to_domain("cpp", "function", CppFunction, override=True)
