import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile


def output(*command):
    return subprocess.check_output(command, text=True)


def check_linux(libraries):
    providers = {"dgemm_": [], "dgesdd_": [], "openblas_set_num_threads": []}
    for path in libraries:
        needed = re.findall(r"\(NEEDED\).*?\[(.*?)\]", output("readelf", "-d", path))
        print(path.name, "needs", *needed)
        if path.name.startswith("libhdf5"):
            assert "libz.so.1" in needed, needed
        if not path.name.startswith(("libopenblas", "libblas", "liblapack")):
            continue
        symbols = output("nm", "-D", "--defined-only", path)
        for symbol in providers:
            if re.search(rf" {symbol}(@\S+)?$", symbols, re.MULTILINE):
                providers[symbol].append(path.name)
    print("BLAS and LAPACK providers", providers)
    assert all(len(names) == 1 for names in providers.values()), providers
    assert len({names[0] for names in providers.values()}) == 1, providers
    runtimes = [p.name for p in libraries if p.name.startswith(("libgomp", "libomp", "libiomp"))]
    assert len(runtimes) == 1 and runtimes[0].startswith("libgomp"), runtimes


def check_macos(libraries):
    private_name = "libcosmolike_omp.dylib"
    forbidden = ("libomp", "libgomp", "libiomp")
    allowed = ("_omp_", "_ompc_", "_kmp_", "_kmpc_", "___kmpc_", "_GOMP_", "_OMP_", "_KMP_")
    private = [p for p in libraries if p.name == private_name]
    assert len(private) == 1 and private[0].parent.name == ".dylibs", private
    runtime = private[0]
    extensions = []
    imported = {}
    for path in libraries:
        assert not path.name.startswith(forbidden), path
        assert b"__KMP_REGISTERED_LIB_" not in path.read_bytes(), path
        dylib_names = [
            Path(line.strip().split(" (compatibility version", 1)[0]).name
            for line in output("otool", "-L", path).splitlines()[1:]
        ]
        print(path.name, "needs", *dylib_names)
        assert not any(name.startswith(forbidden) for name in dylib_names), path
        if path.name.startswith(("_cosmolike_core", "_native")) and path.suffix == ".so":
            extensions.append(path.name)
            assert private_name in dylib_names, (path, dylib_names)
        if path != runtime and private_name in dylib_names:
            imported[path.name] = {
                name for name in output("nm", "-uj", path).splitlines()
                if name.startswith(allowed)
            }
    assert len(extensions) == 2, extensions
    assert "weak external" not in output("nm", "-gmU", runtime)
    header = output("otool", "-hv", runtime)
    assert "WEAK_DEFINES" not in header, header
    symbols = set(output("nm", "-gjU", runtime).splitlines())
    assert symbols and all(name.startswith(allowed) for name in symbols), symbols
    assert "_omp_get_max_threads" in symbols
    for name, imports in imported.items():
        assert imports <= symbols, (name, imports - symbols)
        print(name, "OpenMP imports supported", len(imports))
    assert b"__CL_KMP_REG_" in runtime.read_bytes(), runtime


def check_wheel(wheel):
    print("Checking", wheel.name)
    with tempfile.TemporaryDirectory() as temp, ZipFile(wheel) as archive:
        libraries = []
        for name in archive.namelist():
            if not (name.endswith(".dylib") or re.search(r"[.]so(\.|$)", name)):
                continue
            libraries.append(Path(archive.extract(name, temp)))
        names = [p.name for p in libraries]
        assert any(n.startswith("libhdf5") for n in names), names
        unwanted = ("libspdlog", "libcurl", "libcrypto", "libssl", "libsz.", "libsz-")
        assert not any(n.startswith(unwanted) for n in names), names
        if sys.platform == "darwin":
            assert not any(n.startswith("libc++.") for n in names), names
            hdf = next(p for p in libraries if p.name.startswith("libhdf5"))
            assert "/usr/lib/libz.1.dylib" in output("otool", "-L", hdf)
            check_macos(libraries)
        else:
            check_linux(libraries)


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        check_wheel(Path(filename))
