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
        else:
            check_linux(libraries)


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        check_wheel(Path(filename))
