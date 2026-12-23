import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def output(*args):
    return subprocess.check_output(args, text=True)


def dependencies(path):
    # The first entry for a dylib is its install name.
    lines = output("otool", "-L", path).splitlines()[2:]
    return [line.strip().split(" (compatibility version", 1)[0] for line in lines]


def runtime_paths(path):
    load_commands = output("otool", "-l", path)
    return [
        Path(value.replace("@loader_path", str(path.parent), 1))
        for value in re.findall(r"cmd LC_RPATH\s+cmdsize \d+\s+path (.*?) \(offset \d+\)", load_commands)
    ]


def stage_libraries(prefix, roots, names):
    libdir = prefix / "lib"
    private_omp = libdir / "libcosmolike_omp.dylib"
    assert private_omp.is_file(), private_omp

    def resolve(name, owner=None):
        if name.startswith("@loader_path/") and owner is not None:
            return (owner.parent / name.removeprefix("@loader_path/")).resolve(strict=True)
        search_roots = roots
        if owner is not None:
            search_roots = [owner.parent, *runtime_paths(owner), *roots]
        if name.startswith("@rpath/"):
            name = name.removeprefix("@rpath/")
        path = Path(name)
        if path.is_absolute():
            return path.resolve(strict=True)
        for root in search_roots:
            candidate = root / path
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(f"{name} referenced by {owner}; searched {search_roots}")

    staged = {}

    def stage(source):
        if source in staged:
            return staged[source]
        target = libdir / source.name
        assert not target.exists(), f"Conflicting library basename: {source} -> {target}"
        shutil.copy2(source, target)
        target.chmod(0o755)
        staged[source] = target
        changes = []
        for dep in dependencies(source):
            if dep.startswith(("/usr/lib/", "/System/Library/")):
                continue
            if re.match(r"lib(?:omp|gomp|iomp).*\.dylib$", Path(dep).name):
                replacement = private_omp
            else:
                replacement = stage(resolve(dep, source))
            changes.extend(("-change", dep, str(replacement)))
        print(f"Staged {source} -> {target}", flush=True)
        subprocess.run(["install_name_tool", "-id", str(target), *changes, target], check=True)
        subprocess.run(["codesign", "--force", "--sign", "-", target], check=True)
        return target

    for name in names:
        target = stage(resolve(name))
        alias = libdir / name
        if alias != target:
            assert not alias.exists() or alias.resolve() == target, alias
            if not alias.exists():
                alias.symlink_to(target.name)


if __name__ == "__main__":
    roots = [
        Path(root) / "lib"
        for root in os.environ["CMAKE_PREFIX_PATH"].split(os.pathsep)
        if root
    ]
    stage_libraries(Path(sys.argv[1]).resolve(), roots, sys.argv[2:])
