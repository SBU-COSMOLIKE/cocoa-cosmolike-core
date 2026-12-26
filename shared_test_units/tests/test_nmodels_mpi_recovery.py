"""Check manifest recovery with no directory locks and several MPI ranks."""

from concurrent.futures import ThreadPoolExecutor
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
from threading import Barrier, local
from types import SimpleNamespace

import pytest

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from shared_test_units import freeze
from shared_test_units.worker_process import run_worker


def test_directory_lock_errors(tmp_path):
    """A failed lock can be optional. Open, body and unrelated errors cannot."""
    # Audit hooks last for the interpreter lifetime. Exercise the actual
    # fcntl call in a child so other tests never see the injected errors.
    result = run_worker(
        [sys.executable, "-B", str(Path(__file__)), "locks", str(tmp_path)],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Continuing unlocked" in result.stderr
    assert "checked lock errors" in result.stdout


def _lock_errors(root):
    manifest = root / "manifest.json"
    handles = []

    def reject(event, args):
        if event == "fcntl.flock":
            handles.append(args[0])
            raise OSError(code, os.strerror(code))

    sys.addaudithook(reject)
    for code in (errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP, errno.ENOLCK,
                 errno.EINVAL, errno.EACCES, errno.EBADF):
        with freeze._nmodels_manifest_lock(manifest, fcntl.LOCK_EX):
            assert os.fstat(handles[-1]).st_ino == root.stat().st_ino
        with pytest.raises(OSError) as closed:
            os.fstat(handles[-1])
        assert closed.value.errno == errno.EBADF

    with pytest.raises(FileNotFoundError):
        with freeze._nmodels_manifest_lock(root / "missing" / "file", fcntl.LOCK_SH):
            pytest.fail("missing directory accepted")
    with pytest.raises(OSError, match="body failure"):
        with freeze._nmodels_manifest_lock(manifest, fcntl.LOCK_SH):
            raise OSError(errno.EACCES, "body failure")
    code = errno.EIO
    with pytest.raises(OSError) as exc:
        with freeze._nmodels_manifest_lock(manifest, fcntl.LOCK_EX):
            pytest.fail("unrelated lock failure was hidden")
    assert exc.value.errno == errno.EIO
    with pytest.raises(OSError) as closed:
        os.fstat(handles[-1])
    assert closed.value.errno == errno.EBADF
    assert not list(root.iterdir())
    print("checked lock errors")


@pytest.mark.parametrize("state", [
    "installed", "discard", "inconsistent", "reader_error", "focused", "current_prior",
])
def test_mpi_recovers_once(tmp_path, state):
    """Every rank receives the same result, including rank-local failures."""
    result = run_worker(
        [sys.executable, "-B", str(Path(__file__)), state, str(tmp_path)],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Continuing unlocked" in result.stderr
    assert "only rank zero acquired locks" in result.stdout


class _Rank:
    """Synchronize three local participants at both collective operations."""

    def __init__(self, rank, group):
        self.rank = rank
        self.group = group

    def Get_rank(self):
        return self.rank

    def bcast(self, value, root):
        assert root == 0
        if self.rank == root:
            self.group.status = value
        self.group.barrier.wait()
        return self.group.status

    def allgather(self, value):
        self.group.messages[self.rank] = value
        self.group.barrier.wait()
        return self.group.messages


def _mpi_recovery(root, state):
    directory = root / "frozen"
    directory.mkdir()
    archive = directory / "nmodels_example1.npz"
    manifest = root / "manifest_sha256.json"
    pending = manifest.with_name(f".{manifest.name}.nmodels-pending.tmp")
    key = archive.relative_to(root).as_posix()

    def hashes():
        return {key: hashlib.sha256(archive.read_bytes()).hexdigest()}

    def record():
        return json.dumps({"_comment": freeze.MANIFEST_COMMENT, "files": hashes()})

    archive.write_bytes(b"old")
    manifest.write_text(record())
    archive.write_bytes(b"new")
    pending.write_text(record())
    if state == "discard":
        archive.write_bytes(b"old")
    if state == "inconsistent":
        archive.write_bytes(b"unrelated")

    rank = local()
    locking = []
    readers = []

    def reject(event, args):
        if event == "fcntl.flock":
            locking.append(rank.index)
            raise OSError(errno.ENOLCK, "locks unavailable")

    def verify():
        readers.append(rank.index)
        assert not pending.exists()
        assert json.loads(manifest.read_text())["files"] == hashes()
        if state == "reader_error" and rank.index == 1:
            raise ValueError("reader failed")

    # A tiny local interface records thread setup without loading a survey.
    # Each rank reaches this call on the focused and current-prior routes.
    interface = root / "interface"
    interface.mkdir()
    (interface / "rank_interface.py").write_text(
        "teams = []\n"
        "def set_omp_threads(n):\n"
        "    teams.append(n)\n"
    )
    u = SimpleNamespace(
        MANIFEST_FILE=manifest, FROZEN_DIR=directory,
        compute_manifest=hashes, verify_frozen=verify, TESTS_DIR=root / "tests",
        NMODELS_CURRENT_PRIOR=state == "current_prior",
        _H=SimpleNamespace(interface_module="rank_interface"),
        _cct=SimpleNamespace(REQUIRED_OMP_THREADS="2"),
    )
    group = SimpleNamespace(barrier=Barrier(3, timeout=10), messages=[None]*3)

    def run(index):
        rank.index = index
        try:
            freeze._nmodels_mpi_preflight(u, _Rank(index, group), focused=state == "focused")
        except RuntimeError as error:
            return str(error)
        return None

    sys.addaudithook(reject)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(run, [2, 1, 0]))
    assert locking and set(locking) == {0}
    assert len(set(results)) == 1
    if state == "inconsistent":
        assert not readers and pending.is_file()
        assert "rank 0" in results[0] and "disagree" in results[0]
    else:
        assert sorted(readers) == [0, 1, 2]
        assert set(root.iterdir()) == {directory, manifest, interface}
        if state == "reader_error":
            assert "rank 1" in results[0] and "reader failed" in results[0]
        else:
            assert results == [None]*3
    if state in ("focused", "current_prior"):
        assert sys.modules["rank_interface"].teams == [2, 2, 2]
    else:
        assert "rank_interface" not in sys.modules
    print("only rank zero acquired locks")


if __name__ == "__main__":
    case, folder = sys.argv[1:]
    if case == "locks":
        _lock_errors(Path(folder))
    else:
        _mpi_recovery(Path(folder), case)
