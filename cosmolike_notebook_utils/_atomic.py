"""Private temporary archive files with ordinary process-umask permissions."""

from contextlib import suppress
import os
from pathlib import Path
import secrets


def _open_atomic_temp(directory, prefix, suffix):
    """Return a new binary stream and path in directory for atomic publishing."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW

    for _ in range(10):
        path = Path(directory) / f"{prefix}{secrets.token_hex(8)}{suffix}"
        try:
            fd = os.open(path, flags, 0o666)
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError("could not create a unique temporary archive")

    try:
        return os.fdopen(fd, "wb"), path
    except BaseException:
        with suppress(OSError):
            os.close(fd)
        with suppress(OSError):
            path.unlink()
        raise
