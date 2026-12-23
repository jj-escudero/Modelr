"""Cooperating offline Paint reviewers share one GPU decoder per user.
The descriptor must be passed to the child: killing its launcher does not
make the hardware free while the child is still using its model weights.
"""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import stat
import tempfile


@contextmanager
def decoder_slot(directory=None):
    path = Path(directory or tempfile.gettempdir()) / f"modelr-pbr-review-{os.getuid()}.lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise ValueError("unexpected decoder lock owner or type")
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
    finally:
        # Keep the inode in place so waiters always contend on the same lock.
        os.close(fd)
