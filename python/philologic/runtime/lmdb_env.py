#!/var/lib/philologic5/philologic_env/bin/python3
"""Read-only LMDB environments shared by all the threads of a process, and kept open from one search to the next.

An LMDB environment can only be opened once per process: py-lmdb raises "already open in this process" when a thread
opens a database that another thread has open. Searches opening the database they need therefore go through
lmdb_env(), which hands out the same environment to all its users. It stays open once they are done, so that the next
search finds the index mapped (opened again, a search has its pages to map again: a third of the time of a big one).

It is opened again when the database's files are replaced (a reload), the replaced ones closed once their users are
done with them (or theirs again if they are put back meanwhile). Those no one uses are closed when their files are
removed or changed (checked one at a time, one each time an environment is handed out: a removed database's space is
freed as the process goes on searching), and kept up to a quarter of the files the process may have open, the least
recently used closed first.

The files of the words the index keeps out of LMDB (overflow words) are kept mapped with the index (mapped_file).
"""

import ctypes
import mmap
import os
import resource
import threading
from collections import OrderedDict
from contextlib import contextmanager

import lmdb

_lock = threading.Lock()
_envs = OrderedDict()  # real path -> the _Env of its files, the least recently used first
_replaced = {}  # real path -> the _Envs of files it had, still in use
_MAX_IDLE = max(1, resource.getrlimit(resource.RLIMIT_NOFILE)[0] // 4)
_swept = [0]  # environments _sweep has checked, in turn


class _Env:
    def __init__(self, path, files):
        """The environment of the files at path, if their identity is files before and after they are opened (else
        the files were replaced in between: then those opened, as they are by then)"""
        while True:
            # (with readahead: py-lmdb reads every page of a value before returning it, one at a time without)
            self.env = lmdb.open(path, readonly=True, lock=False)
            opened = _identity(_data_file(path))
            if opened == files:
                break
            self.env.close()
            files = opened
        self.files = files
        self.users = 0
        self.mapped = {}  # file path -> (its identity, its bytes): see mapped_file

    def close(self):
        self.mapped.clear()
        self.env.close()


def _identity(path):
    """What tells the files at path apart from those replacing them, or changed: None if there are none"""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _data_file(path):
    return os.path.join(path, "data.mdb")


def _current(path, files):
    """The environment of the files at path, whose identity is files (with _lock held)"""
    entry = _envs.get(path)
    if entry is not None and entry.files == files:
        return entry
    if entry is not None:  # replaced (or changed) since it was opened
        del _envs[path]
        if entry.users == 0:
            entry.close()
        else:
            _replaced.setdefault(path, []).append(entry)
    for old in _replaced.get(path, []):  # files put back while their environment is in use: theirs again
        if files is not None and old.files[:2] == files[:2]:
            _replaced[path].remove(old)
            if not _replaced[path]:
                del _replaced[path]
            _envs[path] = old
            return old
    try:
        entry = _Env(path, files)
    except lmdb.Error:
        # LMDB can't open the same files twice (changed in place) nor, before py-lmdb 3, the same path: the most
        # recent environment in use until its users are done
        if not _replaced.get(path):
            raise
        entry = _replaced[path].pop()
        if not _replaced[path]:
            del _replaced[path]
    _envs[path] = entry
    return entry


def _sweep():
    """Close the environments no one uses beyond _MAX_IDLE, the least recently used, and one of the others, in turn,
    if its files are gone or changed (with _lock held)"""
    idle = [path for path, entry in _envs.items() if entry.users == 0]
    for path in idle[: max(0, len(idle) - _MAX_IDLE)]:
        _envs.pop(path).close()
    idle = idle[max(0, len(idle) - _MAX_IDLE) :]
    if idle:
        path = idle[_swept[0] % len(idle)]
        _swept[0] += 1
        if _identity(_data_file(path)) != _envs[path].files:
            _envs.pop(path).close()


@contextmanager
def lmdb_env(path):
    """Read-only environment of the LMDB database at path, shared with other threads using it"""
    path = os.path.realpath(path)
    files = _identity(_data_file(path))
    with _lock:
        entry = _current(path, files)
        _envs.move_to_end(path)
        entry.users += 1
        _sweep()
    try:
        yield entry.env
    finally:
        with _lock:
            entry.users -= 1
            if entry.users == 0 and _envs.get(path) is not entry:  # of replaced files
                entry.close()
                _replaced[path].remove(entry)
                if not _replaced[path]:
                    del _replaced[path]


def mapped_file(path, index_path, keep=False):
    """The bytes of the file at path, mapped read-only, and kept mapped as long as the LMDB index at index_path stays
    open (see lmdb_env), unless the file is replaced or changed: for the files of the words a database's index has
    on their own, and the small tables searches read. They stay readable as long as what is made of them is in use.
    With keep, the file is kept in memory once mapped (see keep_in_memory)."""
    files = _identity(path)
    index_path = os.path.realpath(index_path)
    with _lock:
        entry = _envs.get(index_path)
        kept = entry.mapped.get(path) if entry is not None else None
        if kept is not None and kept[0] == files:
            return kept[1]
    with open(path, "rb") as f:
        st = os.fstat(f.fileno())
        files = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)  # (those mapped, whatever path is now)
        if st.st_size == 0:
            data = b""
        else:
            try:  # (without keeping a descriptor of the file open: Python 3.13)
                data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ, trackfd=False)
            except TypeError:
                data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            if keep:
                keep_in_memory(data)
    with _lock:
        if entry is not None and _envs.get(index_path) is entry:
            entry.mapped[path] = (files, data)
    return data


_libc = []


def keep_in_memory(data):
    """Keep the pages of a read-only mapping (an mmap) in memory, as far as allowed: locked (mlock), which needs the
    process's limit on locked memory to allow it (RLIMIT_MEMLOCK: LimitMEMLOCK for a systemd service), else at least
    read in at once (MADV_WILLNEED). Unlocked, the page cache may drop them again."""
    import numpy as np  # (lazy: this module is imported by processes that don't search)

    try:
        if not _libc:
            _libc.append(ctypes.CDLL(None, use_errno=True))
        start = np.frombuffer(data, dtype=np.uint8).ctypes.data
        if _libc[0].mlock(ctypes.c_void_p(start), ctypes.c_size_t(len(data))) == 0:
            return
    except (OSError, AttributeError):
        pass
    try:
        data.madvise(mmap.MADV_WILLNEED)
    except (AttributeError, OSError, ValueError):
        pass
