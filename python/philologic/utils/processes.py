"""Limits of the processes the loader starts, and pools of workers which fail loudly: an error stops the work and is
raised, instead of being ignored or leaving the caller waiting forever."""

import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

# Workers are forked from a server process started for that purpose, which runs no threads and holds no state:
# unlike forking this process, this is safe whatever it is doing.
START_METHOD = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"


def raise_open_files_limit():
    """Raise the limit on the files this process, and the processes it starts, can have open, as far as allowed:
    merges of sorted files keep a lot of them open. Returns the new limit (resource.RLIM_INFINITY if unlimited)."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    for limit in (hard, 1 << 20, 10240):  # macOS doesn't allow a process an unlimited (or too high) limit
        if soft == resource.RLIM_INFINITY or (limit != resource.RLIM_INFINITY and soft >= limit):
            break  # already that high
        if hard != resource.RLIM_INFINITY and limit > hard:
            continue
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
            break
        except (ValueError, OSError):
            continue
    return resource.getrlimit(resource.RLIMIT_NOFILE)[0]


def _init_worker(environment, initializer, initargs):
    """Give a worker the environment of the process which created its pool, then run the pool's initializer"""
    os.environ.clear()
    os.environ.update(environment)
    if initializer is not None:
        initializer(*initargs)


@contextmanager
def process_pool(workers, initializer=None, initargs=()):
    """ProcessPoolExecutor whose workers start from a clean process (a forkserver), with the environment and working
    directory of this one but none of its state: what they need beyond their jobs has to be set up by
    initializer(*initargs), run once in each worker. Functions are pickled by reference, so must be importable.
    Unlike multiprocess(ing).Pool, a worker dying (killed, or calling exit()) raises an error instead of hanging.
    If the block exits with an error, pending jobs are cancelled and running ones stopped."""
    executor = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context(START_METHOD),
        initializer=_init_worker,
        initargs=(dict(os.environ), initializer, initargs),
    )
    try:
        yield executor
    except BaseException:
        running_workers = list((executor._processes or {}).values())  # no public API before Python 3.14
        executor.shutdown(wait=False, cancel_futures=True)
        for worker in running_workers:
            worker.terminate()
        raise
    finally:
        executor.shutdown()
