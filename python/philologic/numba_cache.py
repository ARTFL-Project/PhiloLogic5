"""Where Numba caches the kernels it compiles (searches, collocations, loads).

Numba reads NUMBA_CACHE_DIR when it is imported: set_cache_dir sets it first, unless it is set already (as
gunicorn.conf.py and the web loader's service do). The web server's cache, SHARED (install.sh makes it), is for the
user it belongs to: in it, others can't replace that user's files, and Numba fails to save its kernels. Other users
cache in their own cache directory, or if they can't write there, where Numba chooses (next to the code, if it can).
"""

import os
import sys

SHARED = "/var/lib/philologic5/numba_cache"


def set_cache_dir():
    """Set NUMBA_CACHE_DIR, unless it is set: SHARED for the user it belongs to, else the user's own cache directory
    ($XDG_CACHE_HOME or ~/.cache, then philologic5/numba), if they can write there."""
    if not os.environ.get("NUMBA_CACHE_DIR"):
        try:
            shared = os.stat(SHARED).st_uid == os.getuid()
        except OSError:
            shared = False
        if shared:
            os.environ["NUMBA_CACHE_DIR"] = SHARED
        else:
            own = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "philologic5", "numba")
            try:
                os.makedirs(own, exist_ok=True)
            except OSError:
                pass
            if os.access(own, os.W_OK):
                os.environ["NUMBA_CACHE_DIR"] = own
    if "numba" in sys.modules:  # imported before philologic: it read the variable already
        sys.modules["numba"].config.CACHE_DIR = os.environ.get("NUMBA_CACHE_DIR", "")
