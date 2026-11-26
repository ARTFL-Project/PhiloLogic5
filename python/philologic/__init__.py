from .numba_cache import set_cache_dir

set_cache_dir()  # before anything imports Numba

from . import shlax
from . import shlaxtree
from .TagCensus import TagCensus
from .runtime import DB
