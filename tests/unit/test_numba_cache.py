"""Where Numba caches its kernels (philologic.numba_cache): never a shared directory of /tmp."""

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from philologic import numba_cache  # noqa: E402


@pytest.fixture
def environ(monkeypatch, tmp_path):
    """No NUMBA_CACHE_DIR, a shared cache in tmp_path, and the user's cache directory there too."""
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "home_cache"))
    shared = tmp_path / "shared"
    shared.mkdir()
    monkeypatch.setattr(numba_cache, "SHARED", str(shared))
    monkeypatch.delitem(sys.modules, "numba", raising=False)  # (as if not imported yet: nothing to update)
    return shared


@pytest.mark.unit
def test_shared_cache_for_its_user(environ):
    numba_cache.set_cache_dir()
    assert os.environ["NUMBA_CACHE_DIR"] == str(environ)


@pytest.mark.unit
def test_own_cache_for_other_users(environ, monkeypatch, tmp_path):
    """Numba can't replace another user's files in the shared cache (sticky): other users cache in their own."""
    monkeypatch.setattr(os, "getuid", lambda: os.stat(environ).st_uid + 1)
    numba_cache.set_cache_dir()
    assert os.environ["NUMBA_CACHE_DIR"] == str(tmp_path / "home_cache" / "philologic5" / "numba")
    assert os.path.isdir(os.environ["NUMBA_CACHE_DIR"])


@pytest.mark.unit
def test_own_cache_without_a_shared_one(environ, tmp_path):
    os.rmdir(environ)
    numba_cache.set_cache_dir()
    assert os.environ["NUMBA_CACHE_DIR"] == str(tmp_path / "home_cache" / "philologic5" / "numba")


@pytest.mark.unit
def test_numba_cache_dir_kept(environ, monkeypatch, tmp_path):
    """Even a directory that doesn't exist yet: Numba creates it."""
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "not" / "yet"))
    numba_cache.set_cache_dir()
    assert os.environ["NUMBA_CACHE_DIR"] == str(tmp_path / "not" / "yet")
