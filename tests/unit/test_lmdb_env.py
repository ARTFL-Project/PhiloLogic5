"""LMDB environments kept open from one search to the next (runtime.lmdb_env): opened again when their files are
replaced, closed when they are removed, and those no one uses kept up to a limit."""

import os
import shutil
import sys
from pathlib import Path

import lmdb
import pytest

REPO_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from philologic.runtime import lmdb_env as module  # noqa: E402
from philologic.runtime.lmdb_env import lmdb_env, mapped_file  # noqa: E402


def write_db(path, value):
    """An LMDB database at path whose key b"k" has value, written apart and moved there, as loads replace them"""
    tmp = f"{path}.tmp"
    env = lmdb.open(tmp, map_size=1 << 20)
    with env.begin(write=True) as txn:
        txn.put(b"k", value)
    env.close()
    shutil.rmtree(path, ignore_errors=True)
    os.rename(tmp, path)


def read(env):
    with env.begin() as txn:
        return txn.get(b"k")


@pytest.fixture(autouse=True)
def no_kept_envs():
    """Each test starts and ends with no environment kept open"""
    yield
    for entry in module._envs.values():
        entry.close()
    module._envs.clear()
    module._replaced.clear()


@pytest.mark.unit
def test_kept_open_for_the_next_use(tmp_path):
    path = str(tmp_path / "db.lmdb")
    write_db(path, b"one")
    with lmdb_env(path) as first:
        assert read(first) == b"one"
    with lmdb_env(path) as second:
        assert second is first
        assert read(second) == b"one"


@pytest.mark.unit
def test_shared_by_concurrent_users(tmp_path):
    path = str(tmp_path / "db.lmdb")
    write_db(path, b"one")
    with lmdb_env(path) as first, lmdb_env(path) as second:
        assert second is first


@pytest.mark.unit
def test_replaced_files_opened_again(tmp_path):
    path = str(tmp_path / "db.lmdb")
    write_db(path, b"one")
    with lmdb_env(path) as old:
        pass
    write_db(path, b"two")
    with lmdb_env(path) as new:
        assert new is not old
        assert read(new) == b"two"
    with pytest.raises(Exception):  # closed
        read(old)


@pytest.mark.unit
def test_replaced_while_in_use(tmp_path):
    path = str(tmp_path / "db.lmdb")
    write_db(path, b"one")
    with lmdb_env(path) as old:
        txn = old.begin(buffers=True)
        value = txn.get(b"k")
        write_db(path, b"two")
        with lmdb_env(path) as new:
            assert new is not old
            assert read(new) == b"two"
        assert bytes(value) == b"one"  # the old ones stay readable to their users
        txn.abort()
    with pytest.raises(Exception):  # and are closed once they are done
        read(old)
    with lmdb_env(path) as again:
        assert again is new


@pytest.mark.unit
def test_put_back_while_in_use(tmp_path):
    """A reload undone while searches use both: the files put back are those of the environment of the first"""
    path = str(tmp_path / "db.lmdb")
    write_db(path, b"one")
    with lmdb_env(path) as first:
        os.rename(path, f"{path}.one")
        write_db(path, b"two")
        with lmdb_env(path) as second:
            assert read(second) == b"two"
            shutil.rmtree(path)
            os.rename(f"{path}.one", path)
            with lmdb_env(path) as again:
                assert again is first and read(again) == b"one"
        with pytest.raises(Exception):  # the second's files closed once done with
            read(second)
    with lmdb_env(path) as env:
        assert env is first
    assert not module._replaced


@pytest.mark.unit
def test_removed_files_closed(tmp_path):
    path, other = str(tmp_path / "db.lmdb"), str(tmp_path / "other.lmdb")
    write_db(path, b"one")
    write_db(other, b"other")
    with lmdb_env(path) as env:
        pass
    shutil.rmtree(path)
    with lmdb_env(other):  # (any use closes them)
        pass
    assert os.path.realpath(path) not in module._envs
    with pytest.raises(Exception):
        read(env)


@pytest.mark.unit
def test_idle_ones_kept_up_to_the_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "_MAX_IDLE", 2)
    paths = [str(tmp_path / f"db{i}.lmdb") for i in range(4)]
    for i, path in enumerate(paths):
        write_db(path, str(i).encode())
    envs = []
    for path in paths:
        with lmdb_env(path) as env:
            envs.append(env)
    # past 2 not in use (when one is opened), the least recently used are closed
    assert set(module._envs) == {os.path.realpath(p) for p in paths[1:]}
    with pytest.raises(Exception):
        read(envs[0])
    with lmdb_env(paths[0]) as env:
        assert env is not envs[0] and read(env) == b"0"
    assert set(module._envs) == {os.path.realpath(p) for p in [paths[0]] + paths[2:]}


@pytest.mark.unit
def test_mapped_file_kept_with_its_index(tmp_path):
    index = str(tmp_path / "words.lmdb")
    write_db(index, b"one")
    path = str(tmp_path / "word.bin")
    Path(path).write_bytes(b"abcd")
    with lmdb_env(index):
        first = mapped_file(path, index)
        assert bytes(first) == b"abcd"
    with lmdb_env(index):
        assert mapped_file(path, index) is first
        os.remove(path)
        Path(path).write_bytes(b"efghij")  # replaced
        second = mapped_file(path, index)
        assert bytes(second) == b"efghij"
        assert bytes(first) == b"abcd"  # (still readable to whoever has it)
        Path(str(tmp_path / "empty.bin")).write_bytes(b"")
        assert bytes(mapped_file(str(tmp_path / "empty.bin"), index)) == b""


@pytest.mark.unit
def test_mapped_file_without_its_index_open(tmp_path):
    path = str(tmp_path / "word.bin")
    Path(path).write_bytes(b"abcd")
    assert bytes(mapped_file(path, str(tmp_path / "words.lmdb"))) == b"abcd"
