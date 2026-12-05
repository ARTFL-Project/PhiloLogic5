"""Values of the word index made of others' (runtime/hits.py, index_hits; loadtime/word_index.py,
derive_common_values)"""

import os

import lmdb
import numpy as np

from philologic.runtime.hits import (
    derived_value,
    hits_of,
    index_hits,
    is_derived,
    materialized,
    overflow_name,
    rows,
    stored,
    stored_count,
    subset,
    value_bytes,
)
from philologic.loadtime.word_index import _values, derive_common_values, value_groups

KEYS = np.array([(row << 24) | pos for row, pos in ((0, 1), (0, 4), (1, 2), (3, 1), (3, 7), (5, 2))], dtype=np.uint64)
FIELDS = np.array([[0, 10 * i, 1, 1, 1 + i // 2] for i in range(len(KEYS))], dtype=np.uint32)


def hits(*indexes):
    indexes = list(indexes)
    return hits_of(KEYS[indexes], FIELDS[indexes])


def test_index_hits_of_a_derived_value():
    """The hits of a value made of another's are the other's, but those to skip: as many, the same rows, the same
    hits from any of them on"""
    values = {"a": memoryview(value_bytes(hits(0, 1, 2, 3, 4, 5)))}
    values["a:pos:N"] = memoryview(derived_value(3, "a", np.array([1, 4, 5], np.uint32)))
    values["lemma:a:pos:N"] = memoryview(derived_value(6, "a", np.array([], np.uint32)))
    assert is_derived(values["a:pos:N"]) and not is_derived(values["a"])
    assert stored_count(values["a:pos:N"]) == 3
    division_ids = np.array([[(1 << 32) | 1, (1 << 32) | 1]], dtype=np.uint64)
    a_n = index_hits(values.get, "a:pos:N")
    assert a_n.data is not None and len(a_n) == 3 and a_n.skips is not None
    assert np.array_equal(rows(a_n, division_ids), rows(hits(0, 2, 3), division_ids))
    for k in range(4):
        assert np.array_equal(rows(a_n[k:], division_ids), rows(hits(0, 2, 3)[k:], division_ids))
    assert np.array_equal(materialized(a_n).data, hits(0, 2, 3).data)
    kept = subset(a_n, np.array([True, False, False, True, False, False]))  # (a's hits 0 and 3: a:pos:N's 0, 2)
    assert len(kept) == 2 and kept.data is a_n.data and np.array_equal(materialized(kept).data, hits(0, 3).data)
    assert np.array_equal(rows(kept, division_ids), rows(hits(0, 3), division_ids))
    assert np.array_equal(index_hits(values.get, "lemma:a:pos:N").data, stored(values["a"]).data)
    assert index_hits(values.get, "nothing") is None


def test_value_groups():
    entries = [
        (b"a", 6, 0),
        (b"a-b", 2, 0),
        (b"a-b:pos:N", 2, 0),  # (of a-b, not a)
        (b"a:pos:N", 3, 0),
        (b"a:pos:V", 3, 0),
        (b"a:tag:NN", 5, 0),  # (not all of a's hits have a tag)
        (b"ab", 1, 0),
        (b"lemma:a", 6, 0),
        (b"lemma:a:pos:N", 6, 0),
    ]
    groups = {(word, tuple(key for key, _, _ in values)) for word, _, values in value_groups(entries)}
    assert groups == {
        (b"a-b", (b"a-b:pos:N",)),
        (b"a", (b"a:pos:N", b"a:pos:V")),
        (b"lemma:a", (b"lemma:a:pos:N",)),
    }


# 40 hits, 2 a sentence
KEYS40 = np.array([(row << 24) | pos for row in range(20) for pos in (1, 3)], dtype=np.uint64)
FIELDS40 = np.array([[0, 10 * i, 1, 1, 1 + i // 2] for i in range(len(KEYS40))], dtype=np.uint32)


def hits40(indexes):
    indexes = list(indexes)
    return hits_of(KEYS40[indexes], FIELDS40[indexes])


def test_derive_common_values(tmp_path):
    """A word's hits of its most common value of an attribute are stored as the word's but those of its other values,
    if they are DERIVED_SHARE of the word's at least, every hit of the word has a value, and they are the same"""
    every = range(40)
    values = {
        "a": hits40(every),
        "a:pos:N": hits40(i for i in every if i != 7),  # (39 of 40)
        "a:pos:V": hits40([7]),
        "a:tag:NN": hits40(range(20)),  # (half: kept)
        "a:tag:NNS": hits40(range(20, 40)),
        "b": hits40(range(3)),
        "b:pos:N": hits40(range(2)),  # (not all of b's hits have a value: kept)
        "c": hits40(range(20)),
        "c:pos:N": hits40(range(19)),
        "c:pos:V": hits40([30]),  # (not one of c's hits: c:pos:N isn't made of c's)
        "lemma:a": hits40(every),
        "lemma:a:pos:N": hits40(every),
    }
    overflow_words = {"a", "a:pos:N"}  # (in files of their own)
    index, overflow = str(tmp_path / "hits.lmdb"), str(tmp_path / "overflow_hits")
    os.mkdir(overflow)
    env = lmdb.open(index, map_size=1 << 24)
    with env.begin(write=True) as txn:
        for key, value in values.items():
            if key in overflow_words:
                with open(os.path.join(overflow, overflow_name(key)), "wb") as output:
                    output.write(value_bytes(value))
            else:
                txn.put(key.encode("utf8"), value_bytes(value))
    env.close()
    new_index, new_overflow = str(tmp_path / "new.lmdb"), str(tmp_path / "new_overflow")
    assert derive_common_values(index, overflow, overflow_words, 2, new_index, new_overflow) == (2, 79)
    with _values(new_index, new_overflow, overflow_words) as value_of:
        derived = {key for key in values if is_derived(value_of(key))}
        assert derived == {"a:pos:N", "lemma:a:pos:N"}
        for key, value in values.items():
            found = index_hits(value_of, key)
            assert np.array_equal(materialized(found).data, value.data), key
