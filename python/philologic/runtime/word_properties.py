"""Words with several properties at once: aimer:pos:VERB:tag:VINF, lemma:aimer:pos:VERB:tag:VINF.

The index has the hits of a word (or lemma) with one of its properties (aimer:pos:VERB), the collocation arrays the
properties of each word of the text, in text order. The hits of a word with several properties are those of its key
with one property that has the fewest hits, whose word has the other properties too."""

import os
from functools import lru_cache

import numba
import numpy as np

from philologic.runtime.hits import POS_MASK, ROW_SHIFT, keys_of, no_hits, subset


def property_names(db_path):
    """The word properties of a database (its data directory): those the collocation arrays have, the lemma aside"""
    colloc_dir = os.path.join(db_path, "collocations")
    try:
        mtime = os.stat(colloc_dir).st_mtime_ns
    except FileNotFoundError:
        return frozenset()
    return _property_names(colloc_dir, mtime)


@lru_cache(maxsize=32)
def _property_names(colloc_dir, mtime):
    files = os.listdir(colloc_dir)
    names = {
        name[len("attr_") : -len("_ids.npy")]
        for name in files
        if name.startswith("attr_") and name.endswith("_ids.npy")
    }
    return frozenset(names - {"lemma"})


def split_properties(key, names):
    """The word of an index key (with its lemma: prefix, for a lemma) and the (property, value) pairs it ends with,
    read from its end as long as their name is one of names, the word left (lemma:pos:NOUN is the word "lemma": a
    lemma's keys have one part more, lemma:aimer:pos:VERB)"""
    parts = key.split(":")
    pairs = []
    while len(parts) >= 3 and parts[-2] in names:
        pairs.append((parts[-2], parts[-1]))
        del parts[-2:]
    pairs.reverse()
    return ":".join(parts), pairs


def value_ids(db_path, name):
    """The id of each value of a word property in the collocation arrays, by value"""
    path = os.path.join(db_path, "collocations", f"attr_{name}_vocab.npy")
    return _value_ids(path, os.stat(path).st_mtime_ns)


@lru_cache(maxsize=64)
def _value_ids(path, mtime):
    return {str(value): i for i, value in enumerate(np.load(path, allow_pickle=True).tolist())}


def hits_with_properties(db_path, key, stored_hits):
    """The Hits of a key with several properties of the word (see hits.py), or None if key has fewer than two.
    stored_hits(key) is what the index has under a key: its hits, or None."""
    return keys_with_properties(db_path, [key], stored_hits)[0]


def keys_with_properties(db_path, keys, stored_hits):
    """hits_with_properties of each of keys: the hits of those whose properties to check are the same are checked at
    once (a regex of a word with several properties, .*:pos:NOUN:tag:NC, has many: a compiled call for each, in
    parallel, would cost more than its hits)"""
    names = property_names(db_path)
    found = [None] * len(keys)
    checks = {}
    for i, key in enumerate(keys):
        plan = _plan(db_path, key, names, stored_hits)
        if isinstance(plan, tuple):
            hits, check = plan
            checks.setdefault(check, []).append((i, hits))
        else:
            found[i] = plan
    if not checks:
        return found
    colloc_dir = os.path.join(db_path, "collocations")
    sent_offsets = np.load(os.path.join(colloc_dir, "sent_offsets.npy"), mmap_mode="r")
    for check, members in checks.items():
        columns = tuple(np.load(os.path.join(colloc_dir, f"attr_{name}_ids.npy"), mmap_mode="r") for name, _ in check)
        targets = np.array([value_id for _, value_id in check], dtype=np.uint32)
        member_keys = [keys_of(hits) for _, hits in members]
        all_keys = member_keys[0] if len(member_keys) == 1 else np.concatenate(member_keys)
        keep = _nb_have_values(all_keys, sent_offsets, columns, targets)
        at = 0
        for (i, hits), its_keys in zip(members, member_keys):
            found[i] = subset(hits, keep[at : at + len(its_keys)])
            at += len(its_keys)
    return found


def _plan(db_path, key, names, stored_hits):
    """What hits_with_properties finds of a key: None, its Hits, or the Hits of its key with the one property that
    has the fewest, and the (name, value id) pairs of the others, which its words must have (see _nb_have_values)"""
    if key.count(":") < 4:  # word:name:value:name:value at least
        return None
    word, pairs = split_properties(key, names)
    if len(pairs) < 2:
        return None
    values = {}
    for name, value in pairs:
        if values.setdefault(name, value) != value:  # a word has one value of a property
            return no_hits()
    keys = []
    for name, value in values.items():
        hits = stored_hits(f"{word}:{name}:{value}")
        if hits is None or len(hits) == 0:
            return no_hits()
        keys.append((len(hits), name, hits))
    _, kept, hits = min(keys, key=lambda k: k[0])
    if len(keys) == 1:
        return hits
    check = []
    for name, value in values.items():
        if name != kept:
            value_id = value_ids(db_path, name).get(value)
            if value_id is None:
                return no_hits()
            check.append((name, value_id))
    return hits, tuple(check)


def property_masks(db_path, properties):
    """The collocation arrays of word properties, and for each which of its values are kept, of (name, values) pairs:
    (columns, allowed) tuples for _nb_word_kept, or (None, None) without any"""
    if not properties:
        return None, None
    colloc_dir = os.path.join(db_path, "collocations")
    columns, allowed = [], []
    for name, values in properties:
        ids = value_ids(db_path, name)
        mask = np.zeros(max(ids.values(), default=-1) + 1, dtype=np.bool_)
        for value in values:
            if value in ids:
                mask[ids[value]] = True
        columns.append(np.load(os.path.join(colloc_dir, f"attr_{name}_ids.npy"), mmap_mode="r"))
        allowed.append(mask)
    return tuple(columns), tuple(allowed)


@numba.njit(cache=True)
def _nb_word_kept(word, columns, allowed):
    """Whether the word at index word of the collocation arrays has a kept value of each property (columns and
    allowed as property_masks gives them): always, without properties (None)"""
    if columns is not None:
        for c in range(len(columns)):
            if not allowed[c][columns[c][word]]:
                return False
    return True


@numba.njit(cache=True)
def _nb_compare_keys(a, b):
    """Lexicographic comparison of two key rows by their first 6 uint32 fields: a sentence key, or the sentence of a
    hit."""
    for k in range(6):
        if a[k] < b[k]:
            return -1
        elif a[k] > b[k]:
            return 1
    return 0


@numba.njit(cache=True)
def _nb_sentence_index(sent_keys, key):
    """Where key (by its first 6 fields) is, or would go, among the sorted sentence keys (sent_keys_native.npy)"""
    lo, hi = np.int64(0), np.int64(sent_keys.shape[0])
    while lo < hi:
        mid = (lo + hi) // 2
        if _nb_compare_keys(sent_keys[mid], key) < 0:
            lo = mid + 1
        else:
            hi = mid
    return lo


def value_counts(db_path, rows, name):
    """How many hits of hitlist rows (of one word each) are of a word with each value of property name, by its id
    (see value_ids): the word of their position (column 7, from 1) in their sentence (columns 0-5, a row of the
    sentence table)"""
    colloc_dir = os.path.join(db_path, "collocations")
    sent_keys = np.load(os.path.join(colloc_dir, "sent_keys_native.npy"), mmap_mode="r")
    sent_offsets = np.load(os.path.join(colloc_dir, "sent_offsets.npy"), mmap_mode="r")
    column = np.load(os.path.join(colloc_dir, f"attr_{name}_ids.npy"), mmap_mode="r")
    counts = np.zeros(len(value_ids(db_path, name)), dtype=np.int64)
    if len(rows) and len(sent_keys):
        _nb_value_counts(rows, sent_keys, sent_offsets, column, counts)
    return counts


@numba.njit(cache=True, nogil=True)
def _nb_value_counts(rows, sent_keys, sent_offsets, column, counts):
    """Count in counts each hit of rows (see value_counts) by the value its word has in column. Each hit's sentence is
    looked for from the one before's on (galloping): hits are in text order, unless sorted otherwise."""
    n = np.int64(sent_keys.shape[0])
    at = np.int64(0)
    for i in range(rows.shape[0]):
        if _nb_compare_keys(sent_keys[at], rows[i]) > 0:  # (before the hit before's sentence: from the first)
            at = 0
        # The last sentence at most the hit's, in [low, high): sent_keys[low] <= its sentence, unless low is 0
        low, step = at, np.int64(1)
        high = low + 1
        while high < n and _nb_compare_keys(sent_keys[high], rows[i]) <= 0:
            low = high
            step *= 2
            high = low + step
        high = min(high, n)
        while high - low > 1:
            middle = (low + high) // 2
            if _nb_compare_keys(sent_keys[middle], rows[i]) <= 0:
                low = middle
            else:
                high = middle
        at = low
        if _nb_compare_keys(sent_keys[at], rows[i]) == 0:
            value = np.int64(column[np.int64(sent_offsets[at]) + np.int64(rows[i, 7]) - 1])
            if value < len(counts):
                counts[value] += 1


@numba.njit(parallel=True, cache=True)
def _nb_have_values(keys, sent_offsets, columns, targets):
    """Which hits (their keys) are of a word whose value in each column is its target: the word is found in the arrays
    by the sentence of the hit (a row of the sentence table, as the arrays have them) and its position in it (from 1)"""
    n = keys.shape[0]
    keep = np.zeros(n, dtype=np.bool_)
    for i in numba.prange(n):
        word = np.uint64(sent_offsets[keys[i] >> ROW_SHIFT]) + (keys[i] & POS_MASK) - np.uint64(1)
        ok = True
        for c in range(len(columns)):
            if columns[c][word] != targets[c]:
                ok = False
                break
        keep[i] = ok
    return keep
