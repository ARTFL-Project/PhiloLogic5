"""Words with several properties at once: aimer:pos:VERB:tag:VINF, lemma:aimer:pos:VERB:tag:VINF.

The index has the hits of a word (or lemma) with one of its properties (aimer:pos:VERB), the collocation arrays the
properties of each word of the text, in text order. The hits of a word with several properties are those of its key
with one property that has the fewest hits, whose word has the other properties too."""

import os
from functools import lru_cache

import numba
import numpy as np

from philologic.runtime.hits import (
    INDEX,
    OVERFLOW_DIR,
    POS_MASK,
    ROW_SHIFT,
    index_hits,
    keys_of,
    materialized,
    no_hits,
    overflow_file,
    overflow_name,
    subset,
)
from philologic.runtime.lmdb_env import lmdb_env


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


LEMMA = "lemma"  # a word's lemma, as one of its properties in a term (said:lemma:say, pos:VERB:lemma:say)


def term_names(db_path):
    """The names of the pairs of the terms of a query of a database (its data directory): its word properties (see
    property_names), and the lemma, if its collocation arrays have the words' lemmas, as a property of a word
    (said:lemma:say) or of a term of properties alone after the first (pos:VERB:lemma:say, the term lemma:say:pos:VERB
    then: see term_expansion._lemma_first)"""
    names = property_names(db_path)
    if os.path.exists(os.path.join(db_path, "collocations", "attr_lemma_ids.npy")):
        return names | {LEMMA}
    return names


def split_properties(key, names):
    """The word of an index key (with its lemma: prefix, for a lemma) and the (property, value) pairs it ends with,
    read from its end as long as their name is one of names, the word left (lemma:pos:NOUN is the word "lemma": a
    lemma's keys have one part more, lemma:aimer:pos:VERB). A key that starts with lemma: has no lemma pair (names
    with the lemma, see term_names): a lemma's keys, or the word "lemma"'s."""
    parts = key.split(":")
    pairs = []
    while len(parts) >= 3 and parts[-2] in names and (parts[-2] != LEMMA or parts[0] != LEMMA):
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
    parallel, would cost more than its hits). The index has no key of a word with its lemma (said:lemma:say, see
    term_names): its hits are those of the word, with its other properties if any, at the positions of the lemma's."""
    names = term_names(db_path)
    plain, lemmas = list(keys), {}
    for i, key in enumerate(keys):
        if f":{LEMMA}:" in key:
            word, pairs = split_properties(key, names)
            if word and any(name == LEMMA for name, _ in pairs):
                plain[i] = word + "".join(f":{name}:{value}" for name, value in pairs if name != LEMMA)
                lemmas[i] = [value for name, value in pairs if name == LEMMA]
    found = _keys_with_properties(db_path, plain, stored_hits)
    for i, values in lemmas.items():
        hits = stored_hits(plain[i]) if found[i] is None else found[i]
        for value in values:
            hits = _at_positions(hits, stored_hits(f"{LEMMA}:{value}"))
        found[i] = hits
    return found


def _at_positions(hits, others):
    """The hits of hits (Hits, or None) at the positions of those of others (the same), both in text order"""
    if hits is None or others is None or len(hits) == 0 or len(others) == 0:
        return no_hits()
    keys, positions = keys_of(hits), keys_of(others if others.skips is None else materialized(others))
    found = positions[np.minimum(np.searchsorted(positions, keys), len(positions) - 1)]
    return subset(hits, found == keys)


def word_forms(db_path, keys):
    """The forms of the words of the hits of each of keys of the index, as the index has them (lemma:say: those of the
    lemma), from the collocation arrays"""
    colloc_dir = os.path.join(db_path, "collocations")
    offsets = np.load(os.path.join(colloc_dir, "sent_offsets.npy"), mmap_mode="r")
    token_ids = np.load(os.path.join(colloc_dir, "token_ids.npy"), mmap_mode="r")
    starts = np.load(os.path.join(colloc_dir, "vocab_offsets.npy"), mmap_mode="r")
    strings = np.memmap(os.path.join(colloc_dir, "vocab_strings.bin"), dtype=np.uint8, mode="r")
    forms = []
    with lmdb_env(os.path.join(db_path, INDEX)) as env, env.begin(buffers=True) as txn:

        def value_of(key):
            value = txn.get(key.encode("utf8"))
            if value is None and os.path.exists(os.path.join(db_path, OVERFLOW_DIR, overflow_name(key))):
                return overflow_file(db_path, key)
            return value

        for key in keys:
            hits = index_hits(value_of, key) or no_hits()
            at = keys_of(hits if hits.skips is None else materialized(hits))
            words = offsets[(at >> ROW_SHIFT).astype(np.int64)] + (at & POS_MASK) - np.uint64(1)
            ids = np.unique(token_ids[words.astype(np.int64)]).tolist()
            forms.append({strings[starts[i] : starts[i + 1]].tobytes().decode("utf8") for i in ids})
    return forms


def _keys_with_properties(db_path, keys, stored_hits):
    """keys_with_properties of keys without a lemma"""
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
