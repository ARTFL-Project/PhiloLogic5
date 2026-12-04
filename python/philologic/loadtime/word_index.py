"""The word index searches read (runtime/hits.py): data/hits.lmdb and data/overflow_hits, as the loader writes it
(Loader.build_inverted_index), and the converter of the indexes of databases loaded before it (utils/compact_index.py).
The hits of each key are encoded from their hitlist rows, with the sentence table of the collocation arrays (see
write_sentence_tables and encoded); in the index, a word's (or a lemma's) hits of its most common value of an attribute
(aimer:pos:VERB) are then stored as those of the word but those of its other values (see derive_common_values); for a
database with word properties, the byte offset and page of each word are written from it (see write_token_tables).
"""

import os
import shutil
from contextlib import contextmanager

import lmdb
import numba
import numpy as np

from philologic.runtime.attribute_terms import PAGE_IDS, PAGE_STARTS, TOKEN_BYTES
from philologic.runtime.hits import (
    BYTE,
    DIVISION_IDS,
    DOC_SENTENCES,
    INDEX,
    MAX_ROWS,
    OVERFLOW_DIR,
    PAGE,
    POS_MASK,
    ROW_COLUMNS,
    ROW_SHIFT,
    SENTENCES,
    compact,
    derived_value,
    division_tables,
    doc_starts,
    field_at,
    hits_layout,
    hits_of,
    index_hits,
    key_at,
    keys_of,
    materialized,
    overflow_count,
    overflow_name,
    rows,
    stored_count,
)
from philologic.runtime.word_properties import property_names
from philologic.utils.processes import process_pool

COMMIT_BYTES = 256 * 1024 * 1024  # stored in a part of the index per transaction
PARTS_PER_CORE = 8  # parts of the keys, by the bytes of their hits: a part per core would leave cores idle at the end
# A word's hits of a value of an attribute are stored as the word's but some if they are at least this share of them:
# searches then read at most 1 / DERIVED_SHARE as many hits as they would of their own (see derivable)
DERIVED_SHARE = 0.95
DIVISION_OF_ROW = "division_of_row.npy"  # the division of each sentence, which hits are encoded with (in a work dir)


class WordIndexError(RuntimeError):
    pass


def write_sentence_tables(db_path, work_dir):
    """Write the small tables searches read with the index (collocations/doc_sentences.npy and division_ids.npy, see
    hits.tables), from the sentence table of the collocation arrays of a database (its data directory), and the division
    of each sentence in work_dir, for encoding_tables"""
    sentences = np.load(os.path.join(db_path, SENTENCES), mmap_mode="r")
    if len(sentences) > MAX_ROWS:
        raise WordIndexError(f"{len(sentences):,} sentences, more than a key has room for ({MAX_ROWS:,})")
    division_ids, _, division_of_row = division_tables(sentences)
    for name, array in ((DOC_SENTENCES, doc_starts(sentences)), (DIVISION_IDS, division_ids)):
        _save(db_path, name, array)
    np.save(os.path.join(work_dir, DIVISION_OF_ROW), division_of_row)


def encoding_tables(db_path, work_dir):
    """The tables hits are encoded with (see encoded): the sentence table, the division table and the division of each
    sentence (see hits.division_tables), written by write_sentence_tables"""
    return (
        np.load(os.path.join(db_path, SENTENCES), mmap_mode="r"),
        np.load(os.path.join(db_path, DIVISION_IDS), mmap_mode="r"),
        np.load(os.path.join(work_dir, DIVISION_OF_ROW), mmap_mode="r"),
    )


def encoded(name, hit_rows, tables):
    """The Hits of a key (name, for errors) from their hitlist rows (bytes-like, 36 bytes a hit), sorted by key if they
    aren't in key order (then True too), checked: their rows are those they were made from (in that order). tables:
    see encoding_tables."""
    sentences, division_ids, division_of_row = tables
    old_rows = np.frombuffer(hit_rows, dtype=np.uint32).reshape(-1, ROW_COLUMNS)
    if not old_rows.flags.aligned:  # (small values in LMDB's pages)
        old_rows = old_rows.copy()
    keys, fields, in_order, bad = compact(old_rows, sentences, division_of_row)
    if bad >= 0:
        raise WordIndexError(
            f"{name}: hit {bad} ({old_rows[bad].tolist()}) has no sentence in the table, or a position past what a key "
            "has room for"
        )
    expected = old_rows
    if not in_order:
        order = np.argsort(keys, kind="stable")
        keys, fields, expected = keys[order], fields[order], old_rows[order]
    hits = hits_of(keys, fields)
    if not np.array_equal(rows(hits, division_ids), expected):
        raise WordIndexError(f"{name}: its hits made back into rows aren't those they were made from")
    return hits, not in_order


@contextmanager
def _values(index, overflow, overflow_words):
    """The value of each key of an index (its LMDB database, and its dir of overflow files), as hits.index_hits reads
    them: a function of the key, valid in the context"""
    env = lmdb.open(index, readonly=True, lock=False)
    try:
        with env.begin(buffers=True) as txn:

            def value_of(key):
                if key in overflow_words:
                    path = os.path.join(overflow, overflow_name(key))
                    return np.memmap(path, dtype=np.uint8, mode="r") if os.path.exists(path) else None
                return txn.get(key.encode("utf8"))

            yield value_of
    finally:
        env.close()


def _entries(txn, overflow, overflow_words):
    """The keys (bytes) of an index (txn: of its LMDB database), in order, each with its number of hits and the size of
    its value: those of the database, and those of the overflow files (overflow_words, in the dir overflow), which
    searches read rather than the database's"""
    files = sorted(key.encode("utf8") for key in overflow_words)

    def file_entry(key):
        path = os.path.join(overflow, overflow_name(key.decode("utf8")))
        if os.path.exists(path):
            yield key, overflow_count(path), os.path.getsize(path)

    j = 0
    for key, value in txn.cursor():
        key = bytes(key)
        while j < len(files) and files[j] < key:
            yield from file_entry(files[j])
            j += 1
        if j < len(files) and files[j] == key:
            continue  # (with the file, next)
        yield key, stored_count(value), len(value)
    for key in files[j:]:
        yield from file_entry(key)


def value_groups(entries):
    """The keys of a word's (or a lemma's) hits of each value of an attribute, word by word and attribute by
    attribute, when there are as many as the word's (each of its hits has a value): (word, its number of hits, [(key,
    number of hits, size) of each value]), from the keys of an index (entries, see _entries). Such a key is the word, a
    colon, the attribute, a colon and the value: it comes after the word, among the keys which start with it then a
    character before the colon (of other words, and of their values). It is a key of the longest word it starts with
    then a colon."""
    stack = []  # (key, number of hits, {attribute: values}) of keys which start with the one before

    def complete(word, n, attributes):
        for values in attributes.values():
            if n and sum(value[1] for value in values) == n:
                yield word, n, values

    for key, n, size in entries:
        while stack:
            word = stack[-1][0]
            if key.startswith(word) and key[len(word) : len(word) + 1] <= b":":
                break
            yield from complete(*stack.pop())
        for word, _, attributes in reversed(stack):
            if key[len(word) : len(word) + 1] == b":":
                attribute, colon, _ = key[len(word) + 1 :].partition(b":")
                if colon and attribute:
                    attributes.setdefault(attribute, []).append((key, n, size))
                break
        stack.append((key, n, {}))
    while stack:
        yield from complete(*stack.pop())


def derived_size(n_word, n, word):
    """The size of the value of a key of n of the n_word hits of word, made of word's (see hits.derived_value)"""
    skips, base = n_word - n, len(word.encode("utf8"))
    return 16 + 4 * skips + (-4 * skips % 8) + base + (-base % 8)


def derivable(groups):
    """The keys of groups (see value_groups) whose hits could be those of their word but some: of each, the value with
    most hits (the first of them), if they are at least DERIVED_SHARE of the word's, what its value would be (see
    hits.derived_value) is smaller than its own, and the word's hits can be told apart by uint32 indexes. (word, key,
    other values' keys, number of hits)."""
    for word, n_word, values in groups:
        top = max(range(len(values)), key=lambda i: (values[i][1], -i))
        key, n, size = values[top]
        word = word.decode("utf8")
        if n >= DERIVED_SHARE * n_word and n_word <= 1 << 32 and derived_size(n_word, n, word) < size:
            yield word, key.decode("utf8"), [value[0].decode("utf8") for i, value in enumerate(values) if i != top], n


@numba.jit(nopython=True, cache=True, nogil=True)
def _indexes(keys, others, out, at):
    """The indexes among keys (sorted) of others (sorted), found by galloping on from the last, in out from at: returns
    where they end there, -1 if some key of others isn't among keys"""
    n = len(keys)
    i = 0
    for j in range(len(others)):
        key = others[j]
        if i < n and keys[i] < key:
            low, step = i, 1  # keys[low] < key
            while low + step < n and keys[low + step] < key:
                low += step
                step <<= 1
            i, high = low + 1, min(low + step, n)
            while i < high:
                middle = (i + high) >> 1
                if keys[middle] < key:
                    i = middle + 1
                else:
                    high = middle
        if i == n or keys[i] != key:
            return -1
        out[at] = i
        at += 1
        i += 1
    return at


def check_derived(index, overflow, overflow_words, candidates):
    """The candidates (see derivable) whose hits are their word's but those of its other values, as searches read them
    (hits.index_hits), value for value: (their index among the candidates, their value)"""
    good = []
    with _values(index, overflow, overflow_words) as value_of:
        for c, (word, key, others, n) in enumerate(candidates):
            hits = index_hits(value_of, word)
            other_hits = [index_hits(value_of, other) for other in others]
            if hits is None or any(other is None for other in other_hits):
                continue
            other_keys = [keys_of(other) for other in other_hits]
            skips = np.empty(sum(len(keys) for keys in other_keys), np.int64)
            at = 0
            for keys in other_keys:
                at = _indexes(keys_of(hits), keys, skips, at)
                if at < 0:  # (a hit of another value isn't one of the word's)
                    break
            if at < 0:
                continue
            skips = np.sort(skips) if len(other_keys) > 1 else skips
            if len(skips) > 1 and not (skips[1:] > skips[:-1]).all():  # (a hit of two values)
                continue
            derived = derived_value(n, word, skips)
            hits = index_hits(lambda k: derived if k == key else value_of(k), key)
            whole = materialized(hits)
            if len(hits) == n and np.array_equal(whole.data, np.frombuffer(value_of(key), dtype=np.uint64)):
                good.append((c, derived))
    return good


def derive_common_values(index, overflow, overflow_words, cores, new_index, new_overflow):
    """Write a copy of an index (its LMDB database, and its dir of overflow files, those of overflow_words) at new_index
    and new_overflow, but for a word's (or a lemma's) hits of its most common value of an attribute: those of the word
    but those of its other values, their indexes among the word's stored instead (see hits.derived_value), where every
    hit of the word has a value, its value would be smaller so, and they are the same, value for value. Returns the
    number of such keys, and of their hits."""
    env = lmdb.open(index, readonly=True, lock=False)
    with env.begin(buffers=True) as txn:
        candidates = list(derivable(value_groups(_entries(txn, overflow, overflow_words))))
    env.close()
    # Checked in parts of about as many hits
    target = max(1, sum(candidate[3] for candidate in candidates) // (cores * PARTS_PER_CORE))
    parts, part, part_hits = [], [], 0
    for candidate in candidates:
        part.append(candidate)
        part_hits += candidate[3]
        if part_hits >= target:
            parts.append(part)
            part, part_hits = [], 0
    if part:
        parts.append(part)
    del candidates
    derived = {}
    with process_pool(cores) as pool:
        jobs = [pool.submit(check_derived, index, overflow, overflow_words, part) for part in parts]
        for part, job in zip(parts, jobs):
            for c, value in job.result():
                derived[part[c][1].encode("utf8")] = value
    del parts
    # The copy: the database's values in key order (no compacting needed), and the files, linked when they're the same
    old_env = lmdb.open(index, readonly=True, lock=False)
    new_env = lmdb.open(new_index, map_size=2 * 1024 * 1024 * 1024 * 1024, sync=False)
    with old_env.begin(buffers=True) as old_txn:
        txn = new_env.begin(write=True)
        uncommitted = 0
        for key, value in old_txn.cursor():
            value = derived.get(bytes(key), value)
            if uncommitted + len(value) > COMMIT_BYTES and uncommitted:
                txn.commit()
                txn = new_env.begin(write=True)
                uncommitted = 0
            txn.put(key, value, append=True)
            uncommitted += len(key) + len(value)
        txn.commit()
    old_env.close()
    new_env.sync(True)
    new_env.close()
    os.mkdir(new_overflow)
    files = {key.encode("utf8") for key in overflow_words}
    files = {overflow_name(key.decode("utf8")): value for key, value in derived.items() if key in files}
    for name in sorted(os.listdir(overflow)):
        if name in files:
            with open(os.path.join(new_overflow, name), "wb") as output:
                output.write(files[name])
        else:
            os.link(os.path.join(overflow, name), os.path.join(new_overflow, name))
    return len(derived), sum(stored_count(value) for value in derived.values())


@numba.jit(nopython=True, cache=True, nogil=True)
def _scatter(lay, offsets, token_ids, w, token_bytes, token_pages):
    """Put the byte offset and the page of each hit of word w of the collocation arrays (its hits: the value of layout
    lay[:, 0]) at its word there (see runtime/attribute_terms.py). Returns their number, -1 - i if hit i isn't a word
    w of the arrays or isn't after the one before."""
    previous = np.uint64(0)
    for i in range(lay[0, 0]):
        key = key_at(lay, 0, i)
        if i and key <= previous:
            return -1 - i
        previous = key
        row = np.int64(key >> ROW_SHIFT)
        t = np.int64(offsets[row]) + np.int64(key & POS_MASK) - 1
        if row + 1 >= len(offsets) or t >= np.int64(offsets[row + 1]) or token_ids[t] != w:
            return -1 - i
        token_bytes[t] = field_at(lay, 0, i, BYTE)
        token_pages[t] = field_at(lay, 0, i, PAGE)
    return lay[0, 0]


def _save(db_path, name, array):
    path = os.path.join(db_path, name)
    np.save(f"{path}.tmp.npy", array)
    os.replace(f"{path}.tmp.npy", path)


def write_token_tables(db_path, overflow_words):
    """Write the byte offset and the page of each word of the collocation arrays of a database (its data directory) with
    word properties, for terms of properties alone (see runtime/attribute_terms.py): those of its hits in the index,
    each word's (its form's) checked to be at its word, every word once. Returns what was done, None for a database
    without word properties."""
    if not property_names(db_path):
        return None
    colloc = os.path.join(db_path, "collocations")
    token_ids = np.load(os.path.join(colloc, "token_ids.npy"), mmap_mode="r")
    offsets = np.load(os.path.join(colloc, "sent_offsets.npy"), mmap_mode="r")
    vocab_offsets = np.load(os.path.join(colloc, "vocab_offsets.npy"))
    with open(os.path.join(colloc, "vocab_strings.bin"), "rb") as strings_file:
        strings = strings_file.read()
    n = len(token_ids)
    token_bytes = np.zeros(n, np.uint32)
    token_pages = np.zeros(n, np.uint32)
    filled = 0
    with _values(os.path.join(db_path, INDEX), os.path.join(db_path, OVERFLOW_DIR), overflow_words) as value_of:
        for w in range(len(vocab_offsets) - 1):
            form = strings[vocab_offsets[w] : vocab_offsets[w + 1]].decode("utf8")
            hits = index_hits(value_of, form)
            if hits is None:  # (a word with no hits: the count tells)
                continue
            done = _scatter(hits_layout(hits), offsets, token_ids, w, token_bytes, token_pages)
            if done < 0:
                raise WordIndexError(f"{form}: its hit {-1 - done} isn't a word {form} of the collocation arrays")
            filled += done
    if filled != n:
        raise WordIndexError(f"the index has {filled:,} of the {n:,} words of the collocation arrays")
    # the pages: each run of words of a page
    starts = np.flatnonzero(token_pages[1:] != token_pages[:-1]) + 1
    starts = np.concatenate([np.zeros(min(n, 1), np.int64), starts.astype(np.int64)])
    _save(db_path, PAGE_STARTS, starts)
    _save(db_path, PAGE_IDS, token_pages[starts])
    _save(db_path, TOKEN_BYTES, token_bytes)  # (last: a database with it has them all)
    return f"the byte offsets and pages of {n:,} words ({len(starts):,} runs of a page)"


def _remove(path):
    if os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.exists(path):
        os.remove(path)


def store_index(db_path, cores, overflow_words, index, overflow):
    """Put a word index of encoded hits (its LMDB database at index, its overflow files, those of overflow_words, in the
    dir overflow) in place in a database (its data directory): with a word's hits of its most common value of an
    attribute made of the word's (see derive_common_values), the database last (a database with it has the index), then
    the byte offsets and pages of its words (see write_token_tables). Returns what was done."""
    n_derived, derived_hits = derive_common_values(
        index, overflow, overflow_words, cores, f"{index}.derived", f"{overflow}.derived"
    )
    for path in (index, overflow):
        _remove(path)
    final_index, final_overflow = os.path.join(db_path, INDEX), os.path.join(db_path, OVERFLOW_DIR)
    _remove(final_overflow)
    os.rename(f"{overflow}.derived", final_overflow)
    if os.path.exists(final_index):
        replaced = f"{final_index}.replaced"
        _remove(replaced)
        os.rename(final_index, replaced)
        os.rename(f"{index}.derived", final_index)
        _remove(replaced)
    else:
        os.rename(f"{index}.derived", final_index)
    summary = f"{n_derived:,} keys' hits made of others' ({derived_hits:,} hits)"
    tables_done = write_token_tables(db_path, overflow_words)
    return f"{summary}; {tables_done}" if tables_done else summary
