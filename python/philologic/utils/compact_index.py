"""Write the word index of databases loaded before this version of PhiloLogic in its format (see runtime/hits.py):
data/hits.lmdb and data/overflow_hits, about 15 bytes a hit, and the small tables searches read with it
(collocations/doc_sentences.npy and division_ids.npy), from data/words.lmdb and data/overflow_words, 36 bytes a hit,
which are left as they are (remove them once the database is searched with the new index); for a database with word
properties, the byte offset and page of each word, which searches of properties alone read (collocations/
token_bytes.npy, page_starts.npy and page_ids.npy, see runtime/attribute_terms.py), from the new index. The hits of
every key are checked: made back into rows, they are those of the old index. A key's hits out of order (as for some
lemmas with a space of old loads) are sorted, and reported. A word's (or a lemma's) hits of its most common value of
an attribute (aimer:pos:VERB) are stored as those of the word but those of its other values (their indexes among the
word's), once checked to be the same (see derive_common_values). Databases that have the index are left alone,
unless --force is given (but for the byte offsets and pages of their words, written if they have none).
It needs the database's collocation arrays (data/collocations, see extras/migrate.py), and takes about as much space
again as half of the old index. Run it as a user who can write the databases' data directories; --cores, the
processes it converts in (4 by default).

    python3 -m philologic.utils.compact_index [--force] [--cores N] /var/www/html/philologic5/mydb [...]
"""

import os
import shutil
import sys
import time
from contextlib import contextmanager

import lmdb
import numba
import numpy as np

from philologic.loadtime.Loader import merge_indexes, open_index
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
    value_bytes,
)
from philologic.runtime.word_properties import property_names
from philologic.utils.processes import process_pool

OLD_INDEX = "words.lmdb"
OLD_OVERFLOW_DIR = "overflow_words"
COMMIT_BYTES = 256 * 1024 * 1024  # stored in a part of the index per transaction
PART_DIR = "compact_index_parts.tmp"  # (in the data directory, removed once done)
PARTS_PER_CORE = 8  # parts of the keys, by the bytes of their hits: a part per core would leave cores idle at the end
# A word's hits of a value of an attribute are stored as the word's but some if they are at least this share of them:
# searches then read at most 1 / DERIVED_SHARE as many hits as they would of their own (see derivable)
DERIVED_SHARE = 0.95


class ConversionError(RuntimeError):
    pass


def converted(name, old_value, tables):
    """The Hits of a key of the old index (its 36-byte rows), sorted by key if they aren't in key order (then True
    too), checked: their rows are those of the old index (in that order). tables: the sentence table, the division
    table and the division of each sentence (see hits.division_tables)."""
    sentences, division_ids, division_of_row = tables
    old_rows = np.frombuffer(old_value, dtype=np.uint32).reshape(-1, ROW_COLUMNS)
    if not old_rows.flags.aligned:  # (small values in LMDB's pages)
        old_rows = old_rows.copy()
    keys, fields, in_order, bad = compact(old_rows, sentences, division_of_row)
    if bad >= 0:
        raise ConversionError(
            f"{name}: hit {bad} ({old_rows[bad].tolist()}) has no sentence in the table, or a position past what a key "
            "has room for"
        )
    expected = old_rows
    if not in_order:
        order = np.argsort(keys, kind="stable")
        keys, fields, expected = keys[order], fields[order], old_rows[order]
    hits = hits_of(keys, fields)
    if not np.array_equal(rows(hits, division_ids), expected):
        raise ConversionError(f"{name}: its hits made back into rows aren't those of the old index")
    return hits, not in_order


def _tables(db_path):
    """The tables converted keys are made with, as the workers have them (see converted)"""
    part_dir = os.path.join(db_path, PART_DIR)
    return (
        np.load(os.path.join(db_path, SENTENCES), mmap_mode="r"),
        np.load(os.path.join(db_path, DIVISION_IDS), mmap_mode="r"),
        np.load(os.path.join(part_dir, "division_of_row.npy"), mmap_mode="r"),
    )


def convert_part(db_path, part_path, first_key, end_key):
    """Write the hits of the keys of the old index from first_key to end_key (not included, None: to the last) in a
    new LMDB database at part_path. Returns the number of keys and hits, and the keys sorted (see converted)."""
    tables = _tables(db_path)
    old_env = lmdb.open(os.path.join(db_path, OLD_INDEX), readonly=True, lock=False)
    part_env = open_index(part_path)
    n_keys, n_hits, sorted_keys = 0, 0, []
    with old_env.begin(buffers=True) as old_txn:
        cursor = old_txn.cursor()
        txn = part_env.begin(write=True)
        uncommitted = 0
        if cursor.set_range(first_key):
            for key, value in cursor:
                if end_key is not None and bytes(key) >= end_key:
                    break
                key = bytes(key)
                hits, was_sorted = converted(key.decode("utf8", "replace"), value, tables)
                if was_sorted:
                    sorted_keys.append(key.decode("utf8", "replace"))
                data = value_bytes(hits)
                if uncommitted + len(data) > COMMIT_BYTES and uncommitted:
                    txn.commit()
                    txn = part_env.begin(write=True)
                    uncommitted = 0
                txn.put(key, data, append=True)
                uncommitted += len(key) + len(data)
                n_keys += 1
                n_hits += len(hits)
        txn.commit()
    old_env.close()
    part_env.sync(True)
    part_env.close()
    return n_keys, n_hits, sorted_keys


def convert_overflow_file(db_path, name, destination):
    """Write the hits of an overflow file of the old index (name, in data/overflow_words) to the same name in
    destination. Returns the number of hits, and whether they were sorted (see converted)."""
    old = np.fromfile(os.path.join(db_path, OLD_OVERFLOW_DIR, name), dtype=np.uint8)
    hits, was_sorted = converted(name, old, _tables(db_path))
    with open(os.path.join(destination, name), "wb") as output:
        output.write(value_bytes(hits))
    return len(hits), was_sorted


def key_ranges(index_path, n_parts):
    """The keys of an LMDB database in about n_parts ranges of as many bytes of values (as far as the size of its file
    tells): (first key, end key) pairs, the last end key None"""
    target = max(1, os.path.getsize(os.path.join(index_path, "data.mdb")) // max(1, n_parts))
    env = lmdb.open(index_path, readonly=True, lock=False)
    firsts, part_bytes = [], target
    with env.begin(buffers=True) as txn:
        for key, value in txn.cursor():
            if part_bytes >= target:
                firsts.append(bytes(key))
                part_bytes = 0
            part_bytes += len(value)
    env.close()
    return list(zip(firsts, firsts[1:] + [None]))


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
                raise ConversionError(f"{form}: its hit {-1 - done} isn't a word {form} of the collocation arrays")
            filled += done
    if filled != n:
        raise ConversionError(f"the index has {filled:,} of the {n:,} words of the collocation arrays")
    # the pages: each run of words of a page
    starts = np.flatnonzero(token_pages[1:] != token_pages[:-1]) + 1
    starts = np.concatenate([np.zeros(min(n, 1), np.int64), starts.astype(np.int64)])
    _save(db_path, PAGE_STARTS, starts)
    _save(db_path, PAGE_IDS, token_pages[starts])
    _save(db_path, TOKEN_BYTES, token_bytes)  # (last: a database with it has them all)
    return f"the byte offsets and pages of {n:,} words ({len(starts):,} runs of a page)"


def overflow_keys(db_path):
    """The keys of the overflow files of a database (its data directory), as its db.locals.py has them"""
    from philologic.Config import DB_LOCALS_DEFAULTS, DB_LOCALS_HEADER, Config

    return set(Config(os.path.join(db_path, "db.locals.py"), DB_LOCALS_DEFAULTS, DB_LOCALS_HEADER).overflow_words)


def _remove(path):
    if os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.exists(path):
        os.remove(path)


def convert(db_path, cores, overflow_words=None):
    """Write the index of a database (its data directory) in the new format, beside the old. overflow_words: the keys
    of its overflow files, if not those of its db.locals.py. Returns what was done."""
    started = time.time()
    index = os.path.join(db_path, INDEX)
    tmp_index = f"{index}.tmp"
    overflow = os.path.join(db_path, OVERFLOW_DIR)
    tmp_overflow = f"{overflow}.tmp"
    part_dir = os.path.join(db_path, PART_DIR)
    for path in (tmp_index, tmp_overflow, part_dir, f"{tmp_index}.derived", f"{tmp_overflow}.derived"):
        _remove(path)
    os.mkdir(tmp_overflow)
    os.mkdir(part_dir)
    # The small tables (see hits.tables), and the division of each sentence for the workers
    sentences = np.load(os.path.join(db_path, SENTENCES), mmap_mode="r")
    if len(sentences) > MAX_ROWS:
        raise ConversionError(f"{len(sentences):,} sentences, more than a key has room for ({MAX_ROWS:,})")
    division_ids, _, division_of_row = division_tables(sentences)
    for name, array in ((DOC_SENTENCES, doc_starts(sentences)), (DIVISION_IDS, division_ids)):
        path = os.path.join(db_path, name)
        np.save(f"{path}.tmp.npy", array)
        os.replace(f"{path}.tmp.npy", path)
    np.save(os.path.join(part_dir, "division_of_row.npy"), division_of_row)
    del sentences, division_of_row
    old_overflow = os.path.join(db_path, OLD_OVERFLOW_DIR)
    overflow_names = sorted(os.listdir(old_overflow)) if os.path.isdir(old_overflow) else []
    ranges = key_ranges(os.path.join(db_path, OLD_INDEX), cores * PARTS_PER_CORE)
    part_paths = [os.path.join(part_dir, f"part.{i}.lmdb") for i in range(len(ranges))]
    n_keys, n_hits, sorted_keys = 0, 0, []
    try:
        with process_pool(cores) as pool:
            overflow_jobs = [
                (name, pool.submit(convert_overflow_file, db_path, name, tmp_overflow)) for name in overflow_names
            ]
            part_jobs = [
                pool.submit(convert_part, db_path, path, first, end) for path, (first, end) in zip(part_paths, ranges)
            ]
            for job in part_jobs:
                part_keys, part_hits, part_sorted = job.result()
                n_keys += part_keys
                n_hits += part_hits
                sorted_keys += part_sorted
            for name, job in overflow_jobs:
                file_hits, was_sorted = job.result()
                n_hits += file_hits
                if was_sorted:
                    sorted_keys.append(f"{OLD_OVERFLOW_DIR}/{name}")
        merge_indexes(part_paths, tmp_index)
    finally:
        _remove(part_dir)
    # A word's hits of its most common value of an attribute: its own, but those of its other values
    if overflow_words is None:
        overflow_words = overflow_keys(db_path)
    n_derived, derived_hits = derive_common_values(
        tmp_index, tmp_overflow, overflow_words, cores, f"{tmp_index}.derived", f"{tmp_overflow}.derived"
    )
    for path in (tmp_index, tmp_overflow):
        _remove(path)
        os.rename(f"{path}.derived", path)
    # The index last: a database with it is converted
    _remove(overflow)
    os.rename(tmp_overflow, overflow)
    if os.path.exists(index):
        replaced = f"{index}.replaced"
        _remove(replaced)
        os.rename(index, replaced)
        os.rename(tmp_index, index)
        _remove(replaced)
    else:
        os.rename(tmp_index, index)
    tables_done = write_token_tables(db_path, overflow_words)

    def size(path):
        if os.path.isfile(path):
            return os.path.getsize(path)
        return sum(e.stat().st_size for e in os.scandir(path) if e.is_file()) if os.path.isdir(path) else 0

    old_size = size(os.path.join(db_path, OLD_INDEX)) + size(old_overflow)
    new_size = size(index) + size(overflow)
    summary = (
        f"{n_keys:,} keys and {len(overflow_names):,} overflow files, {n_hits:,} hits: {old_size / 2**30:.2f} GiB -> "
        f"{new_size / 2**30:.2f} GiB ({new_size / max(1, n_hits):.1f} bytes a hit), in {time.time() - started:.0f}s; "
        f"{n_derived:,} keys' hits made of others' ({derived_hits:,} hits)"
    )
    if sorted_keys:
        shown = ", ".join(sorted_keys[:20]) + (" ..." if len(sorted_keys) > 20 else "")
        summary += f"; {len(sorted_keys)} keys whose hits were out of order, sorted: {shown}"
    if tables_done:
        summary += f"; {tables_done}"
    return summary


def replace_old_index(db_path, cores, overflow_words=None):
    """Write the index of a database (its data directory) in the new format, and remove the old one (as a load does
    once it built it). overflow_words: see convert. Returns what was done."""
    summary = convert(db_path, cores, overflow_words)
    _remove(os.path.join(db_path, OLD_INDEX))
    _remove(os.path.join(db_path, OLD_OVERFLOW_DIR))
    return summary


def main(databases, force=False, cores=4):
    failed = False
    for database in databases:
        db_path = os.path.join(database, "data") if os.path.isdir(os.path.join(database, "data")) else database
        if not os.path.exists(os.path.join(db_path, SENTENCES)):
            print(f"{database}: no sentence table ({SENTENCES}): run extras/migrate.py first", file=sys.stderr)
            failed = True
            continue
        if not os.path.exists(os.path.join(db_path, OLD_INDEX)) and not os.path.exists(os.path.join(db_path, INDEX)):
            print(f"{database}: no {OLD_INDEX} to convert", file=sys.stderr)
            failed = True
            continue
        if not force and os.path.exists(os.path.join(db_path, INDEX)):
            if property_names(db_path) and not os.path.exists(os.path.join(db_path, TOKEN_BYTES)):
                try:
                    print(f"{database}: already has {INDEX}; {write_token_tables(db_path, overflow_keys(db_path))}")
                except ConversionError as error:
                    print(f"{database}: its words' byte offsets and pages not written: {error}", file=sys.stderr)
                    failed = True
            else:
                print(f"{database}: already has {INDEX}", flush=True)
            continue
        try:
            print(f"{database}: {convert(db_path, cores)}", flush=True)
        except ConversionError as error:
            print(f"{database}: not converted: {error}", file=sys.stderr)
            failed = True
    return not failed


if __name__ == "__main__":
    args = sys.argv[1:]
    force = "--force" in args
    cores = 4
    if "--cores" in args:
        at = args.index("--cores")
        try:
            cores = int(args[at + 1])
        except (IndexError, ValueError):
            sys.exit(__doc__)
        del args[at : at + 2]
    databases = [a for a in args if a != "--force"]
    if not databases or cores < 1:
        sys.exit(__doc__)
    sys.exit(0 if main(databases, force=force, cores=cores) else 1)
