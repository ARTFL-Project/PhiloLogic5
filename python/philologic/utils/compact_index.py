"""Write the word index of databases loaded before this version of PhiloLogic in its format (see runtime/hits.py):
data/hits.lmdb and data/overflow_hits, about 15 bytes a hit, and the small tables searches read with it
(collocations/doc_sentences.npy and division_ids.npy), from data/words.lmdb and data/overflow_words, 36 bytes a hit,
which are left as they are (remove them once the database is searched with the new index). The hits of every key are
checked: made back into rows, they are those of the old index. A key's hits out of order (as for some lemmas with a
space of old loads) are sorted, and reported. Databases that have the index are left alone, unless --force is given.
It needs the database's collocation arrays (data/collocations, see extras/migrate.py), and takes about as much space
again as half of the old index. Run it as a user who can write the databases' data directories; --cores, the
processes it converts in (4 by default).

    python3 -m philologic.utils.compact_index [--force] [--cores N] /var/www/html/philologic5/mydb [...]
"""

import os
import shutil
import sys
import time

import lmdb
import numpy as np

from philologic.loadtime.Loader import merge_indexes, open_index
from philologic.runtime.hits import (
    DIVISION_IDS,
    DOC_SENTENCES,
    INDEX,
    MAX_ROWS,
    OVERFLOW_DIR,
    ROW_COLUMNS,
    SENTENCES,
    compact,
    division_tables,
    doc_starts,
    hits_of,
    rows,
    value_bytes,
)
from philologic.utils.processes import process_pool

OLD_INDEX = "words.lmdb"
OLD_OVERFLOW_DIR = "overflow_words"
COMMIT_BYTES = 256 * 1024 * 1024  # stored in a part of the index per transaction
PART_DIR = "compact_index_parts.tmp"  # (in the data directory, removed once done)
PARTS_PER_CORE = 8  # parts of the keys, by the bytes of their hits: a part per core would leave cores idle at the end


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


def _remove(path):
    if os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.exists(path):
        os.remove(path)


def convert(db_path, cores):
    """Write the index of a database (its data directory) in the new format, beside the old. Returns what was done."""
    started = time.time()
    index = os.path.join(db_path, INDEX)
    tmp_index = f"{index}.tmp"
    overflow = os.path.join(db_path, OVERFLOW_DIR)
    tmp_overflow = f"{overflow}.tmp"
    part_dir = os.path.join(db_path, PART_DIR)
    for path in (tmp_index, tmp_overflow, part_dir):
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

    def size(path):
        if os.path.isfile(path):
            return os.path.getsize(path)
        return sum(e.stat().st_size for e in os.scandir(path) if e.is_file()) if os.path.isdir(path) else 0

    old_size = size(os.path.join(db_path, OLD_INDEX)) + size(old_overflow)
    new_size = size(index) + size(overflow)
    summary = (
        f"{n_keys:,} keys and {len(overflow_names):,} overflow files, {n_hits:,} hits: {old_size / 2**30:.2f} GiB -> "
        f"{new_size / 2**30:.2f} GiB ({new_size / max(1, n_hits):.1f} bytes a hit), in {time.time() - started:.0f}s"
    )
    if sorted_keys:
        shown = ", ".join(sorted_keys[:20]) + (" ..." if len(sorted_keys) > 20 else "")
        summary += f"; {len(sorted_keys)} keys whose hits were out of order, sorted: {shown}"
    return summary


def replace_old_index(db_path, cores):
    """Write the index of a database (its data directory) in the new format, and remove the old one (as a load does
    once it built it). Returns what was done."""
    summary = convert(db_path, cores)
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
        if not os.path.exists(os.path.join(db_path, OLD_INDEX)):
            print(f"{database}: no {OLD_INDEX} to convert", file=sys.stderr)
            failed = True
            continue
        if not force and os.path.exists(os.path.join(db_path, INDEX)):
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
