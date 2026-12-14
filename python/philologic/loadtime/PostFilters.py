#!/var/lib/philologic5/philologic_env/bin/python3


import array
import gc
import hashlib
import io
import os
import queue
import sqlite3
import struct as _struct
import time
from collections import Counter, defaultdict, deque
from contextlib import contextmanager, nullcontext
from functools import partial

import lmdb
import lz4.frame
import numba
import numpy as np
import pandas as pd
import regex as re
from orjson import loads
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm
from unidecode import unidecode

from philologic.Config import DB_LOCALS_DEFAULTS
from philologic.utils import count_lines, process_pool, run_shell, thread_pool


class ByteRange(io.RawIOBase):
    """The bytes of a file from start to end, as a file"""

    def __init__(self, path, start, end):
        self.file = open(path, "rb")
        self.file.seek(start)
        self.remaining = end - start

    def readable(self):
        return True

    def readinto(self, buffer):
        with memoryview(buffer) as view:
            read = self.file.readinto(view[: min(len(view), self.remaining)])
        self.remaining -= read
        return read

    def close(self):
        self.file.close()
        super().close()


@contextmanager
def open_lz4_lines(path, byte_range=None):
    """Open an lz4 compressed file to iterate over its lines: same lines as iterating over lz4.frame.open(path),
    but about twice as fast thanks to a larger read buffer. byte_range: (start, end) of whole lz4 frames of the file
    to read only."""
    source = path if byte_range is None else io.BufferedReader(ByteRange(path, *byte_range), buffer_size=1 << 20)
    with lz4.frame.open(source) as compressed_file:
        yield io.BufferedReader(compressed_file, buffer_size=1 << 20)
    if byte_range is not None:
        source.close()


SQL_INSERT_BATCH = 10000  # rows inserted by make_sql_table at once, at most

try:
    import icu
except ImportError:  # KWICs then sort words in the byte order of their UTF-8
    icu = None


def vocab_sort_ranks(vocab, accents=True):
    """The rank of each word of vocab in alphabetical order, for sorting KWICs: words sorting alike share one.

    The order is Unicode's collation (CLDR root, through ICU): words of the same letters sort by their accents, then
    case, or with accents=False, alike. Without PyICU, it is the byte order of their UTF-8, unidecoded without accents.
    """
    if icu is None:
        keys = [(word if accents else unidecode(word)).encode("utf-8")[:48] for word in vocab]
    else:
        collator = icu.Collator.createInstance(icu.Locale.getRoot())
        collator.setAttribute(icu.UCollAttribute.NORMALIZATION_MODE, icu.UCollAttributeValue.ON)
        collator.setStrength(icu.Collator.TERTIARY if accents else icu.Collator.PRIMARY)
        keys = [collator.getSortKey(word) for word in vocab]
    keys = np.array(keys, dtype=object)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    differs = np.ones(len(keys), dtype=np.bool_)
    differs[1:] = sorted_keys[1:] != sorted_keys[:-1]
    ranks = np.empty(len(keys), dtype=np.uint32)
    ranks[order] = np.cumsum(differs) - 1
    return ranks


def make_sql_table(table, file_in, db_file="toms.db", indices=None, depth=7, verbose=True):
    """SQL Loader function"""

    def inner_make_sql_table(loader_obj):
        if verbose is True:
            print(f"{time.ctime()}: Loading the {table} SQLite table...")
        else:
            print(f"Loading the {table} SQLite table...")
        db_destination = os.path.join(loader_obj.destination, db_file)
        line_count = count_lines(file_in)
        conn = sqlite3.connect(db_destination, detect_types=sqlite3.PARSE_DECLTYPES)
        conn.execute("PRAGMA cache_size=-1000000")  # 1 GB of page cache: indexes of large tables build faster
        conn.execute("PRAGMA synchronous=OFF")  # no syncing at each statement: the file is synced once complete
        conn.text_factory = str
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        if table == "toms":
            query = f"create table if not exists {table} (philo_type text, philo_name text, philo_id text, philo_seq text, year int)"
        else:
            query = f"create table if not exists {table} (philo_type, philo_name, philo_id, philo_seq)"
        cursor.execute(query)
        # Consecutive rows with the same columns are inserted together. As when inserting rows one by one, columns
        # are added before the first row which has them, when the table has no such column (SQLite ignores the case
        # of ASCII letters in column names, as bytes.lower does)
        table_columns = {i[1].encode("utf-8").lower() for i in cursor.execute(f"PRAGMA table_info({table})")}
        batch_columns, batch = None, []

        def insert_batch():
            if batch:
                insert = (
                    f"INSERT INTO {table} ({','.join(batch_columns)}) values ({','.join('?' * len(batch_columns))});"
                )
                cursor.executemany(insert, batch)
                batch.clear()

        with tqdm(total=line_count, leave=False, desc=f"Loading the {table} table") as pbar:
            with open(file_in, encoding="utf8") as input_file:
                for sequence, line in enumerate(input_file):
                    philo_type, philo_name, philo_id, attrib = line.split("\t", 3)
                    fields = philo_id.split(None, 8)
                    if len(fields) == 9:
                        row = loads(attrib)
                        row["philo_type"] = philo_type
                        row["philo_name"] = philo_name
                        row["philo_id"] = " ".join(fields[:depth])
                        row["philo_seq"] = sequence
                        columns = tuple(row)
                        if columns != batch_columns or len(batch) == SQL_INSERT_BATCH:
                            insert_batch()
                            if columns != batch_columns:
                                if any(column.encode("utf-8").lower() not in table_columns for column in columns):
                                    cursor.execute(f"PRAGMA table_info({table})")
                                    column_list = [i[1] for i in cursor]
                                    for column in columns:
                                        if column not in column_list:
                                            if column not in loader_obj.parser_config["metadata_sql_types"]:
                                                cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} text;")
                                            else:
                                                cursor.execute(
                                                    f"ALTER TABLE {table} ADD COLUMN {column} {loader_obj.parser_config['metadata_sql_types'][column]};"
                                                )
                                            table_columns.add(column.encode("utf-8").lower())
                                batch_columns = columns
                        batch.append(tuple(row.values()))
                    pbar.update()
                insert_batch()
        conn.commit()

        if indices is not None:
            for index in indices:
                try:
                    if isinstance(index, str):
                        index = (index,)
                    index_name = f'{table}_{"_".join(index)}_index'
                    index = ",".join(index)
                    cursor.execute(f"create index if not exists {index_name} on {table} ({index})")
                    if table == "toms":
                        index_null_name = f"{index}_null_index"  # this is for hitlist stats queries which require indexing philo_id with null metadata values
                        cursor.execute(
                            f"CREATE UNIQUE INDEX IF NOT EXISTS {index_null_name} ON toms(philo_id, {index}) WHERE {index} IS NULL"
                        )
                except sqlite3.OperationalError:
                    pass
        conn.commit()
        conn.close()
        db_file_descriptor = os.open(db_destination, os.O_RDONLY)
        try:
            os.fsync(db_file_descriptor)
        finally:
            os.close(db_file_descriptor)

        if not loader_obj.debug:
            os.system(f"rm {file_in}")

    return inner_make_sql_table



def missing_value(attr_name):
    """The value of a word attribute in the collocation arrays for a word without one"""
    return "lemma:" if attr_name == "lemma" else ""


def collocation_file_arrays(args):
    """Read one words_and_philo_ids file for make_collocation_database. Returns its words' ids in local
    vocabularies (listed in order of first occurrence), and where its sentences start with their keys; the ids of the
    values of each word attribute of word_attributes, and with skip (a set), of each other attribute of its words not in
    skip too, with the names of those some word has a value of."""
    path, word_attributes, skip = args
    vocab = {}  # token string -> local ID
    token_ids = array.array("I")
    sent_starts = array.array("Q")  # position among the file's words where each sentence starts
    sent_keys_flat = array.array("I")  # 6 uint32s per sentence, flattened
    attr_vocabs = {attr_name: {} for attr_name in word_attributes}
    attr_ids = {attr_name: array.array("I") for attr_name in word_attributes}
    seen = set(word_attributes)  # the attributes of the words so far
    word_count = 0
    current_sentence = None
    first_sentence = None
    with open_lz4_lines(path) as input_file:
        for line in input_file:
            word_obj = loads(line.decode("utf8"))
            if word_obj["philo_type"] != "word":
                continue

            # Track sentence boundaries
            position_parts = word_obj["position"].split()
            sent_key = tuple(int(x) for x in position_parts[:6])
            if sent_key != current_sentence:
                if current_sentence is None:
                    first_sentence = sent_key
                current_sentence = sent_key
                sent_starts.append(word_count)
                sent_keys_flat.extend(sent_key)

            # Token -> vocab ID
            token = word_obj["token"]
            token_id = vocab.get(token)
            if token_id is None:
                token_id = vocab[token] = len(vocab)
            token_ids.append(token_id)

            # Per-attribute IDs
            if skip is not None and not seen.issuperset(word_obj):
                for attr_name in word_obj:
                    if attr_name not in seen:
                        seen.add(attr_name)
                        if attr_name not in skip:  # (the words before have no value of it)
                            attr_vocabs[attr_name] = {missing_value(attr_name): 0} if word_count else {}
                            attr_ids[attr_name] = array.array("I", bytes(4 * word_count))
            for attr_name, attr_vocab in attr_vocabs.items():
                val = word_obj.get(attr_name, "")
                if attr_name == "lemma":
                    val = f"lemma:{val}"
                if val not in attr_vocab:
                    attr_vocab[val] = len(attr_vocab)
                attr_ids[attr_name].append(attr_vocab[val])

            word_count += 1
    valued = [name for name, values in attr_vocabs.items() if len(values) > (missing_value(name) in values)]
    return (
        word_count,
        token_ids.tobytes(),
        list(vocab),
        sent_starts.tobytes(),
        sent_keys_flat.tobytes(),
        first_sentence,
        current_sentence,
        {attr_name: (attr_ids[attr_name].tobytes(), list(attr_vocabs[attr_name])) for attr_name in attr_ids},
        valued,
    )


def to_global_ids(local_ids, local_vocab, global_vocab):
    """Map IDs in a file's vocabulary to IDs in the global vocabulary, adding new entries in order"""
    mapping = np.empty(len(local_vocab), dtype=np.uint32)
    for local_id, key in enumerate(local_vocab):
        global_id = global_vocab.get(key)
        if global_id is None:
            global_id = global_vocab[key] = len(global_vocab)
        mapping[local_id] = global_id
    return mapping[np.frombuffer(local_ids, dtype=np.uint32)]


def make_collocation_database(loader_obj, db_destination):
    """Build flat columnar arrays for vectorized collocation computation.

    Creates numpy arrays storing token IDs, sentence offsets, and sentence keys
    that enable fully vectorized collocation counting at runtime.
    """
    write_collocation_arrays(loader_obj, db_destination)  # its arrays freed: the counts read them from their files
    write_collocation_counts(loader_obj, db_destination)


def write_collocation_counts(loader_obj, db_destination):
    """The counts of make_collocation_database, from the collocation arrays in db_destination"""
    print(f"{time.ctime()}: Counting the sentences and occurrences of each word...")
    write_corpus_counts(db_destination)

    print(f"{time.ctime()}: Counting the sentences each pair of words is in...")
    write_cooccurrence(db_destination, max(1, getattr(loader_obj, "cores", 1) or 1))

    print(f"{time.ctime()}: Collocation database built successfully.")


def write_collocation_arrays(loader_obj, db_destination, skip=None):
    """The collocation arrays of make_collocation_database, written into db_destination, with those of the attributes
    of words of loader_obj.word_attributes, and with skip (a set), of the other attributes of the words not in skip
    some word has a value of, if they have some other than a lemma (as the loader has it, see Loader.index_words).
    Returns the attributes they have."""
    print(f"{time.ctime()}: Building collocation columnar database...")

    vocab = {}  # token string -> uint32 ID
    token_ids = []  # uint32 array per file
    sent_keys_flat = []  # uint32 array per file, 6 uint32s per sentence
    sent_offsets = [np.zeros(1, dtype=np.uint64)]  # uint64 arrays, cumulative word count

    # Per-attribute arrays (only if word_attributes exist)
    word_attributes = list(loader_obj.word_attributes)
    attr_vocabs = {}
    attr_ids = {}
    for attr_name in word_attributes:
        attr_vocabs[attr_name] = {}
        attr_ids[attr_name] = []
    valued = set()  # the attributes some word has a value of

    word_count = 0
    current_sentence = None

    # Files are read in parallel, then combined in order: vocabulary IDs are assigned in order of first
    # occurrence across all files, and a sentence continuing from one file to the next stays a single sentence.
    raw_words_files = [
        raw_words.path
        for raw_words in sorted(
            (e for e in os.scandir(f"{loader_obj.destination}/words_and_philo_ids") if e.name.endswith(".lz4")),
            key=lambda x: int(x.name.split(".")[0]),
        )
    ]
    jobs = [(path, word_attributes, skip) for path in raw_words_files]
    workers = max(1, getattr(loader_obj, "cores", 1) or 1)
    with process_pool(workers) if workers > 1 and len(jobs) > 1 else nullcontext() as pool:
        if pool is not None:
            file_results = pool.map(collocation_file_arrays, jobs, chunksize=max(1, len(jobs) // (workers * 16)))
        else:
            file_results = map(collocation_file_arrays, jobs)
        with tqdm(
            total=getattr(loader_obj, "word_count", None), leave=False, desc="Building collocation arrays"
        ) as pbar:
            for file_result in file_results:
                (
                    file_word_count,
                    file_token_ids,
                    file_vocab,
                    sent_starts,
                    file_sent_keys,
                    first_sentence,
                    last_sentence,
                    file_attrs,
                    file_valued,
                ) = file_result
                if file_word_count == 0:
                    continue
                valued.update(file_valued)
                sent_starts = np.frombuffer(sent_starts, dtype=np.uint64)
                file_sent_keys = np.frombuffer(file_sent_keys, dtype=np.uint32)
                if first_sentence == current_sentence:  # continues the last sentence of the previous file
                    sent_starts = sent_starts[1:]
                    file_sent_keys = file_sent_keys[6:]
                elif current_sentence is None:  # first sentence of all: its offset (0) is already stored
                    sent_starts = sent_starts[1:]
                sent_offsets.append(sent_starts + np.uint64(word_count))
                sent_keys_flat.append(file_sent_keys)
                current_sentence = last_sentence

                token_ids.append(to_global_ids(file_token_ids, file_vocab, vocab))
                for attr_name in file_attrs.keys() - attr_ids.keys():  # first found in this file: none before has it
                    attr_vocabs[attr_name] = {missing_value(attr_name): 0} if word_count else {}
                    attr_ids[attr_name] = [np.zeros(word_count, dtype=np.uint32)]
                for attr_name, file_attr_ids in attr_ids.items():
                    if attr_name in file_attrs:
                        local_ids, local_vocab = file_attrs[attr_name]
                    else:  # (no word of this file has it)
                        local_ids, local_vocab = bytes(4 * file_word_count), [missing_value(attr_name)]
                    file_attr_ids.append(to_global_ids(local_ids, local_vocab, attr_vocabs[attr_name]))

                word_count += file_word_count
                pbar.update(file_word_count)

    # Final sentence offset
    sent_offsets.append(np.array([word_count], dtype=np.uint64))

    if skip is not None:  # the attributes found: those with a value, if they aren't a lemma alone
        word_attributes = sorted(set(word_attributes) | (valued if valued - {"lemma"} else set()))
        for attr_name in set(attr_ids) - set(word_attributes):
            del attr_ids[attr_name], attr_vocabs[attr_name]

    token_ids = np.concatenate(token_ids).astype(np.uint32) if token_ids else np.empty(0, dtype=np.uint32)
    sent_keys_flat = np.concatenate(sent_keys_flat) if sent_keys_flat else np.empty(0, dtype=np.uint32)
    sent_offsets = np.concatenate(sent_offsets)
    for attr_name in attr_ids:
        if attr_ids[attr_name]:
            attr_ids[attr_name] = np.concatenate(attr_ids[attr_name]).astype(np.uint32)
        else:
            attr_ids[attr_name] = np.empty(0, dtype=np.uint32)

    # Convert to numpy arrays
    token_ids_arr = np.frombuffer(token_ids, dtype=np.uint32).copy()
    sent_offsets_arr = np.frombuffer(sent_offsets, dtype=np.uint64).copy()
    n_sents = len(sent_offsets_arr) - 1
    sent_keys_arr = np.frombuffer(sent_keys_flat, dtype=np.uint32).reshape(n_sents, 6)

    # Sort sentences by key (required for searchsorted at query time)
    sent_keys_be = sent_keys_arr.astype(">u4")
    print(f"{time.ctime()}: Sorting {n_sents:,} sentences by key...")
    sort_order = np.lexsort(sent_keys_arr.T[::-1])
    is_sorted = np.array_equal(sort_order, np.arange(n_sents, dtype=sort_order.dtype))

    if not is_sorted:
        sent_keys_be = sent_keys_be[sort_order]

        # Reorder token_ids and attribute arrays by sentence order
        old_offsets = sent_offsets_arr
        new_lengths = np.diff(old_offsets)[sort_order]
        new_sent_offsets = np.empty(n_sents + 1, dtype=np.uint64)
        new_sent_offsets[0] = 0
        np.cumsum(new_lengths, out=new_sent_offsets[1:])

        new_token_ids = np.empty(word_count, dtype=np.uint32)
        new_attr_arrays = {name: np.empty(word_count, dtype=np.uint32) for name in attr_ids}
        attr_np = {name: np.frombuffer(attr_ids[name], dtype=np.uint32) for name in attr_ids}

        for i, old_idx in enumerate(sort_order):
            old_s = old_offsets[old_idx]
            old_e = old_offsets[old_idx + 1]
            new_s = new_sent_offsets[i]
            n = old_e - old_s
            new_token_ids[new_s : new_s + n] = token_ids_arr[old_s:old_e]
            for name in new_attr_arrays:
                new_attr_arrays[name][new_s : new_s + n] = attr_np[name][old_s:old_e]

        token_ids_arr = new_token_ids
        sent_offsets_arr = new_sent_offsets
        for name in new_attr_arrays:
            attr_ids[name] = new_attr_arrays[name]
    else:
        # Convert attribute arrays to numpy
        for name in attr_ids:
            attr_ids[name] = np.frombuffer(attr_ids[name], dtype=np.uint32).copy()

    # Build reverse vocab: token_id -> string
    vocab_reverse = np.empty(len(vocab), dtype=object)
    for token, idx in vocab.items():
        vocab_reverse[idx] = token

    # Save all arrays
    os.makedirs(db_destination, exist_ok=True)
    print(f"{time.ctime()}: Saving collocation arrays ({n_sents:,} sentences, {word_count:,} words, {len(vocab):,} unique tokens)...")
    np.save(os.path.join(db_destination, "token_ids.npy"), token_ids_arr)
    np.save(os.path.join(db_destination, "sent_offsets.npy"), sent_offsets_arr)
    np.save(os.path.join(db_destination, "sent_keys_be.npy"), sent_keys_be)
    # Also save native byte-order keys for numba parallel searchsorted
    sent_keys_native = sent_keys_be.byteswap().view(np.uint32).reshape(-1, 6)
    np.save(os.path.join(db_destination, "sent_keys_native.npy"), sent_keys_native)
    # Save keys as S24 byte strings for fast numpy searchsorted (avoids runtime copy)
    np.save(os.path.join(db_destination, "sent_keys_s24.npy"), sent_keys_be.view("S24").ravel())
    np.save(os.path.join(db_destination, "vocab.npy"), vocab_reverse)

    # Save vocab hashes (deterministic md5-based) for fast numba filter scanning
    vocab_hashes = np.empty(len(vocab), dtype=np.uint64)
    for token, idx in vocab.items():
        vocab_hashes[idx] = _struct.unpack("<Q", hashlib.md5(token.encode("utf-8")).digest()[:8])[0]
    np.save(os.path.join(db_destination, "vocab_hashes.npy"), vocab_hashes)

    # Save vocab as flat bytes + offsets for lazy string decoding at query time
    encoded = [vocab_reverse[i].encode("utf-8") for i in range(len(vocab_reverse))]
    vocab_byte_offsets = np.empty(len(vocab_reverse) + 1, dtype=np.uint64)
    vocab_byte_offsets[0] = 0
    for i, b in enumerate(encoded):
        vocab_byte_offsets[i + 1] = vocab_byte_offsets[i] + len(b)
    total_bytes = int(vocab_byte_offsets[-1])
    vocab_data = bytearray(total_bytes)
    pos = 0
    for b in encoded:
        vocab_data[pos : pos + len(b)] = b
        pos += len(b)
    np.save(os.path.join(db_destination, "vocab_offsets.npy"), vocab_byte_offsets)
    with open(os.path.join(db_destination, "vocab_strings.bin"), "wb") as f:
        f.write(vocab_data)

    # Save precomputed has-number flag per vocab entry (replaces per-word regex at query time)
    _NUMBER = re.compile(r"\d")
    vocab_has_number = np.array(
        [bool(_NUMBER.search(vocab_reverse[i])) for i in range(len(vocab_reverse))],
        dtype=np.bool_,
    )
    np.save(os.path.join(db_destination, "vocab_has_number.npy"), vocab_has_number)

    # Save alphabetical sort rank per vocab entry (for fast numpy KWIC sorting)
    np.save(os.path.join(db_destination, "vocab_sort_rank.npy"), vocab_sort_ranks(vocab_reverse))

    # Save pre-unidecoded vocab strings (replaces per-word unidecode() at query time)
    if getattr(loader_obj, "ascii_conversion", True):
        ascii_encoded = [unidecode(vocab_reverse[i]).encode("utf-8") for i in range(len(vocab_reverse))]
        ascii_offsets = np.empty(len(vocab_reverse) + 1, dtype=np.uint64)
        ascii_offsets[0] = 0
        for i, b in enumerate(ascii_encoded):
            ascii_offsets[i + 1] = ascii_offsets[i] + len(b)
        ascii_flat = bytearray(int(ascii_offsets[-1]))
        p = 0
        for b in ascii_encoded:
            ascii_flat[p : p + len(b)] = b
            p += len(b)
        np.save(os.path.join(db_destination, "vocab_ascii_offsets.npy"), ascii_offsets)
        with open(os.path.join(db_destination, "vocab_ascii_strings.bin"), "wb") as f:
            f.write(ascii_flat)

        # Also the sort rank of words regardless of accents, as ascii_conversion searches them
        np.save(
            os.path.join(db_destination, "vocab_sort_rank_ascii.npy"), vocab_sort_ranks(vocab_reverse, accents=False)
        )

    # Save per-attribute arrays
    for attr_name in word_attributes:
        attr_arr = attr_ids[attr_name] if isinstance(attr_ids[attr_name], np.ndarray) else np.frombuffer(attr_ids[attr_name], dtype=np.uint32).copy()
        np.save(os.path.join(db_destination, f"attr_{attr_name}_ids.npy"), attr_arr)
        attr_vocab_reverse = np.empty(len(attr_vocabs[attr_name]), dtype=object)
        for val, idx in attr_vocabs[attr_name].items():
            attr_vocab_reverse[idx] = val
        np.save(os.path.join(db_destination, f"attr_{attr_name}_vocab.npy"), attr_vocab_reverse)

        # For lemma: save hash + flat-string files for numba fast path
        if attr_name == "lemma":
            attr_hashes = np.empty(len(attr_vocabs[attr_name]), dtype=np.uint64)
            for val, idx in attr_vocabs[attr_name].items():
                attr_hashes[idx] = _struct.unpack("<Q", hashlib.md5(val.encode("utf-8")).digest()[:8])[0]
            np.save(os.path.join(db_destination, "attr_lemma_vocab_hashes.npy"), attr_hashes)

            attr_encoded = [attr_vocab_reverse[i].encode("utf-8") for i in range(len(attr_vocab_reverse))]
            attr_offsets = np.empty(len(attr_vocab_reverse) + 1, dtype=np.uint64)
            attr_offsets[0] = 0
            for i, b in enumerate(attr_encoded):
                attr_offsets[i + 1] = attr_offsets[i] + len(b)
            attr_flat = bytearray(int(attr_offsets[-1]))
            p = 0
            for b in attr_encoded:
                attr_flat[p : p + len(b)] = b
                p += len(b)
            np.save(os.path.join(db_destination, "attr_lemma_vocab_offsets.npy"), attr_offsets)
            with open(os.path.join(db_destination, "attr_lemma_vocab_strings.bin"), "wb") as f:
                f.write(attr_flat)
    return word_attributes


# What the corpus counts are counted from, for words and for lemmas: the id of each running word, the offsets of the
# vocabulary (its size), and the name the counts are saved under
_COUNTED = {
    False: ("token_ids.npy", "vocab_offsets.npy", "word"),
    True: ("attr_lemma_ids.npy", "attr_lemma_vocab_offsets.npy", "lemma"),
}


@numba.njit(nogil=True)
def _sentence_df_kernel(count_ids, sent_offsets, n_vocab):
    """The number of sentences each id is in, in one pass over the ids: those seen in a sentence are reset after it."""
    df = np.zeros(n_vocab, dtype=np.int64)
    seen = np.zeros(n_vocab, dtype=np.bool_)
    for si in range(len(sent_offsets) - 1):
        start = sent_offsets[si]
        end = sent_offsets[si + 1]
        for k in range(start, end):
            tid = count_ids[k]
            if not seen[tid]:
                seen[tid] = True
                df[tid] += 1
        for k in range(start, end):
            seen[count_ids[k]] = False
    return df


@numba.njit(nogil=True)
def _count_tokens(count_ids, n_vocab):
    """The number of times each id occurs."""
    counts = np.zeros(n_vocab, dtype=np.int64)
    for i in range(len(count_ids)):
        counts[count_ids[i]] += 1
    return counts


def write_corpus_counts(colloc_dir):
    """Write the corpus-wide counts of the words (and of the lemmas, if the database has them) next to the collocation
    arrays they are counted from: the number of sentences each is in (sentence_df_*.npy) and of times it occurs
    (token_counts_*.npy), which the collocation report's frequency filter and the word senses weigh words by
    (collocation._load_sentence_df, collocation._load_token_counts). philologic.utils.write_corpus_counts writes them
    for databases loaded before. Returns the names of the files written."""
    sent_offsets = np.load(os.path.join(colloc_dir, "sent_offsets.npy"), mmap_mode="r")
    written = []
    for count_lemmas in (False, True):
        ids_file, voff_file, kind = _COUNTED[count_lemmas]
        if not os.path.exists(os.path.join(colloc_dir, ids_file)):  # a database without lemmas
            continue
        count_ids = np.load(os.path.join(colloc_dir, ids_file), mmap_mode="r")
        n_vocab = len(np.load(os.path.join(colloc_dir, voff_file), mmap_mode="r")) - 1
        for name, counts in (
            (f"sentence_df_{kind}.npy", _sentence_df_kernel(count_ids, sent_offsets, n_vocab)),
            (f"token_counts_{kind}.npy", _count_tokens(count_ids, n_vocab)),
        ):
            path = os.path.join(colloc_dir, name)
            tmp = f"{path}.{os.getpid()}.tmp"  # written whole, then put in place: no worker reads half of it
            try:
                with open(tmp, "wb") as f:
                    np.save(f, counts)
                os.replace(tmp, path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            written.append(name)
    return written


# The co-occurrence table (write_cooccurrence): for each pair of words (or lemmas) of a sentence, the number of the
# corpus's sentences with both, each word once a sentence, as the word senses count the query's sentences. A pair is in
# one row only, that of the word in fewer sentences (of two in as many, the one later in the vocabulary): a row then
# holds the words more common than its own, so that the rows of common words, which are in sentences with almost every
# word, are short. Rows are in CSR: for each word, from indptr[word] to indptr[word + 1], its partners (ascending) and
# the number of sentences with both.
COOCCURRENCE_PARTS = ("indptr", "partners", "counts")


def cooccurrence_paths(colloc_dir, kind):
    """The files of the co-occurrence table of words (kind "word") or lemmas ("lemma")."""
    return {part: os.path.join(colloc_dir, f"cooccurrence_{kind}_{part}.npy") for part in COOCCURRENCE_PARTS}


@numba.njit(nogil=True)
def _distinct_counts(count_ids, sent_offsets, lo, hi, n_vocab, distinct):
    """The number of distinct ids of each sentence lo..hi (distinct[s])."""
    seen = np.zeros(n_vocab, dtype=np.bool_)
    for s in range(lo, hi):
        m = 0
        for k in range(sent_offsets[s], sent_offsets[s + 1]):
            tid = count_ids[k]
            if not seen[tid]:
                seen[tid] = True
                m += 1
        for k in range(sent_offsets[s], sent_offsets[s + 1]):
            seen[count_ids[k]] = False
        distinct[s] = m


@numba.njit(nogil=True)
def _distinct_ranks(count_ids, sent_offsets, rank, lo, hi, n_vocab, d_offsets, ranks):
    """The ranks of the distinct ids of each sentence lo..hi, ascending, from d_offsets[s] in ranks."""
    seen = np.zeros(n_vocab, dtype=np.bool_)
    for s in range(lo, hi):
        e = d_offsets[s]
        for k in range(sent_offsets[s], sent_offsets[s + 1]):
            tid = count_ids[k]
            if not seen[tid]:
                seen[tid] = True
                ranks[e] = rank[tid]
                e += 1
        for k in range(sent_offsets[s], sent_offsets[s + 1]):
            seen[count_ids[k]] = False
        ranks[d_offsets[s] : e].sort()


@numba.njit(nogil=True)
def _sentences_of(ranks, d_offsets, r_lo, r_hi, entries, sentence, work):
    """For each rank r_lo..r_hi, the sentences it is in (from entries[r] in sentence); work[r], the sum of its places
    among their ranks (the more common words there), the counts its row adds up. Returns whether each got as many as
    entries allows it (its number of sentences)."""
    cursor = entries[r_lo:r_hi].copy()
    for s in range(len(d_offsets) - 1):
        start = d_offsets[s]
        for k in range(start, d_offsets[s + 1]):
            r = ranks[k]
            if r >= r_hi:
                break
            if r >= r_lo:
                c = cursor[r - r_lo]
                if c >= entries[r + 1]:
                    return False
                sentence[c] = s
                cursor[r - r_lo] = c + 1
                work[r] += k - start
    for r in range(r_lo, r_hi):
        if cursor[r - r_lo] != entries[r + 1]:
            return False
    return True


@numba.njit(nogil=True)
def _pair_rows(a_lo, a_hi, rank, order, entries, sentence, ranks, d_offsets, count, touched):
    """The rows of the ids a_lo..a_hi: for each, its partners (the more common words of its sentences: those of lower
    rank) by id, ascending, and the number of sentences with both. count (zeros, left so) and touched are as long as
    the vocabulary. Returns the number of partners of each row, the partners and the counts."""
    lengths = np.zeros(a_hi - a_lo, dtype=np.int64)
    capacity = 1024
    partners = np.empty(capacity, dtype=np.uint32)
    counts = np.empty(capacity, dtype=np.uint32)
    e = 0
    for a in range(a_lo, a_hi):
        r = rank[a]
        t = 0
        for x in range(entries[r], entries[r + 1]):
            start = d_offsets[sentence[x]]
            place = np.searchsorted(ranks[start : d_offsets[sentence[x] + 1]], r)  # the words more common there
            for k in range(start, start + place):
                b = ranks[k]
                if count[b] == 0:
                    touched[t] = b
                    t += 1
                count[b] += 1
        if e + t > capacity:
            while e + t > capacity:
                capacity *= 2
            grown = np.empty(capacity, dtype=np.uint32)
            grown[:e] = partners[:e]
            partners = grown
            grown = np.empty(capacity, dtype=np.uint32)
            grown[:e] = counts[:e]
            counts = grown
        ids = np.empty(t, dtype=np.uint32)
        for i in range(t):
            ids[i] = order[touched[i]]
        ids.sort()
        for i in range(t):
            b = rank[ids[i]]
            partners[e + i] = ids[i]
            counts[e + i] = count[b]
            count[b] = 0
        e += t
        lengths[a - a_lo] = t
    return lengths, partners[:e].copy(), counts[:e].copy()


class _ArrayFile:
    """A one-dimensional .npy file written a part after the other, put in place whole when done (tmp + os.replace:
    no worker reads half of it)."""

    def __init__(self, path, dtype):
        self.path, self.dtype, self.length = path, np.dtype(dtype), 0
        self.tmp = f"{path}.{os.getpid()}.tmp"
        self.file = open(self.tmp, "wb")
        self.file.write(self._header(0))  # written again with its length once known

    def _header(self, length):
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(
            header, {"descr": np.lib.format.dtype_to_descr(self.dtype), "fortran_order": False, "shape": (length,)}
        )
        return header.getvalue()

    def write(self, array):
        self.file.write(np.ascontiguousarray(array, dtype=self.dtype).data)
        self.length += len(array)

    def finish(self):
        header = self._header(self.length)
        if len(header) != len(self._header(0)):  # numpy pads headers to room for any length
            raise RuntimeError(f"The header of {self.path} would not fit before its data")
        self.file.seek(0)
        self.file.write(header)
        self.file.close()
        os.replace(self.tmp, self.path)

    def discard(self):
        self.file.close()
        if os.path.exists(self.tmp):
            os.unlink(self.tmp)


def _even_cuts(cumulative, parts):
    """Places in an array of running totals, from 0 to its last, cutting it into at most parts of about as much."""
    cuts = np.searchsorted(cumulative, np.linspace(0, cumulative[-1], parts + 1)[1:-1])
    return np.unique(np.concatenate([[0], cuts, [len(cumulative) - 1]]))


def write_cooccurrence_table(colloc_dir, count_lemmas, workers=1):
    """Write the co-occurrence table of the words (count_lemmas False) or lemmas next to the collocation arrays it is
    counted from, in workers threads; its memory, in bytes, is about 8 for each word of each sentence (each once) and
    the rows' counts as they are written. Returns the names of its files."""
    ids_file, _, kind = _COUNTED[count_lemmas]
    sent_offsets = np.load(os.path.join(colloc_dir, "sent_offsets.npy"), mmap_mode="r")
    df = np.load(os.path.join(colloc_dir, f"sentence_df_{kind}.npy"))
    n_vocab, n_sentences = len(df), len(sent_offsets) - 1
    if max(n_vocab, n_sentences) >= 2**32:
        raise ValueError(f"Too many words or sentences for the co-occurrence table in {colloc_dir}")
    # Ranks: the word in most sentences first, of two in as many the one earlier in the vocabulary
    order = np.lexsort((np.arange(n_vocab), -df.astype(np.int64))).astype(np.uint32)
    rank = np.empty(n_vocab, dtype=np.uint32)
    rank[order] = np.arange(n_vocab, dtype=np.uint32)
    paths = cooccurrence_paths(colloc_dir, kind)
    with thread_pool(workers) as pool:
        # The distinct words of each sentence, as ranks, ascending: the more common words before each
        count_ids = np.load(os.path.join(colloc_dir, ids_file), mmap_mode="r")
        cuts = _even_cuts(np.asarray(sent_offsets), workers)
        distinct = np.zeros(n_sentences, dtype=np.int64)
        for done in [
            pool.submit(_distinct_counts, count_ids, sent_offsets, lo, hi, n_vocab, distinct)
            for lo, hi in zip(cuts, cuts[1:])
        ]:
            done.result()
        d_offsets = np.zeros(n_sentences + 1, dtype=np.int64)
        np.cumsum(distinct, out=d_offsets[1:])
        del distinct
        ranks = np.empty(d_offsets[-1], dtype=np.uint32)
        for done in [
            pool.submit(_distinct_ranks, count_ids, sent_offsets, rank, lo, hi, n_vocab, d_offsets, ranks)
            for lo, hi in zip(cuts, cuts[1:])
        ]:
            done.result()
        del count_ids
        # The sentences of each word (by rank), and its place in each
        entries = np.zeros(n_vocab + 1, dtype=np.int64)
        np.cumsum(df[order], out=entries[1:])
        if entries[-1] != len(ranks):
            raise RuntimeError(f"The sentence counts in {colloc_dir} are not those of its words: write them again")
        sentence = np.empty(len(ranks), dtype=np.uint32)
        work = np.zeros(n_vocab, dtype=np.int64)
        cuts = _even_cuts(entries, workers)
        found = [
            pool.submit(_sentences_of, ranks, d_offsets, lo, hi, entries, sentence, work)
            for lo, hi in zip(cuts, cuts[1:])
        ]
        if not all(done.result() for done in found):
            raise RuntimeError(f"The sentence counts in {colloc_dir} are not those of its words: write them again")
        # The rows, by id, in parts of about as many counts, written in order as they are done: as many parts as keep
        # each worker busy to the end and few rows in memory
        steps = np.zeros(n_vocab + 1, dtype=np.int64)
        np.cumsum(work[rank] + 1, out=steps[1:])
        del work
        cuts = _even_cuts(steps, 16 * workers)
        buffers = queue.SimpleQueue()
        for _ in range(workers):
            buffers.put((np.zeros(n_vocab, dtype=np.uint32), np.empty(n_vocab, dtype=np.uint32)))

        def rows(lo, hi):
            count, touched = buffers.get()
            try:
                return _pair_rows(lo, hi, rank, order, entries, sentence, ranks, d_offsets, count, touched)
            finally:
                buffers.put((count, touched))

        files = {part: _ArrayFile(paths[part], np.uint32) for part in ("partners", "counts")}
        try:
            lengths = np.zeros(n_vocab, dtype=np.int64)
            parts = list(zip(cuts, cuts[1:]))
            pending = deque()
            while parts or pending:
                while parts and len(pending) < 2 * workers:  # those done wait for the earlier ones in memory
                    lo, hi = parts.pop(0)
                    pending.append((lo, pool.submit(rows, lo, hi)))
                lo, done = pending.popleft()
                row_lengths, partners, counts = done.result()
                del done
                lengths[lo : lo + len(row_lengths)] = row_lengths
                files["partners"].write(partners)
                files["counts"].write(counts)
            for part in ("partners", "counts"):
                files[part].finish()
        finally:
            for part in ("partners", "counts"):
                files[part].discard()
    indptr = np.zeros(n_vocab + 1, dtype=np.int64)
    np.cumsum(lengths, out=indptr[1:])
    # What numba's first compilation keeps of the workers' calls (the tracebacks of the types it tries, holding their
    # arguments) is freed, so that the next table does not count its words while this one's are still in memory
    gc.collect()
    tmp = f"{paths['indptr']}.{os.getpid()}.tmp"  # last: the table's files are then all there, of the same length
    try:
        with open(tmp, "wb") as f:
            np.save(f, indptr)
        os.replace(tmp, paths["indptr"])
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return [os.path.basename(paths[part]) for part in COOCCURRENCE_PARTS]


def write_cooccurrence(colloc_dir, workers=1):
    """Write the co-occurrence tables of the words (and of the lemmas, if the database has them) next to the
    collocation arrays and corpus counts (write_corpus_counts) they are made from: the word senses take the corpus's
    profiles of the query's collocates from them (word_senses.corpus_cooccurrence). philologic.utils.write_cooccurrence
    writes them for databases loaded before. Returns the names of the files written."""
    written = []
    for count_lemmas in (False, True):
        if os.path.exists(os.path.join(colloc_dir, _COUNTED[count_lemmas][0])):  # not for a database without lemmas
            written.extend(write_cooccurrence_table(colloc_dir, count_lemmas, workers))
    return written


def write_word_frequency_table(words_file, output_path):
    """Write the number of lines of each run of lines of the same word in a sorted words file, most frequent first"""
    run_shell(
        f"cut -f 2 <(lz4cat {words_file}) | uniq -c | LANG=C sort -S 25% -rn -k 1,1> {output_path}",
        description="Generating word frequencies",
    )


def write_word_frequency_table_from_runs(runs, output_path):
    """Write the table of write_word_frequency_table from the (word, lines) of the runs of lines of the same word:
    same lines as uniq -c, in the same order as sort -rn -k 1,1 (whose last resort comparison of whole lines, in
    reverse, orders words with the same count)."""
    table = sorted(((count, b"%7d %s" % (count, word)) for word, count in runs), reverse=True)
    with open(output_path, "wb") as output:
        output.write(b"".join(line + b"\n" for _, line in table))


def word_frequencies(loader_obj):
    """Generate word frequencies"""
    print("%s: Generating word frequencies..." % time.ctime())
    # Generate frequency table, unless it was written while building the index, from the same words file
    words_file, table = f"{loader_obj.workdir}/all_words_sorted.lz4", f"{loader_obj.workdir}/all_frequencies"
    precomputed_files = getattr(loader_obj, "precomputed_files", {})
    precomputed_table = precomputed_files.get(frequency_file_key(write_word_frequency_table, (words_file, table)))
    if precomputed_table is not None and os.path.exists(precomputed_table):
        os.replace(precomputed_table, table)
    else:
        write_word_frequency_table(words_file, table)
    frequencies = loader_obj.destination + "/frequencies"
    os.system("mkdir %s" % frequencies)
    with open(frequencies + "/word_frequencies", "w", encoding="utf8") as output, open(
        loader_obj.workdir + "/all_frequencies", encoding="utf8"
    ) as input:
        for line in input:
            count, word = tuple(line.split())
            print(word + "\t" + count, file=output)
    output.close()


def normalized_word_frequencies(loader_obj):
    """Generate normalized word frequencies"""
    print("%s: Generating normalized word frequencies..." % time.ctime())
    frequencies = loader_obj.destination + "/frequencies"
    with open(frequencies + "/normalized_word_frequencies", "w", encoding="utf8") as output, open(
        frequencies + "/word_frequencies", encoding="utf8"
    ) as input:
        for line in input:
            word, _ = line.split("\t")
            norm_word = word.lower()
            if loader_obj.ascii_conversion is True:
                norm_word = unidecode(norm_word)
            norm_word = "".join(norm_word)
            print(norm_word + "\t" + word, file=output)
    output.close()


def build_norm_word_lmdb(loader_obj):
    """Build LMDB index from normalized_word_frequencies for fast query expansion.

    Maps each normalized form (key) to a NUL-delimited list of original word
    forms (value).
    """
    freq_file = loader_obj.destination + "/frequencies/normalized_word_frequencies"
    lmdb_path = freq_file + ".lmdb"
    tmp_path   = freq_file + ".lmdb.tmp"

    print("%s: Building norm_word LMDB index..." % time.ctime(), flush=True)

    mapping = defaultdict(list)
    with open(freq_file, "rb") as f:
        for line in f:
            tab = line.find(b"\t")
            if tab < 0:
                continue
            norm = line[:tab]
            orig = line[tab + 1:].rstrip(b"\n")
            if norm:
                mapping[norm].append(orig)

    # Write to a temp LMDB (large map_size for writemap), then compact-copy to
    # the final location so disk usage reflects actual data size, not map_size.
    tmp_env = lmdb.open(tmp_path, map_size=2 * 1024 * 1024 * 1024 * 1024,  # 2TB limit: sparse with writemap
                        writemap=True, sync=False, metasync=False)
    with tmp_env.begin(write=True) as txn:
        for norm, originals in mapping.items():
            txn.put(norm, b"\x00".join(originals))
    tmp_env.sync(True)

    os.makedirs(lmdb_path, exist_ok=True)
    tmp_env.copy(lmdb_path, compact=True)
    tmp_env.close()
    os.system(f"rm -rf {tmp_path}")
    print("%s: norm_word LMDB index built (%d keys)." % (time.ctime(), len(mapping)), flush=True)


def build_unaccented_words_lmdb(loader_obj):
    """With ascii_conversion, write the index of the words that have a letter of another script than Latin by their
    letters without diacritics, which searches of such words read (frequencies/unaccented_words.lmdb, see
    term_expansion.build_unaccented_words), from the norm_word LMDB index: after build_norm_word_lmdb."""
    from philologic.runtime import term_expansion

    if loader_obj.ascii_conversion is not True:
        return
    if term_expansion.icu is None:
        print("%s: No unaccented words index: it needs PyICU." % time.ctime(), flush=True)
        return
    print("%s: Building unaccented words LMDB index..." % time.ctime(), flush=True)
    # (case-folded as searches fold them: with the lowercase_index of db.locals, which loads leave at its default)
    lowercase = DB_LOCALS_DEFAULTS["lowercase_index"]["value"]
    count = term_expansion.build_unaccented_words(loader_obj.destination, lowercase)
    print("%s: Unaccented words LMDB index built (%d keys)." % (time.ctime(), count), flush=True)


def lemma_and_attribute_frequencies(loader_obj):
    """Write the lemmas / word_attributes / lemma_word_attributes flat files.

    These are the inputs consumed by build_word_forms_lmdb, so this must run
    before it in the post-filter list (mirroring word_frequencies ->
    normalized_word_frequencies -> build_norm_word_lmdb).
    """
    frequencies = loader_obj.destination + "/frequencies"
    jobs = []

    # Write lemmas to frequency file
    if loader_obj.lemma_count > 0:
        print("%s: Writing lemmas to frequency file..." % time.ctime(), flush=True)
        jobs.append((write_lemma_frequencies, (f"{loader_obj.workdir}/all_lemmas_sorted.lz4", f"{frequencies}/lemmas")))

    # Write word attributes to frequency file
    if loader_obj.has_attributes is True:
        print("%s: Writing word attributes to frequency file..." % time.ctime(), flush=True)
        jobs.append(
            (
                write_unique_word_attributes,
                (
                    f"{loader_obj.workdir}/all_words_sorted.lz4",
                    f"{frequencies}/word_attributes",
                    "",
                    loader_obj.attributes_to_skip,
                ),
            )
        )

    # Write word attributes to frequency file with lemma info
    if loader_obj.lemma_count > 0:
        print("%s: Writing lemma attributes to frequency file..." % time.ctime(), flush=True)
        jobs.append(
            (
                write_unique_word_attributes,
                (
                    f"{loader_obj.workdir}/all_lemmas_sorted.lz4",
                    f"{frequencies}/lemma_word_attributes",
                    "lemma:",
                    loader_obj.attributes_to_skip,
                ),
            )
        )

    # Files already written by the same function from the same input, while the index was built, are reused
    precomputed_files = getattr(loader_obj, "precomputed_files", {})
    remaining_jobs = []
    for function, args in jobs:
        precomputed_file = precomputed_files.get(frequency_file_key(function, args))
        if precomputed_file is not None and os.path.exists(precomputed_file):
            os.replace(precomputed_file, args[1])
        else:
            remaining_jobs.append((function, args))
    jobs = remaining_jobs

    # Each file is written from a single input file by its own process
    if jobs:
        with process_pool(len(jobs)) as pool:
            for job in [pool.submit(function, *args) for function, args in jobs]:
                job.result()


def frequency_file_key(function, args):
    """What determines the file written by a frequency file job (function, (input file, output path, other arguments)):
    the function, the input file (unchanged since) and the other arguments"""
    input_file, _, *other_args = args
    file_stat = os.stat(input_file)
    other_args = tuple(tuple(sorted(arg)) if isinstance(arg, (set, frozenset)) else arg for arg in other_args)
    return function.__name__, input_file, file_stat.st_size, file_stat.st_mtime_ns, other_args


def write_lemma_frequencies(sorted_file, output_path):
    """Write lemma:{lemma} for each lemma of a sorted lemmas file, most frequent first"""
    write_lemma_counts(count_lemma_runs(sorted_file), output_path)


def write_lemma_counts(lemma_count, output_path):
    """Write lemma:{lemma} for each lemma counted by count_lemma_runs, most frequent first. Counts of consecutive
    ranges of lemmas can be added up (Counter.update, in order) first: same order of first occurrence."""
    with open(output_path, "w", encoding="utf8") as freq_file:
        for lemma, _ in lemma_count.most_common():
            freq_file.write(f"lemma:{lemma.decode('utf-8')}\n")


def count_lemma_runs(sorted_file, byte_range=None):
    """Count the lines of each lemma of a sorted lemmas file (or of a byte range of whole lemmas of it)"""
    # Count runs of identical lemmas (the file is sorted), keyed by lemma bytes. Keys are inserted in order
    # of first occurrence, so most_common() orders ties as when counting line by line.
    lemma_count = Counter()
    with open_lz4_lines(sorted_file, byte_range) as input_file:
        current_lemma = None
        run_length = 0
        for line in input_file:
            _, lemma, _, _ = line.split(b"\t", 3)
            if lemma != current_lemma:
                if current_lemma is not None:
                    lemma_count[current_lemma] += run_length
                current_lemma = lemma
                run_length = 0
            run_length += 1
        if current_lemma is not None:
            lemma_count[current_lemma] += run_length
    return lemma_count


def write_unique_word_attributes(sorted_file, output_path, prefix, attributes_to_skip, byte_range=None):
    """Write each distinct {prefix}{word}:{attribute}:{value} string found in a sorted words or lemmas file (or in a
    byte range of whole words of it), in order of first occurrence. Empty values are left out, as from the index."""
    word_attributes = set()
    with open(output_path, "w", encoding="utf8") as freq_file:
        with open_lz4_lines(sorted_file, byte_range) as input_file:
            current_word = None
            for line in input_file:
                _, word, _, attributes = line.split(b"\t", 3)
                if word != current_word:
                    current_word = word
                    word_string = word.decode("utf-8")
                    # (attribute, string value) pairs already handled for this word: their stored string is known
                    seen_for_word = set()
                for attribute, attribute_value in loads(attributes).items():
                    if attribute in attributes_to_skip or attribute_value == "":
                        continue
                    if type(attribute_value) is str:
                        attribute_pair = (attribute, attribute_value)
                        if attribute_pair in seen_for_word:
                            continue
                        seen_for_word.add(attribute_pair)
                    stored_string = f"{prefix}{word_string}:{attribute}:{attribute_value}"
                    if stored_string not in word_attributes:
                        freq_file.write(f"{stored_string}\n")
                        word_attributes.add(stored_string)


def build_word_forms_lmdb(loader_obj):
    """Build key-only word_forms.lmdb from lemma/attr flat files.

    Combines lemmas, word_attributes, and lemma_word_attributes into a single
    sorted LMDB with empty values. Used by expand_query_not and expand_autocomplete
    for fast prefix/regex scanning without touching the large word index (hits.lmdb).
    Skipped if none of the flat files exist (plain word-only corpus).
    """
    import lmdb

    freq_dir = loader_obj.destination + "/frequencies"
    flat_files = ["lemmas", "word_attributes", "lemma_word_attributes"]
    present = [f for f in flat_files if os.path.exists(os.path.join(freq_dir, f))]
    if not present:
        return

    lmdb_path = freq_dir + "/word_forms.lmdb"
    tmp_path = lmdb_path + ".tmp"
    print("%s: Building word_forms LMDB index..." % time.ctime(), flush=True)

    count = 0
    tmp_env = lmdb.open(tmp_path, map_size=2 * 1024 * 1024 * 1024 * 1024,  # 2TB limit: sparse with writemap
                        writemap=True, sync=False, metasync=False)
    with tmp_env.begin(write=True) as txn:
        for fname in present:
            with open(os.path.join(freq_dir, fname), "rb") as f:
                for line in f:
                    key = line.rstrip(b"\n")
                    if key:
                        txn.put(key, b"")
                        count += 1
    tmp_env.sync(True)
    os.makedirs(lmdb_path, exist_ok=True)
    tmp_env.copy(lmdb_path, compact=True)
    tmp_env.close()
    os.system(f"rm -rf {tmp_path}")
    print("%s: word_forms LMDB index built (%d keys)." % (time.ctime(), count), flush=True)


def build_autocomplete_tables(loader_obj):
    """Build the tables of the most frequent words and lemmas of the prefixes most start with, which autocomplete
    suggests first. Reads normalized_word_frequencies and lemmas, so must run after they are written."""

    from philologic.runtime.term_expansion import build_autocomplete_tables as _build

    print("%s: Building autocomplete tables..." % time.ctime(), flush=True)
    n_prefixes = _build(loader_obj.destination)
    print("%s: Autocomplete tables built (%d prefixes)." % (time.ctime(), n_prefixes), flush=True)


def build_metadata_word_index(loader_obj):
    """Build inverted word index LMDB for metadata fields.

    Maps each word found in normalized metadata values back to original values.
    """

    from philologic.runtime.term_expansion import build_metadata_word_index as _build

    print("%s: Building metadata word index LMDB..." % time.ctime(), flush=True)
    n_keys = _build(loader_obj.destination)
    print("%s: Metadata word index built (%d keys)." % (time.ctime(), n_keys), flush=True)


def metadata_frequencies(loader_obj):
    """ "Generate metadata frequencies"""
    print("%s: Generating metadata frequencies..." % time.ctime())
    frequencies = loader_obj.destination + "/frequencies"
    conn = sqlite3.connect(loader_obj.destination + "/toms.db")
    cursor = conn.cursor()
    for field in loader_obj.metadata_fields:
        query = "select %s, count(*) from toms group by %s order by count(%s) desc" % (field, field, field)
        try:
            cursor.execute(query)
            with open(frequencies + "/%s_frequencies" % field, "w", encoding="utf8") as output:
                for result in cursor:
                    if result[0] is not None:
                        val = result[0]
                        try:
                            clean_val = val.replace("\n", " ").replace("\t", "")
                        except AttributeError:  # type is not a string
                            clean_val = f"{val}"
                        print(clean_val + "\t" + str(result[1]), file=output)
        except sqlite3.OperationalError:
            loader_obj.metadata_fields_not_found.append(field)
            if os.path.exists(f"{frequencies}/{field}_frequencies"):
                os.remove(f"{frequencies}/{field}_frequencies")
    if loader_obj.metadata_fields_not_found and loader_obj.debug is True:
        print(
            f"""The following fields were not found in the input corpus {", ".join(loader_obj.metadata_fields_not_found)}"""
        )
    conn.close()
    return loader_obj.metadata_fields_not_found


def normalized_metadata_frequencies(loader_obj):
    """Generate normalized metadata frequencies"""
    print("%s: Generating normalized metadata frequencies..." % time.ctime())
    frequencies = loader_obj.destination + "/frequencies"
    for field in loader_obj.metadata_fields:
        try:
            output = open(frequencies + "/normalized_" + field + "_frequencies", "w", encoding="utf8")
            for line in open(frequencies + "/" + field + "_frequencies", encoding="utf8"):
                word, _ = line.split("\t")
                norm_word = word.lower()
                if loader_obj.ascii_conversion is True:
                    norm_word = unidecode(norm_word)
                norm_word = "".join(norm_word)
                print(norm_word + "\t" + word, file=output)
            output.close()
        except:
            if os.path.exists(f"{frequencies}/normalized_{field}_frequencies"):
                os.remove(f"{frequencies}/normalized_{field}_frequencies")
            pass


def tfidf_text_sections(text, text_object_level_int):
    """Get the text sections of a words_and_philo_ids file, as #TOK#-separated words or lemmas"""
    text_path, token_type = text
    with lz4.frame.open(text_path) as input_file:
        words = []
        current_text_section = None
        text_sections = []
        for line in input_file:
            word_obj = loads(line.decode("utf8"))  # type: ignore
            if word_obj["philo_type"] == "word":
                text_section_id = list(map(int, word_obj["position"].split()[:text_object_level_int]))
                if text_section_id != current_text_section:
                    if current_text_section is not None:
                        text_sections.append("#TOK#".join(words))
                        words = []
                    current_text_section = text_section_id
                if token_type == "word":
                    words.append(word_obj["token"])
                elif token_type == "lemma":
                    try:
                        words.append(f'lemma_{word_obj["lemma"]}')
                    except KeyError:
                        continue
        if text_section_id:
            text_sections.append("#TOK#".join(words))
    return text_sections


def tfidf_philo_ids(text_path, text_object_level_int):
    """Get the philo_ids of the text sections of a words_and_philo_ids file"""
    with lz4.frame.open(text_path) as input_file:
        philo_ids = []
        current_text_section = None
        for line in input_file:
            word_obj = loads(line.decode("utf8"))
            if word_obj["philo_type"] == "word":
                text_section_id = " ".join(word_obj["position"].split()[:text_object_level_int])
                if text_section_id != current_text_section:
                    if current_text_section is not None:
                        philo_ids.append(current_text_section)
                    current_text_section = text_section_id
        philo_ids.append(current_text_section)
    return philo_ids


def tfidf_per_doc(loader_obj):
    """Get the TF-IDF vectors for each doc"""
    path = os.path.join(loader_obj.destination, "words_and_philo_ids")
    text_object_levels = {"doc": 1, "div1": 2, "div2": 3, "div3": 4, "para": 5}
    text_object_level_int = text_object_levels[loader_obj.default_object_level]

    # Both are in the order of paths, so that each text section's vector is stored under its own philo_id
    def get_text_sections(paths):
        total_texts = sum(1 for _ in os.scandir(path))
        with process_pool(loader_obj.cores) as pool:
            files = pool.map(partial(tfidf_text_sections, text_object_level_int=text_object_level_int), paths)
            with tqdm(total=total_texts, leave=False, desc="Gathering texts") as pbar:
                for text_sections in files:
                    for text_section in text_sections:
                        yield text_section
                    pbar.update()

    def get_text_philo_ids(paths):
        total_texts = sum(1 for _ in os.scandir(path))
        with process_pool(loader_obj.cores) as pool:
            files = pool.map(
                partial(tfidf_philo_ids, text_object_level_int=text_object_level_int), [p[0] for p in paths]
            )
            with tqdm(total=total_texts, leave=False, desc="Gathering philo_ids") as pbar:
                for philo_ids in files:
                    for philo_id in philo_ids:
                        yield philo_id
                    pbar.update()

    token_types = ["word"]
    if loader_obj.lemma_count > 0:
        token_types.append("lemma")

    os.mkdir(f"{loader_obj.destination}/tfidf")
    for token_type in token_types:
        print(f"{time.ctime()}: Computing IDF score of all {token_type}s in corpus...")
        paths = [(f.path, token_type) for f in os.scandir(path)]
        vectorizer = TfidfVectorizer(sublinear_tf=True, lowercase=False, token_pattern=r"[^#TOK#]+")
        dt_matrix = vectorizer.fit_transform(get_text_sections(paths))
        for philo_id, vector in zip(get_text_philo_ids(paths), dt_matrix):
            document_vector = pd.Series(vector.toarray().flatten(), index=vectorizer.get_feature_names_out())
            document_vector.to_pickle(f"{loader_obj.destination}/tfidf/{philo_id}_{token_type}_idf.pickle")


DefaultPostFilters = [
    word_frequencies,
    normalized_word_frequencies,
    build_norm_word_lmdb,
    build_unaccented_words_lmdb,
    lemma_and_attribute_frequencies,
    build_word_forms_lmdb,
    build_autocomplete_tables,
    metadata_frequencies,
    normalized_metadata_frequencies,
    build_metadata_word_index,
    # tfidf_per_doc,
]


def set_default_postfilters(postfilters=DefaultPostFilters):
    """Setting default post filters"""
    filters = []
    for postfilter in postfilters:
        filters.append(postfilter)
    return filters
