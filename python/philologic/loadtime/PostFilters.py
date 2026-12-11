#!/var/lib/philologic5/philologic_env/bin/python3


import array
import hashlib
import io
import multiprocessing
import os
import sqlite3
import struct as _struct
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext

import lmdb
import lz4.frame
import multiprocess as mp
import numba
import numpy as np
import pandas as pd
import regex as re
from orjson import loads
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm
from unidecode import unidecode

from philologic.Config import DB_LOCALS_DEFAULTS
from philologic.utils import count_lines


@contextmanager
def open_lz4_lines(path):
    """Open an lz4 compressed file to iterate over its lines: same lines as iterating over lz4.frame.open(path),
    but about twice as fast thanks to a larger read buffer."""
    with lz4.frame.open(path) as compressed_file:
        yield io.BufferedReader(compressed_file, buffer_size=1 << 20)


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


SQL_INSERT_BATCH = 10000  # rows inserted by make_sql_table at once, at most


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

        with tqdm(total=line_count, leave=False) as pbar:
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


def make_collocation_database(loader_obj, db_destination, skip=None):
    """Build flat columnar arrays for vectorized collocation computation.

    Creates numpy arrays storing token IDs, sentence offsets, and sentence keys
    that enable fully vectorized collocation counting at runtime, with those of the attributes of words of
    loader_obj.word_attributes, and with skip (a set), of the other attributes of the words not in skip some word has a
    value of, if they have some other than a lemma (as the loader has it, see Loader.build_inverted_index). Returns the
    attributes they have.
    """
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
    # Forked workers: unlike with a multiprocess Pool, one dying (killed for lack of memory) raises an error rather than
    # leaving the load waiting forever
    with (
        ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"))
        if workers > 1 and len(jobs) > 1
        else nullcontext()
    ) as pool:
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

    print(f"{time.ctime()}: Counting the sentences and occurrences of each word...")
    write_corpus_counts(db_destination)

    print(f"{time.ctime()}: Collocation database built successfully.")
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
    (token_counts_*.npy), which the collocation report's frequency filter weighs words by
    (collocation._load_sentence_df). philologic.utils.write_corpus_counts writes them for databases loaded before.
    Returns the names of the files written."""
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


def word_frequencies(loader_obj):
    """Generate word frequencies"""
    print("%s: Generating word frequencies..." % time.ctime())
    # Generate frequency table
    os.system(
        f'/bin/bash -c "cut -f 2 <(lz4cat {loader_obj.workdir}/all_words_sorted.lz4) | uniq -c | LANG=C sort -S 25% -rn -k 1,1> {loader_obj.workdir}/all_frequencies"'
    )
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
    tmp_env = lmdb.open(tmp_path, map_size=2 * 1024 * 1024 * 1024,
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

    # Write lemmas to frequency file
    if loader_obj.lemma_count > 0:
        print("%s: Writing lemmas to frequency file..." % time.ctime(), flush=True)
        lemma_count = Counter()
        with lz4.frame.open(f"{loader_obj.workdir}/all_lemmas_sorted.lz4") as input_file:
            for line in input_file:
                line = line.decode("utf-8")
                _, lemma, _, _ = line.split("\t", 3)
                lemma_count[f"lemma:{lemma}"] += 1
        with open(f"{frequencies}/lemmas", "w", encoding="utf8") as freq_file:
            for lemma, _ in lemma_count.most_common():
                print(lemma, file=freq_file)

    # Write word attributes to frequency file
    if loader_obj.has_attributes is True:
        print("%s: Writing word attributes to frequency file..." % time.ctime(), flush=True)
        word_attributes = set()
        with open(f"{frequencies}/word_attributes", "w", encoding="utf8") as freq_file:
            with lz4.frame.open(f"{loader_obj.workdir}/all_words_sorted.lz4") as input_file:
                for line in input_file:
                    line = line.decode("utf-8")
                    _, word, _, attributes = line.split("\t", 3)
                    for attribute, attribute_value in loads(attributes).items():
                        if attribute in loader_obj.attributes_to_skip:
                            continue
                        stored_string = f"{word}:{attribute}:{attribute_value}"
                        if stored_string not in word_attributes:
                            print(stored_string, file=freq_file)
                            word_attributes.add(stored_string)

    # Write word attributes to frequency file with lemma info
    if loader_obj.lemma_count > 0:
        print("%s: Writing lemma attributes to frequency file..." % time.ctime(), flush=True)
        word_attributes = set()
        with open(f"{frequencies}/lemma_word_attributes", "w", encoding="utf8") as freq_file:
            with lz4.frame.open(f"{loader_obj.workdir}/all_lemmas_sorted.lz4") as input_file:
                for line in input_file:
                    line = line.decode("utf-8")
                    _, lemma, _, attributes = line.split("\t", 3)
                    for attribute, attribute_value in loads(attributes).items():
                        if attribute in loader_obj.attributes_to_skip:
                            continue
                        stored_string = f"lemma:{lemma}:{attribute}:{attribute_value}"
                        if stored_string not in word_attributes:
                            print(stored_string, file=freq_file)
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
    tmp_env = lmdb.open(tmp_path, map_size=512 * 1024 * 1024,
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


def tfidf_per_doc(loader_obj):
    """Get the TF-IDF vectors for each doc"""
    path = os.path.join(loader_obj.destination, "words_and_philo_ids")
    text_object_levels = {"doc": 1, "div1": 2, "div2": 3, "div3": 4, "para": 5}
    text_object_level_int = text_object_levels[loader_obj.default_object_level]

    def get_text(text):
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

    def get_text_sections(paths):
        pool = mp.Pool(loader_obj.cores)
        total_texts = sum(1 for _ in os.scandir(path))
        with tqdm(total=total_texts, leave=False, desc="Gathering texts") as pbar:
            for text_sections in pool.imap_unordered(get_text, paths):
                for text_section in text_sections:
                    yield text_section
                pbar.update()
        pool.close()

    def get_philo_ids(text_path):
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

    def get_text_philo_ids(paths):
        pool = mp.Pool(loader_obj.cores)
        total_texts = sum(1 for _ in os.scandir(path))
        with tqdm(total=total_texts, leave=False, desc="Gathering philo_ids") as pbar:
            for philo_ids in pool.imap_unordered(get_philo_ids, [p[0] for p in paths]):
                for philo_id in philo_ids:
                    yield philo_id
                pbar.update()
        pool.close()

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
