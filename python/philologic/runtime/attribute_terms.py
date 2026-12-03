"""Terms of word properties alone: pos:ADJ, the adjectives; pos:ADJ:tag:JJS; pos:A.* (a value matched as a regex).

The collocation arrays have the properties of each word of the text, in text order (collocations/attr_<name>_ids.npy,
see word_properties): the word of position p (from 1) of the sentence of row r of the sentence table is word
sent_offsets[r] + p - 1. The hits of a term are made from them, the sentence table and each word's byte offset and
page (TOKEN_BYTES, PAGE_STARTS and PAGE_IDS, which utils/compact_index.py writes from the index): what the index has
of each word. They are made a part of the documents at a time (see TermScan), in the sentences a search can find
hits in, as the hits of a word of the index (see multi_word_search.AttributeForms).
"""

import os
import re

import numba
import numpy as np

from philologic.runtime.hits import (
    BYTE,
    CONVERTER,
    DIVISION,
    INDEX,
    M32,
    PAGE,
    PARA,
    ROW_COLUMNS,
    ROW_SHIFT,
    S32,
    SENT,
    SENTENCES,
    _mapped_npy,
    hits_of,
    keys_of,
    tables,
)
from philologic.runtime.word_properties import value_ids

TOKEN_BYTES = os.path.join("collocations", "token_bytes.npy")  # each word's byte offset (uint32)
PAGE_STARTS = os.path.join("collocations", "page_starts.npy")  # the first word of each run of words of a page (int64)
PAGE_IDS = os.path.join("collocations", "page_ids.npy")  # the page of each run (uint32)
SENT_OFFSETS = os.path.join("collocations", "sent_offsets.npy")  # each sentence's first word, then their number


def attribute_term(key, names):
    """The (name, value) pairs of a term of word properties alone (names: those of the database, see
    word_properties.property_names), None if key isn't one: a word's keys have one part more (aimer:pos:VERB)"""
    if key.count(":") % 2 == 0 or not names:
        return None
    parts = key.split(":")
    pairs = list(zip(parts[0::2], parts[1::2]))
    if all(name in names and value for name, value in pairs):
        return pairs
    return None


class MissingTokenTables(RuntimeError):
    """A database whose word properties can't be searched alone: its words' byte offsets and pages aren't written"""

    def __init__(self, db_path):
        super().__init__(
            f"{os.path.join(db_path, TOKEN_BYTES)} is missing: terms of word properties alone (pos:ADJ) need it; "
            f"write it with {CONVERTER} {os.path.dirname(os.path.normpath(db_path))}"
        )


def _value_mask(db_path, name, values):
    """Which values of property name (their ids, see word_properties.value_ids) are each of values: as it is, or as a
    regex it matches whole"""
    from philologic.runtime.term_expansion import _is_regex_pattern  # (it imports this module)

    ids = value_ids(db_path, name)
    mask = np.ones(max(ids.values(), default=-1) + 1, dtype=np.bool_)
    for value in values:
        if _is_regex_pattern(value):
            match = re.compile(value).fullmatch
            kept = [i for v, i in ids.items() if match(v)]
        else:
            kept = [ids[value]] if value in ids else []
        value_mask = np.zeros(len(mask), dtype=np.bool_)
        value_mask[kept] = True
        mask &= value_mask
    return mask


class TermScan:
    """The hits of terms of word properties (their (name, value) pairs, see attribute_term) in a database (its data
    directory): in the rows of the sentence table of ranges (see start), a part of whole documents at a time (see
    next)."""

    def __init__(self, db_path, terms, budget, largest):
        index = os.path.join(db_path, INDEX)
        if not os.path.exists(os.path.join(db_path, TOKEN_BYTES)):
            raise MissingTokenTables(db_path)
        self.starts, self.division_ids = tables(db_path)
        self.sentences = _mapped_npy(os.path.join(db_path, SENTENCES), index)
        self.n_rows = len(self.sentences)
        self.arrays = tuple(
            _mapped_npy(os.path.join(db_path, name), index)
            for name in (SENT_OFFSETS, TOKEN_BYTES, PAGE_STARTS, PAGE_IDS)
        )
        names = sorted({name for pairs in terms for name, _ in pairs})
        self.columns = tuple(
            _mapped_npy(os.path.join(db_path, "collocations", f"attr_{name}_ids.npy"), index) for name in names
        )
        # each term's masks of the values it has of each property it has (see _scan)
        masks, self.mask_starts = [], np.full((len(terms), len(names)), -1, dtype=np.int64)
        at = 0
        for t, pairs in enumerate(terms):
            for c, name in enumerate(names):
                values = [value for n, value in pairs if n == name]
                if values:
                    masks.append(_value_mask(db_path, name, values))
                    self.mask_starts[t, c] = at
                    at += len(masks[-1])
        self.masks = np.concatenate(masks) if masks else np.zeros(0, dtype=np.bool_)
        self.n_terms = len(terms)
        self.first_budget, self.largest = min(budget, largest), largest
        self.start(self.all_rows())

    def all_rows(self):
        return np.array([[0, self.n_rows]], dtype=np.int64)

    def start(self, ranges):
        """Go through the rows of ranges ((n, 2) int64: [first, end) row ranges, in order) from the first"""
        self.ranges = ranges
        self.k, self.row = 0, 0
        self.budget = self.first_budget
        self.end_key = None

    def next(self):
        """The hits of each term in the next documents of the ranges, until there are budget, twice as many as the
        time before up to largest, at least, or there are no more documents: (keys, fields) of each (see
        hits.encode), in text order; None if there were no documents left"""
        if self.k >= len(self.ranges):
            return None
        keys, fields, terms, self.k, self.row = _scan(
            self.ranges,
            self.k,
            self.row,
            self.budget,
            self.starts,
            self.division_ids,
            self.sentences,
            *self.arrays,
            self.columns,
            self.masks,
            self.mask_starts,
        )
        # (the documents gone through: those before the next one's)
        self.end_key = None if self.k >= len(self.ranges) else int(self.starts[self.next_doc()]) << int(ROW_SHIFT)
        self.budget = min(2 * self.budget, self.largest)
        if self.n_terms == 1:
            return [(keys, fields)]
        return [(keys[terms == t], fields[terms == t]) for t in range(self.n_terms)]

    def next_doc(self):
        """The document where the next part starts"""
        return int(np.searchsorted(self.starts, self.row, "right")) - 1

    def hits(self, parts):
        """The Hits of each term of parts (see next)"""
        return [hits_of(keys, fields) for keys, fields in parts]

    def rows(self, keys, fields):
        """The hitlist rows of hits (see next)"""
        return _rows(keys, fields, self.division_ids)

    def doc_rows(self, docs):
        """The rows of the documents docs (sorted ids): ranges (see start)"""
        docs = np.asarray(docs, dtype=np.int64)
        docs = docs[(docs >= 0) & (docs < len(self.starts) - 1)]
        ranges = np.stack([self.starts[docs], self.starts[docs + 1]], axis=1)
        return ranges[ranges[:, 1] > ranges[:, 0]]


def hit_rows(hits_list, starts, whole_docs):
    """The rows of the sentence table with hits of any of hits_list (Hits, counting those they skip), as ranges (see
    TermScan.start), or with whole_docs, all those of their documents"""
    keys = [keys_of(hits) for hits in hits_list]
    bounds = np.cumsum([0] + [len(k) for k in keys]).astype(np.int64)
    ranges = _row_ranges(keys[0] if len(keys) == 1 else np.concatenate(keys), bounds)
    if whole_docs and len(ranges):
        docs = np.unique(np.searchsorted(starts, ranges[:, 0], "right") - 1)
        return np.stack([starts[docs], starts[docs + 1]], axis=1).astype(np.int64)
    return ranges


@numba.jit(nopython=True, cache=True, nogil=True)
def _row_ranges(keys, bounds):
    """The rows of the keys of runs (from bounds[k] to bounds[k + 1], each in order) as ranges (see TermScan.start):
    the runs merged by the row of their next key, in a heap"""
    n_runs = len(bounds) - 1
    heap_rows = np.empty(n_runs, np.int64)
    heap_runs = np.empty(n_runs, np.int64)
    at = bounds[:n_runs].copy()
    size = 0
    for k in range(n_runs):  # (each pushed, sifted up)
        if at[k] < bounds[k + 1]:
            i = size
            heap_rows[i], heap_runs[i] = np.int64(keys[at[k]] >> ROW_SHIFT), k
            size += 1
            while i > 0 and heap_rows[(i - 1) >> 1] > heap_rows[i]:
                p = (i - 1) >> 1
                heap_rows[i], heap_rows[p] = heap_rows[p], heap_rows[i]
                heap_runs[i], heap_runs[p] = heap_runs[p], heap_runs[i]
                i = p
    out = np.empty((16, 2), np.int64)
    n = 0
    while size > 0:
        row, k = heap_rows[0], heap_runs[0]
        if n and row <= out[n - 1, 1]:
            if row == out[n - 1, 1]:
                out[n - 1, 1] = row + 1
        else:
            if n == len(out):
                more = np.empty((2 * n, 2), np.int64)
                more[:n] = out
                out = more
            out[n, 0], out[n, 1] = row, row + 1
            n += 1
        j = at[k]  # (past the run's keys of the row)
        while j < bounds[k + 1] and np.int64(keys[j] >> ROW_SHIFT) == row:
            j += 1
        at[k] = j
        if j < bounds[k + 1]:
            heap_rows[0] = np.int64(keys[j] >> ROW_SHIFT)
        else:
            size -= 1
            heap_rows[0], heap_runs[0] = heap_rows[size], heap_runs[size]
        i = 0  # (sifted down)
        while True:
            c = 2 * i + 1
            if c >= size:
                break
            if c + 1 < size and heap_rows[c + 1] < heap_rows[c]:
                c += 1
            if heap_rows[i] <= heap_rows[c]:
                break
            heap_rows[i], heap_rows[c] = heap_rows[c], heap_rows[i]
            heap_runs[i], heap_runs[c] = heap_runs[c], heap_runs[i]
            i = c
    return out[:n]


@numba.jit(nopython=True, cache=True, nogil=True)
def intersect(a, b):
    """The rows of both ranges a and b (see TermScan.start), as ranges"""
    out = np.empty((len(a) + len(b), 2), dtype=np.int64)
    n, i, j = 0, 0, 0
    while i < len(a) and j < len(b):
        first, end = max(a[i, 0], b[j, 0]), min(a[i, 1], b[j, 1])
        if first < end:
            out[n, 0], out[n, 1] = first, end
            n += 1
        if a[i, 1] < b[j, 1]:
            i += 1
        else:
            j += 1
    return out[:n]


@numba.jit(nopython=True, cache=True, nogil=True)
def _last_from(array, value, at):
    """The last index of array (in order) whose value is value or before it, from at (array[at] <= value): by
    galloping"""
    n = len(array)
    low, step = at, 1
    while low + step < n and array[low + step] <= value:
        low += step
        step *= 2
    high = min(low + step, n)
    while low + 1 < high:
        middle = (low + high) >> 1
        if array[middle] <= value:
            low = middle
        else:
            high = middle
    return low


@numba.jit(nopython=True, cache=True, nogil=True)
def _division_from(division_ids, a, b, at):
    """The division of ids a, b (see hits.division_tables) from division at (at or before it), by galloping"""
    n = len(division_ids)
    low, step = at, 1
    while low + step < n and (
        division_ids[low + step, 0] < a or (division_ids[low + step, 0] == a and division_ids[low + step, 1] <= b)
    ):
        low += step
        step *= 2
    high = min(low + step, n)
    while low + 1 < high:
        middle = (low + high) >> 1
        if division_ids[middle, 0] < a or (division_ids[middle, 0] == a and division_ids[middle, 1] <= b):
            low = middle
        else:
            high = middle
    return low


@numba.jit(nopython=True, cache=True, nogil=True)
def _scan(
    ranges,
    k,
    row,
    budget,
    starts,
    division_ids,
    sentences,
    offsets,
    token_bytes,
    page_starts,
    page_ids,
    columns,
    masks,
    mask_starts,
):
    """The hits of terms (see TermScan) in the rows of ranges, from row (of range k) on, document after document until
    there are budget: their keys and fields (see hits.encode), and the term of each, in text order (a word's in the
    order of the terms); then where the next document starts (k, row). A word is a hit of term t if each column c
    (its words' values of a property) for which mask_starts[t, c] >= 0 has a value v there with masks[mask_starts[t,
    c] + v]."""
    n_terms, n_columns = mask_starts.shape
    one = n_terms == 1 and n_columns == 1  # (the usual term, of one property: its words told at once)
    column = columns[0]
    mask = masks[mask_starts[0, 0] :] if one else masks
    size = max(16, budget)
    keys = np.empty(size, np.uint64)
    fields = np.empty((size, 5), np.uint32)
    terms = np.empty(size, np.int64)
    found = np.empty(64, np.int64)  # (a sentence's hits: their words, then their terms)
    found_terms = np.empty(64, np.int64)
    n = 0
    doc, division, page = -1, 0, 0
    while k < len(ranges):
        if row < ranges[k, 0]:
            row = ranges[k, 0]
        if row >= ranges[k, 1]:
            k += 1
            continue
        if doc < 0 or row >= starts[doc + 1]:  # (a document starts)
            if n >= budget:
                break
            doc = _last_from(starts, row, max(doc, 0))
        first, end = np.int64(offsets[row]), np.int64(offsets[row + 1])
        if (end - first) * n_terms > len(found):
            found = np.empty((end - first) * n_terms, np.int64)
            found_terms = np.empty((end - first) * n_terms, np.int64)
        m = 0
        if one:
            for t in range(first, end):
                if mask[np.int64(column[t])]:
                    found[m] = t
                    m += 1
        else:
            for t in range(first, end):
                for term in range(n_terms):
                    kept = True
                    for c in range(n_columns):
                        s = mask_starts[term, c]
                        if s >= 0 and not masks[s + np.int64(columns[c][t])]:
                            kept = False
                            break
                    if kept:
                        found[m] = t
                        found_terms[m] = term
                        m += 1
        if m:
            if n + m > size:
                size = max(2 * size, n + m)
                keys = np.concatenate((keys[:n], np.empty(size - n, np.uint64)))
                more = np.empty((size, 5), np.uint32)
                more[:n] = fields[:n]
                fields = more
                terms = np.concatenate((terms[:n], np.empty(size - n, np.int64)))
            a = (np.uint64(sentences[row, 0]) << S32) | np.uint64(sentences[row, 1])
            b = (np.uint64(sentences[row, 2]) << S32) | np.uint64(sentences[row, 3])
            division = _division_from(division_ids, a, b, division)
            para, sent = sentences[row, 4], sentences[row, 5]
            for i in range(m):
                t = found[i]
                page = _last_from(page_starts, t, page)
                keys[n] = (np.uint64(row) << ROW_SHIFT) | np.uint64(t - first + 1)
                fields[n, DIVISION] = division
                fields[n, BYTE] = token_bytes[t]
                fields[n, PAGE] = page_ids[page]
                fields[n, PARA] = para
                fields[n, SENT] = sent
                terms[n] = 0 if one else found_terms[i]
                n += 1
        row += 1
    return keys[:n], fields[:n], terms[:n], k, row


@numba.jit(nopython=True, cache=True, nogil=True)
def _rows(keys, fields, division_ids):
    """The hitlist rows of hits (keys and fields, see hits.encode), as hits.write_row_at makes them"""
    out = np.empty((len(keys), ROW_COLUMNS), dtype=np.uint32)
    for r in range(len(keys)):
        d = np.int64(fields[r, DIVISION])
        out[r, 0] = np.uint32(division_ids[d, 0] >> S32)
        out[r, 1] = np.uint32(division_ids[d, 0] & M32)
        out[r, 2] = np.uint32(division_ids[d, 1] >> S32)
        out[r, 3] = np.uint32(division_ids[d, 1] & M32)
        out[r, 4] = fields[r, PARA]
        out[r, 5] = fields[r, SENT]
        out[r, 6] = fields[r, PAGE]
        out[r, 7] = np.uint32(keys[r] & np.uint64(0xFFFFFF))
        out[r, 8] = fields[r, BYTE]
    return out
