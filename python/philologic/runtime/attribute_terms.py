"""Terms of word properties alone: pos:ADJ, the adjectives; pos:ADJ:tag:JJS; pos:A.* (a value matched as a regex).

The collocation arrays have the properties of each word of the text, in text order (collocations/attr_<name>_ids.npy,
see word_properties): the word of position p (from 1) of the sentence of row r of the sentence table is word
sent_offsets[r] + p - 1. The hits of a term are made from them, the sentence table and each word's byte offset and
page (TOKEN_BYTES, PAGE_STARTS and PAGE_IDS, which loadtime/word_index.py writes from the index): what the index has
of each word. They are made a part of the documents at a time (see TermScan), in the sentences a search can find
hits in, as the hits of a word of the index (see multi_word_search.AttributeForms).
"""

import hashlib
import os
import re
import struct
from typing import NamedTuple

import numba
import numpy as np

from philologic.runtime.hits import (
    BYTE,
    CONVERTER,
    DIVISION,
    INDEX,
    M32,
    PAGE,
    POS_MASK,
    PARA,
    ROW_COLUMNS,
    ROW_SHIFT,
    S32,
    SENT,
    SENTENCES,
    _mapped_npy,
    hits_of,
    keys_of,
    load_u8,
    load_u32,
    load_u64,
    subset,
    tables,
)
from philologic.runtime.word_properties import LEMMA as LEMMA_NAME
from philologic.runtime.word_properties import split_properties, term_names, value_ids

TOKEN_BYTES = os.path.join("collocations", "token_bytes.npy")  # each word's byte offset (uint32)
PAGE_STARTS = os.path.join("collocations", "page_starts.npy")  # the first word of each run of words of a page (int64)
PAGE_IDS = os.path.join("collocations", "page_ids.npy")  # the page of each run (uint32)
SENT_OFFSETS = os.path.join("collocations", "sent_offsets.npy")  # each sentence's first word, then their number
# The columns of the collocation arrays of the words' forms and lemmas, beside those of their properties (no property
# has a colon in its name)
FORM, LEMMA = ":form", ":lemma"
COLUMN_FILES = {FORM: "token_ids.npy", LEMMA: "attr_lemma_ids.npy"}
VOCABULARY_HASHES = {FORM: "vocab_hashes.npy", LEMMA: "attr_lemma_vocab_hashes.npy"}


def attribute_term(key, names):
    """The (name, value) pairs of a term of word properties alone (names: those of the database, see
    word_properties.property_names, or term_names), None if key isn't one: a word's keys have one part more
    (aimer:pos:VERB), and one that starts with lemma: is a lemma's (lemma:aimer:pos:VERB)"""
    if key.count(":") % 2 == 0 or not names:
        return None
    parts = key.split(":")
    pairs = list(zip(parts[0::2], parts[1::2]))
    if all(name in names and value for name, value in pairs) and pairs[0][0] != LEMMA_NAME:
        return pairs
    return None


class Term(NamedTuple):
    """A term of word properties alone: its (name, value) pairs (see attribute_term), and the forms its group of the
    query excludes (NOT, see term_expansion.expand_query_not), whose words are no hits of it"""

    pairs: list
    excluded: frozenset = frozenset()


class MissingTokenTables(RuntimeError):
    """A database whose word properties can't be searched alone: its words' byte offsets and pages aren't written"""

    def __init__(self, db_path):
        super().__init__(
            f"{os.path.join(db_path, TOKEN_BYTES)} is missing: terms of word properties alone (pos:ADJ) need it; "
            f"write it with {CONVERTER} {os.path.dirname(os.path.normpath(db_path))}"
        )


def _value_mask(db_path, name, values):
    """Which values of property name (their ids, see word_properties.value_ids) are each of values: as it is (P+D, a
    value of its own, as the index's keys have it), or else as a regex it matches whole"""
    from philologic.runtime.term_expansion import _is_regex_pattern  # (it imports this module)

    ids = value_ids(db_path, name)
    mask = np.ones(max(ids.values(), default=-1) + 1, dtype=np.bool_)
    for value in values:
        if value in ids:
            kept = [ids[value]]
        elif _is_regex_pattern(value):
            match = re.compile(value).fullmatch
            kept = [i for v, i in ids.items() if match(v)]
        else:
            kept = []
        value_mask = np.zeros(len(mask), dtype=np.bool_)
        value_mask[kept] = True
        mask &= value_mask
    return mask


def _column(db_path, name):
    """The column of the collocation arrays of a property of the words, or of their forms or lemmas (FORM, LEMMA)"""
    file = COLUMN_FILES.get(name, f"attr_{name}_ids.npy")
    return _mapped_npy(os.path.join(db_path, "collocations", file), os.path.join(db_path, INDEX))


def _vocabulary_mask(db_path, column, words):
    """Which words of the vocabulary of the forms or the lemmas (column FORM, LEMMA: their ids there) are words (as
    the index has them: lemma:aimer for a lemma)"""
    hashes = np.load(os.path.join(db_path, "collocations", VOCABULARY_HASHES[column]), mmap_mode="r")
    wanted = {struct.unpack("<Q", hashlib.md5(word.encode("utf-8")).digest()[:8])[0] for word in words}
    return np.isin(hashes, np.array(sorted(wanted), dtype=np.uint64))


def _mask(db_path, column, values):
    """Which values of a column (see _column) are each of values"""
    if column in COLUMN_FILES:
        return _vocabulary_mask(db_path, column, values)
    return _value_mask(db_path, column, values)


def _exclusions(db_path, names, excluded):
    """The words of excluded forms (see Term): conditions on columns ((column, mask of its values) pairs, all met by
    each of them), for its words, its lemmas, each of its forms with properties (aimer:pos:VERB, aimer:lemma:aimer
    with names that have the lemma: see word_properties.term_names) and terms"""
    forms, lemmas, conditions = set(), set(), []
    for key in excluded:
        pairs = attribute_term(key, names)
        if pairs is None:
            word, pairs = split_properties(key, names)
            column = LEMMA if word.startswith("lemma:") else FORM
            if not pairs:
                (lemmas if column == LEMMA else forms).add(word)
                continue
            if not os.path.exists(os.path.join(db_path, "collocations", COLUMN_FILES[column])):
                continue
            pairs = [(column, word)] + [(LEMMA, f"lemma:{v}") if n == LEMMA_NAME else (n, v) for n, v in pairs]
        by_name = {}
        for name, value in pairs:
            by_name.setdefault(name, []).append(value)
        conditions.append([(name, _mask(db_path, name, values)) for name, values in sorted(by_name.items())])
    for column, words in ((FORM, forms), (LEMMA, lemmas)):
        if words and os.path.exists(os.path.join(db_path, "collocations", COLUMN_FILES[column])):
            conditions.append([(column, _vocabulary_mask(db_path, column, words))])
    return conditions


def without_excluded(db_path, hits_list, excluded):
    """Hits of the index (hits_list) without the hits of the words excluded forms exclude (see Term), as terms of word
    properties alone leave them out: a lemma's (lemma:say NOT said)"""
    matcher = TermMatcher(db_path, [Term([], frozenset(excluded))], term_names(db_path))
    if not len(matcher.excluded_terms):
        return hits_list
    offsets = _mapped_npy(os.path.join(db_path, SENT_OFFSETS), os.path.join(db_path, INDEX))
    return [subset(hits, _not_excluded(keys_of(hits), offsets, matcher.address)) for hits in hits_list]


TABLE_HEAD = 4  # (see term_table)


def term_table(addresses, masks, mask_starts, excluded_starts, excluded_terms):
    """The table of terms _hit_of reads (int64): the number of columns, of terms, of words excluded, the address of
    masks, then the address of each column (uint32 values of the words of the collocation arrays), for each term
    where in masks its mask of the values of each column starts (-1 for none), then the same of each word excluded,
    and the term of each. masks and the columns must be kept while the table is read."""
    head = np.array([len(addresses), len(mask_starts), len(excluded_terms), masks.ctypes.data], dtype=np.int64)
    assert len(head) == TABLE_HEAD
    parts = (head, addresses, mask_starts.ravel(), excluded_starts.ravel(), excluded_terms)
    return np.concatenate([np.asarray(part, dtype=np.int64) for part in parts])


class TermMatcher:
    """Which words of the collocation arrays are hits of terms (Term, or (name, value) pairs) of a database (its data
    directory): for the compiled code, the columns the terms need (their addresses, while the matcher is kept) and
    masks of their values (see _hit_of), and of the words they exclude"""

    def __init__(self, db_path, terms, names):
        terms = [term if isinstance(term, Term) else Term(term) for term in terms]
        wanted = [
            [(name, [v for n, v in term.pairs if n == name]) for name in sorted({n for n, _ in term.pairs})]
            for term in terms
        ]
        exclusions = [
            (t, conditions) for t, term in enumerate(terms) for conditions in _exclusions(db_path, names, term.excluded)
        ]
        column_names = sorted(
            {name for conditions in wanted for name, _ in conditions}
            | {name for _, conditions in exclusions for name, _ in conditions}
        )
        self.columns = tuple(_column(db_path, name) for name in column_names)
        self.addresses = np.array([column.ctypes.data for column in self.columns], dtype=np.int64)
        masks = []
        self.mask_starts = np.full((len(terms), len(column_names)), -1, dtype=np.int64)
        for t, conditions in enumerate(wanted):
            for name, values in conditions:
                self.mask_starts[t, column_names.index(name)] = sum(map(len, masks))
                masks.append(_value_mask(db_path, name, values))
        self.excluded_starts = np.full((len(exclusions), len(column_names)), -1, dtype=np.int64)
        self.excluded_terms = np.array([t for t, _ in exclusions], dtype=np.int64)
        for e, (_, conditions) in enumerate(exclusions):
            for name, mask in conditions:
                self.excluded_starts[e, column_names.index(name)] = sum(map(len, masks))
                masks.append(mask)
        self.masks = np.concatenate(masks) if masks else np.zeros(0, dtype=np.bool_)
        self.n_terms = len(terms)
        self.table = term_table(self.addresses, self.masks, self.mask_starts, self.excluded_starts, self.excluded_terms)
        self.address = np.int64(self.table.ctypes.data)  # (for _hit_of, while the matcher is kept)

    def simple(self):
        """Whether the terms are one term of one property, which excludes no word, and its column of the collocation
        arrays and its mask of values (see _scan); else the first column and the masks"""
        simple = self.n_terms == 1 and len(self.columns) == 1 and len(self.excluded_terms) == 0
        return simple, self.columns[0], self.masks[self.mask_starts[0, 0] :] if simple else self.masks

    def matches(self, word):
        """Whether the word at an index of the collocation arrays is a hit of one of the terms"""
        values = [int(column[word]) for column in self.columns]

        def met(starts):
            return all(s < 0 or self.masks[s + v] for s, v in zip(starts.tolist(), values))

        return any(
            met(self.mask_starts[t])
            and not any(met(self.excluded_starts[e]) for e in np.flatnonzero(self.excluded_terms == t))
            for t in range(self.n_terms)
        )


class TermScan:
    """The hits of terms of word properties (Term, or their (name, value) pairs, see attribute_term) in a database
    (its data directory): in the rows of the sentence table of ranges (see start), a part of whole documents at a time
    (see next)."""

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
        self.matcher = TermMatcher(db_path, terms, term_names(db_path))
        self.n_terms = len(terms)
        self.first_budget, self.largest = min(budget, largest), largest
        self.start(self.all_rows())

    def count(self):
        """The number of hits of the first term in the database"""
        offsets = self.arrays[0]
        first, end = np.int64(offsets[0]), np.int64(offsets[-1])
        return int(_count(first, end, self.matcher.address, *self.matcher.simple()))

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
            self.matcher.address,
            *self.matcher.simple(),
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


@numba.jit(nopython=True, cache=True, nogil=True, inline="always")
def _hit_of(word, term, terms):
    """Whether the word at index word of the collocation arrays is a hit of term, of the table of terms at address
    terms (see term_table): it meets the term's conditions, and none of those of a word it excludes. Read by address
    (see hits.load_u64): array arguments, counted references, would cost more than the test, for each word."""
    n_columns = np.int64(load_u64(terms))
    n_terms = np.int64(load_u64(terms + 8))
    n_excluded = np.int64(load_u64(terms + 16))
    masks = np.int64(load_u64(terms + 24))
    columns = terms + 8 * TABLE_HEAD
    starts = columns + 8 * n_columns
    excluded_starts = starts + 8 * n_terms * n_columns
    excluded_terms = excluded_starts + 8 * n_excluded * n_columns
    for c in range(n_columns):
        s = np.int64(load_u64(starts + 8 * (term * n_columns + c)))
        if s >= 0 and load_u8(masks + s + np.int64(load_u32(np.int64(load_u64(columns + 8 * c)) + 4 * word))) == 0:
            return False
    for e in range(n_excluded):
        if np.int64(load_u64(excluded_terms + 8 * e)) == term:
            excluded = True
            for c in range(n_columns):
                s = np.int64(load_u64(excluded_starts + 8 * (e * n_columns + c)))
                if s >= 0:
                    value = np.int64(load_u32(np.int64(load_u64(columns + 8 * c)) + 4 * word))
                    if load_u8(masks + s + value) == 0:
                        excluded = False
                        break
            if excluded:
                return False
    return True


@numba.jit(nopython=True, cache=True, nogil=True)
def _not_excluded(keys, offsets, terms):
    """Which hits (their keys) are of a word that is a hit of the first term of the table at address terms (see
    term_table): of without_excluded's term, of no property, a word its exclusions don't leave out"""
    keep = np.empty(len(keys), np.bool_)
    for i in range(len(keys)):
        keep[i] = _hit_of(np.int64(offsets[keys[i] >> ROW_SHIFT] + (keys[i] & POS_MASK)) - 1, 0, terms)
    return keep


@numba.jit(nopython=True, cache=True, nogil=True)
def no_term_hit(word, terms):
    """Whether the word at index word of the collocation arrays is a hit of none of the terms of the table at address
    terms (see term_table): yes, without any (None). An "is None" test of its own, which numba takes out when
    compiling for None."""
    if terms is not None:
        for term in range(np.int64(load_u64(terms + 8))):
            if _hit_of(word, term, terms):
                return False
    return True


@numba.jit(nopython=True, cache=True, nogil=True)
def _count(first, end, terms, simple, column, mask):
    """The number of words from index first to end of the collocation arrays that are hits of the first term of the
    table at address terms (see term_table; with simple, of one property, which column has, of the values of mask:
    see TermMatcher.simple)"""
    n = 0
    if simple:
        for t in range(first, end):
            if mask[np.int64(column[t])]:
                n += 1
    else:
        for t in range(first, end):
            if _hit_of(t, 0, terms):
                n += 1
    return n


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
    matcher,
    one,
    column,
    mask,
):
    """The hits of the terms of the table at address matcher (see term_table) in the rows of ranges, from row (of range
    k) on, document after document until there are budget: their keys and fields (see hits.encode), and the term of
    each, in text order (a word's in the order of the terms); then where the next document starts (k, row). A word is
    a hit of term t as _hit_of tells; with one, the usual term, of one property, as column and mask tell (see
    TermMatcher.simple)."""
    n_terms = np.int64(load_u64(matcher + 8))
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
                    if _hit_of(t, term, matcher):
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
