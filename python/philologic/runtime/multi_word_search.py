#!/var/lib/philologic5/philologic_env/bin/python3
"""Running searches: phrases, words within n words of each other or in a sentence, and the forms of a word in a
metadata corpus or with several forms (Query.search_word writes a single form's hits as the index has them).

Each search goes through the documents with hits of all its word groups in a numba kernel (_one_group_docs,
_phrase_docs, _two_groups_docs, _n_groups_docs), which matches their hits document by document and returns them in
batches for the search to write: one document's at a time for a first page, then many.
"""

import io
import mmap
import os
import tempfile
import threading
import time

import numba
import numpy as np
from numba import types
from numba.core import cgutils
from numba.extending import intrinsic

from philologic.runtime.attribute_terms import (
    Term,
    TermScan,
    _count,
    _rows,
    _scan,
    attribute_term,
    hit_rows,
    intersect,
    term_table,
)
from philologic.runtime.hits import (
    BYTE,
    PAGE,
    PARA,
    POS_MASK,
    ROW_COLUMNS,
    ROW_SHIFT,
    SENT,
    DIVISION,
    Hits,
    bytes_into,
    derived_value,
    doc_from,
    doc_key,
    doc_of,
    field_at,
    hits_layout,
    hits_of,
    index_hits,
    index_path,
    key_at,
    layouts,
    load_u64,
    locations_at,
    no_hits,
    rows_at,
    set_skips,
    skip_at,
    skips_from,
    skips_in,
    tables,
    value_bytes,
    write_row_at,
)
from philologic.runtime.HitList import HitlistWriter, hitlist_writer
from philologic.runtime.lmdb_env import lmdb_env
from philologic.runtime.Query import (
    EARLY_FLUSH_HITS,
    _load_word_arrays,
    _partial_merge_first_n,
    _words_hits,
    get_word_groups,
    merge_order,
    search_word,
    write_total,
)
from philologic.runtime.word_properties import property_names


def _write_hits(output_file, hits):
    """Write hits (an array) to a hitlist, flushed while its first EARLY_FLUSH_HITS are going out: a reader then gets
    its first page as soon as the search finds it, not once the file's buffer is full"""
    if len(hits) == 0:
        return
    written = output_file.tell()
    output_file.write(hits)
    if written < EARLY_FLUSH_HITS * hits.shape[1] * hits.itemsize:
        output_file.flush()


# ── Going through the documents of a search ──────────────────────────────────
#
# A search goes through the documents with hits of all its word groups (and objects of its metadata corpus, if any),
# in order, in numba. It reads the hits of each form of a group where the index has them, in LMDB's pages or an
# overflow file, through the layout of their value (see hits.py): its keys, and the fields of a hit (its division,
# byte offset, page, para and sent) only where it needs them, mostly for the rows it writes. A document's hits of a
# group are its keys there, and where each hit's fields are: those of one form, from a hit of it on (refs empty), or
# references to the hits of several forms (refs, each a form << 40 | a hit of it), once merged or filtered by the
# corpus. A hit's document is found from where each document's sentences start (starts, see hits.doc_starts), and
# the ids of the division of a row's sentence in the division table (division_ids).

NO_DOC = 1 << 62
_CALL_BYTES = 8 << 20  # the hits a kernel call gathers at most before they are written (past the first page)
REF_SHIFT = np.uint64(40)  # a reference to a hit: its form << REF_SHIFT | its index in the form
REF_MASK = np.uint64((1 << 40) - 1)
M32 = np.uint64(0xFFFFFFFF)
S32 = np.uint64(32)


@numba.jit(nopython=True, cache=True, nogil=True)
def _no_refs():
    """No references (see the comment above _Forms): a document's hits of one form"""
    return np.empty(0, dtype=np.uint64)


class _Forms:
    """The hits of the forms of each word group of a search (Hits, see hits.py), as the kernels take them: the layout of
    their values, and where each starts (group g's forms from group_start[g] to group_start[g + 1]); and the small
    tables of the database (see hits.tables). The hits must stay readable (their LMDB transaction open) while the
    kernels run."""

    def __init__(self, group_arrays, tables):
        self.starts, self.division_ids = tables[0], tables[1]
        self.arrays = [hits for arrays in group_arrays for hits in arrays]
        n = len(self.arrays)
        addresses, skipping = [], []
        for f, hits in enumerate(self.arrays):
            addresses.append(hits.data.ctypes.data)
            if hits.skips is not None:  # (hits not to read: see hits.Hits)
                skipping.append(f)
            if f % 1024 == 1023:  # (thousands of forms: let a reader waiting for its first page have the GIL)
                time.sleep(0)
        self.lay = layouts(np.array(addresses, dtype=np.int64).reshape(n))
        for f in skipping:
            set_skips(self.lay, f, self.arrays[f])
        self.firsts = np.fromiter((hits.start for hits in self.arrays), dtype=np.int64, count=n)
        self.group_start = np.cumsum([0] + [len(arrays) for arrays in group_arrays]).astype(np.int64)
        self.cursors = self.firsts.copy()  # where each form's hits were left
        self.rare = int(np.argmin([sum(len(hits) for hits in arrays) for arrays in group_arrays]))
        # Each group's forms with hits left, by their next document (then form): a heap (see _heap_push) in the group's
        # slots of heaps[0] (documents) and heaps[1] (forms), heaps[2] and [3] room for the forms of a document and
        # where their hits there end. The search's state: the next document to look at, where the corpus's documents
        # were left, the size of each group's heap, and last, where to go on in a document whose hits were only
        # partly made (see _two_groups_docs), -1 if none.
        self.heaps = np.zeros((4, n), dtype=np.int64)
        self.state = np.zeros(3 + len(group_arrays), dtype=np.int64)
        self.restart()

    def restart(self, docs=None):
        """Back to the first hits of every form, to search documents from the first (those of docs, sorted ids, if not
        None: the kernels are given them, see _search_docs_in_order)"""
        self.cursors[:] = self.firsts
        self.heaps[:] = 0
        self.state[:] = 0
        self.state[-1] = -1
        _start_heaps(self.lay, self.cursors, self.group_start, self.heaps, self.state, self.starts)

    def more(self):
        """Whether the forms have hits in more documents once the kernels are done with them (see AttributeForms)"""
        return False

    def last_doc(self):
        """The last document with hits of the forms"""
        return _last_doc(self.lay, self.starts)

    def kernel_args(self):
        """What the kernels take of the forms, first"""
        return (self.lay, self.group_start, self.cursors, self.heaps, self.state, self.rare, self.starts,
                self.division_ids)


class AttributeForms(_Forms):
    """_Forms of word groups with terms of word properties alone (see attribute_terms): a form for each, whose hits are
    made a part of the documents at a time (see attribute_terms.TermScan), as many as a kernel call's rows of one word
    at most, in the documents of the corpus, and in the sentences of the hits of the rarest group of words (in their
    documents for objects larger than a sentence: cooc_slice < 6), if there is one with fewer hits than the database
    has sentences. The kernels go through a part, then the next (see more). group_items are the Hits of each word of
    each group, and the (name, value) pairs of each term, in their order (see _group_items)."""

    def __init__(self, db_path, group_items, small_tables, cooc_slice=6, corpus=None):
        terms, self.term_slots, group_arrays = [], [], []
        for items in group_items:
            arrays = []
            for item in items:
                if not isinstance(item, Hits):
                    self.term_slots.append(sum(map(len, group_arrays)) + len(arrays))
                    terms.append(item)
                    item = no_hits()  # (until the first part)
                arrays.append(item)
            group_arrays.append(arrays)
        bounds = np.cumsum([0] + [len(arrays) for arrays in group_arrays])
        self.term_groups = sorted({int(np.searchsorted(bounds, f, "right")) - 1 for f in self.term_slots})
        word_groups = [g for g in range(len(group_arrays)) if g not in self.term_groups]
        self.word_groups = word_groups
        # the words of groups with terms, which go as far as the documents of the part only: the kernels would go
        # through later ones without the hits of the terms there (their keys, all, and their number)
        self.bounded = [
            (f, hits.data[1 : 1 + hits.n], hits.n)
            for g in self.term_groups
            for f, hits in enumerate(group_arrays[g], start=int(bounds[g]))
            if f not in self.term_slots
        ]
        self.scan = TermScan(db_path, terms, EARLY_FLUSH_HITS, len(_batch(ROW_COLUMNS)))
        self.ranges = self.scan.all_rows()
        if word_groups:
            rarest = min(word_groups, key=lambda g: sum(len(hits) for hits in group_arrays[g]))
            if sum(len(hits) for hits in group_arrays[rarest]) < self.scan.n_rows:  # (else in most sentences)
                self.ranges = hit_rows(group_arrays[rarest], small_tables[0], cooc_slice < 6)
        if corpus is not None:
            self.ranges = intersect(self.ranges, self.scan.doc_rows(np.unique(corpus[:, 0])))
        super().__init__(group_arrays, small_tables)
        if word_groups:
            self.rare = rarest

    def restart(self, docs=None):
        """Back to the first hits of every form, those of the terms in the first part of the documents (of docs, sorted
        ids, if not None)"""
        self.scan.start(self.ranges if docs is None else intersect(self.ranges, self.scan.doc_rows(docs)))
        self._fill()
        super().restart()

    def _fill(self):
        """The hits of the terms in the next part of the documents, as those of their forms: False if no document is
        left (they have none then)"""
        parts = self.scan.next()
        for t, f in enumerate(self.term_slots):
            hits = no_hits() if parts is None else hits_of(*parts[t])
            self.arrays[f] = hits
            self.lay[:, f] = layouts(np.array([hits.data.ctypes.data], dtype=np.int64))[:, 0]
            self.firsts[f] = self.cursors[f] = 0
        end = self.scan.end_key
        for f, keys, n in self.bounded:
            self.lay[0, f] = n if end is None else np.searchsorted(keys, np.uint64(end))
        return parts is not None

    def more(self):
        """Whether the terms have hits in more documents, the kernels done with those of the part before: their forms
        have them then, in their groups' heaps"""
        if any(self.state[2 + g] == 0 for g in self.word_groups):  # (a group of words has no hits left)
            return False
        if not self._fill():
            return False
        for g in self.term_groups:
            _group_heap(self.lay, self.cursors, self.group_start, self.heaps, self.state, self.starts, g)
        return True

    def last_doc(self):
        return len(self.starts) - 2


def _group_items(db_path, txn, word_groups, overflow_words, corpus, exclusions):
    """The hits of each word of each group of the .terms file (see Query._words_hits, those with some), and each term
    of word properties alone (attribute_terms.Term: with the forms its group excludes, exclusions, see
    term_expansion.expand_query_not), in their order (with a corpus, the words in merge order, as searches have them
    then, and the terms after them); None if the groups have no such term"""
    names = property_names(db_path)
    terms = [[attribute_term(word, names) for word in words] for words in word_groups]
    if not any(pairs for group in terms for pairs in group):
        return None
    group_items = []
    for words, group, excluded in zip(word_groups, terms, exclusions):
        plain = [w for w, pairs in zip(words, group) if not pairs]
        words_hits = iter(_words_hits(db_path, txn, plain, overflow_words, excluded))
        items = []
        for pairs in group:
            if pairs:
                items.append(Term(pairs, frozenset(excluded)))
            elif (hits := next(words_hits)) is not None:
                items.append(hits)
        if corpus is not None:
            words_hits = [item for item in items if isinstance(item, Hits)]
            items = merge_order(words_hits) + [item for item in items if not isinstance(item, Hits)]
        group_items.append(items)
    return group_items


@numba.jit(nopython=True, cache=True, nogil=True)
def _start_heaps(lay, cursors, group_start, heaps, state, starts):
    """Each group's heap of its forms by their first document (then form): see _group_heap"""
    for g in range(len(group_start) - 1):
        _group_heap(lay, cursors, group_start, heaps, state, starts, g)


@numba.jit(nopython=True, cache=True, nogil=True)
def _group_heap(lay, cursors, group_start, heaps, state, starts, g):
    """Group g's heap of its forms with hits left (from their cursor), by the document of their next hit (then form):
    sorted, which a heap may be"""
    first, last = group_start[g], group_start[g + 1]
    docs = np.empty(last - first, dtype=np.int64)
    forms = np.empty(last - first, dtype=np.int64)
    m = 0
    for f in range(first, last):
        if cursors[f] < lay[0, f]:
            docs[m] = doc_of(starts, key_at(lay, f, cursors[f]))
            forms[m] = f
            m += 1
    order = np.argsort(docs[:m], kind="mergesort")  # (stable: the forms of a document in their order)
    for i in range(m):
        heaps[0, first + i] = docs[order[i]]
        heaps[1, first + i] = forms[order[i]]
    state[2 + g] = m


def _corpus_arrays(corpus):
    """A metadata corpus (rows of object ids, in load order: increasing), as the kernels take it: the documents it has
    objects in, those it has whole, and its objects within documents by depth (the length of their id up to its first
    0), those of depth d from depth_starts[d] to depth_starts[d + 1]. Without a corpus, all are empty."""
    if corpus is None:
        return (np.empty(0, np.uint32), np.empty(0, np.uint32), np.empty((0, 7), np.uint32), np.zeros(9, np.int64))
    depths = np.argmax(np.pad(corpus, ((0, 0), (0, 1))) == 0, axis=1)
    deep = depths > 1
    order = np.argsort(depths[deep], kind="stable")
    return (
        np.unique(corpus[:, 0]),
        np.unique(corpus[~deep, 0]),
        np.ascontiguousarray(corpus[deep][order]),
        np.searchsorted(depths[deep][order], np.arange(9)).astype(np.int64),
    )


def _search_docs(output_file, kernel, forms, corpus, out_cols, *args, pending=(), doc_order=None, head=None):
    """Write the hits kernel finds in the documents: those of one document at a time while the first EARLY_FLUSH_HITS
    are going out, so that a reader gets its first page as soon as it is found, then many documents' at a time, in
    one buffer of _CALL_BYTES, refilled each time (larger if a document has more). Kernels that make a document's hits
    a part at a time (see _two_groups_docs) take, and give back, what they need of it to go on (pending).

    With doc_order (see _search_docs_in_order), the documents in that order. head are hits the search found already,
    in document order, which come first among those of their document."""
    if doc_order is not None:
        _search_docs_in_order(output_file, kernel, forms, corpus, out_cols, args, pending, doc_order, head)
        return
    corpus = _corpus_arrays(corpus)
    out = _batch(out_cols)
    written = 0
    while True:
        want = 1 if written < EARLY_FLUSH_HITS else max(1, len(out) // 2)  # (room left for the document after)
        out, n, done, *pending = kernel(*forms.kernel_args(), *corpus, out, want, *args, *pending)
        _write_hits(output_file, out[:n])
        written += n
        if done and not forms.more():
            return


def _batch(out_cols):
    """The buffer of the hits a kernel call gathers (see _search_docs)"""
    return np.empty((max(1, _CALL_BYTES // (4 * out_cols)), out_cols), dtype=np.uint32)


def _search_docs_in_order(output_file, kernel, forms, corpus, out_cols, args, pending, doc_order, head):
    """_search_docs, the documents in the order of doc_order: their ids, and their number of words (or None), as
    HitList.docs_in_sort_order gives them; those that have hits but aren't there come after them, in the order of
    their ids. Each document's hits are those _search_docs writes, so these are its hits stably sorted by the rank of
    their document.

    The first ones are written as they are found, enough of them to fill a batch of _search_docs (pages and pages):
    documents are searched a few at a time (a window), in the order of their ids (as kernels go through them), then
    their hits are put in doc_order. The first window is the first document, so that a reader gets the first page as
    soon as it is found; then windows of the words in which as many hits are expected as a batch holds (from the hits
    found so far in the words searched, or in the last window if more there), at most twice as many words as the
    window before. A window of one document is written as it is found, a batch at a time. The other documents are
    searched at once, then their hits put in doc_order (_write_rest_in_order): windows of documents far apart go
    through the hits of each form again, and to and fro, which for words of many forms takes longer than all."""
    docs, word_counts = doc_order
    if corpus is None:
        last = forms.last_doc()
        others = np.setdiff1d(np.arange(1, last + 1, dtype=np.uint32), docs)
    else:
        corpus_docs = np.unique(corpus[:, 0])
        docs = docs[np.isin(docs, corpus_docs)]
        others = np.setdiff1d(corpus_docs, docs)
        if word_counts is not None:
            word_counts = doc_order[1][np.isin(doc_order[0], corpus_docs)]
    if word_counts is None or not word_counts.any():
        word_counts = np.ones(len(docs), dtype=np.int64)
    docs = np.concatenate([docs, others]).astype(np.uint32)
    # (those without a number of words: as many as most)
    others_words = np.full(len(others), int(np.median(word_counts)) if len(word_counts) else 1, dtype=np.int64)
    words = np.concatenate([word_counts, others_words])
    words_before = np.concatenate([[0], np.cumsum(words)])
    out = _batch(out_cols)
    batch = len(out)
    start, window_words, window_found, searched_words, found = 0, 0, 0, 0, 0
    while start < len(docs) and found < batch:
        if start == 0:
            end = 1
        else:
            limit = 2 * max(1, window_words)
            if found:
                limit = min(limit, batch * max(1, searched_words) // found)
            if window_found:
                limit = min(limit, batch * max(1, window_words) // window_found)
            end = max(start + 1, int(np.searchsorted(words_before, words_before[start] + limit, "right")) - 1)
            end = min(end, len(docs))
        window = docs[start:end]
        forms.restart(np.sort(window))
        corpus_arrays = _window_corpus(np.sort(window), corpus)
        window_found = 0
        if len(window) == 1:  # as found
            head_rows = _in_window_order(np.empty((0, out_cols), np.uint32), window, head)
            _write_hits(output_file, head_rows)
            window_found += len(head_rows)
            part_pending = pending
            while True:
                out, n, done, *part_pending = kernel(
                    *forms.kernel_args(), *corpus_arrays, out, max(1, len(out) // 2), *args, *part_pending
                )
                _write_hits(output_file, out[:n])
                window_found += n
                if done and not forms.more():
                    break
        else:  # all at once (in out, grown if need be), then in doc_order
            everything = 1 << 62
            found_parts = []
            while True:
                out, n, done, *_ = kernel(*forms.kernel_args(), *corpus_arrays, out, everything, *args, *pending)
                found_parts.append(out[:n])
                if not forms.more():
                    break
                found_parts[-1] = found_parts[-1].copy()  # (out is filled again)
            hits = _in_window_order(
                found_parts[0] if len(found_parts) == 1 else np.concatenate(found_parts), window, head
            )
            _write_hits(output_file, hits)
            window_found += len(hits)
            out = _batch(out_cols) if len(out) > batch else out
        found += window_found
        window_words = int(words_before[end] - words_before[start])
        searched_words += window_words
        start = end
    if start < len(docs):
        _write_rest_in_order(output_file, kernel, forms, corpus, out_cols, args, pending, docs[start:], head, out)


def _write_rest_in_order(output_file, kernel, forms, corpus, out_cols, args, pending, docs, head, out):
    """Write the hits of docs (ids, in their order) in that order (see _search_docs_in_order): searched in the order
    of their ids, a batch at a time (out) into a temporary file next to output_file's, then copied from it document
    after document, each after the hits of head in it. The temporary file holds as many as output_file may (see
    HitlistWriter)."""
    forms.restart(np.sort(docs))
    corpus_arrays = _window_corpus(np.sort(docs), corpus)
    name = getattr(output_file, "name", None)
    with tempfile.TemporaryFile(dir=os.path.dirname(name) if isinstance(name, str) else None) as found:
        found_writer = HitlistWriter(found, getattr(output_file, "limit", None), 4 * out_cols)
        doc_ids, doc_ends, rows = [], [], 0  # the documents found, in order, and where their hits end
        while True:
            out, n, done, *pending = kernel(
                *forms.kernel_args(), *corpus_arrays, out, max(1, len(out) // 2), *args, *pending
            )
            if n:
                found_writer.write(out[:n])
                col = out[:n, 0]
                ends = np.append(np.flatnonzero(col[1:] != col[:-1]) + 1, n)
                doc_ids.append(col[np.append(0, ends[:-1])].astype(np.int64))
                doc_ends.append(rows + ends.astype(np.int64))
                rows += n
            if done and not forms.more():
                break
        found.flush()
        doc_ids = np.concatenate(doc_ids) if doc_ids else np.empty(0, np.int64)
        doc_ends = np.concatenate(doc_ends) if doc_ends else np.empty(0, np.int64)
        # (a document's hits over batches: where they end; none if none was found)
        last = np.append(doc_ids[1:] != doc_ids[:-1], True)[: len(doc_ids)]
        doc_ids, doc_ends = doc_ids[last], doc_ends[last]
        doc_starts = np.concatenate([[0], doc_ends[:-1]]).astype(np.int64)
        index = np.minimum(np.searchsorted(doc_ids, docs), max(0, len(doc_ids) - 1))
        has_hits = (doc_ids[index] == docs) if len(doc_ids) else np.zeros(len(docs), dtype=bool)
        head_col = head[:, 0] if head is not None and len(head) else np.empty(0, np.uint32)
        head_low, head_high = np.searchsorted(head_col, docs, "left"), np.searchsorted(head_col, docs, "right")
        mapped = mmap.mmap(found.fileno(), 0, access=mmap.ACCESS_READ) if rows else None
        data = memoryview(mapped) if rows else None
        row_bytes = 4 * out_cols
        try:
            for k in np.flatnonzero(has_hits | (head_high > head_low)).tolist():
                if head_high[k] > head_low[k]:
                    _write_hits(output_file, head[head_low[k] : head_high[k]])
                if has_hits[k]:
                    i = index[k]
                    # (let go of at once, even if writing raises: mapped can't be closed while a part of it is held)
                    with data[doc_starts[i] * row_bytes : doc_ends[i] * row_bytes] as part:
                        output_file.write(part)
        finally:
            if mapped is not None:
                data.release()
                mapped.close()


def _window_corpus(window, corpus):
    """The corpus arrays (see _corpus_arrays) of the documents of window (sorted ids): the whole documents, or the
    objects the corpus has in them"""
    if corpus is None:
        return window, window, np.empty((0, 7), np.uint32), np.zeros(9, np.int64)
    doc_col = corpus[:, 0]
    low, high = np.searchsorted(doc_col, window, "left"), np.searchsorted(doc_col, window, "right")
    return _corpus_arrays(corpus[_ranges(low, high - low)])


def _ranges(starts, lengths):
    """The indices of the ranges of lengths from starts, one after the other"""
    total = int(lengths.sum())
    return np.repeat(starts - np.cumsum(lengths) + lengths, lengths) + np.arange(total)


def _in_window_order(hits, window, head):
    """hits (of the documents of window, in the order of their ids) in the order of the documents of window, each
    after those of head (hits in the order of their documents, or None) in it"""
    doc_col = hits[:, 0]
    low, high = np.searchsorted(doc_col, window, "left"), np.searchsorted(doc_col, window, "right")
    if head is None or len(head) == 0:
        return hits[_ranges(low, high - low)]
    head_col = head[:, 0]
    head_low, head_high = np.searchsorted(head_col, window, "left"), np.searchsorted(head_col, window, "right")
    rows = np.concatenate([head, hits])
    starts = np.stack([head_low, low + len(head)], axis=1).ravel()
    lengths = np.stack([head_high - head_low, high - low], axis=1).ravel()
    return rows[_ranges(starts, lengths)]


@numba.jit(nopython=True, cache=True, nogil=True)
def _last_doc(lay, starts):
    """The last document with hits of the forms of a search"""
    last = 0
    for f in range(lay.shape[1]):
        last = max(last, doc_of(starts, key_at(lay, f, lay[0, f] - 1)))
    return last


@intrinsic
def _address_as_pointer(typingctx, address):
    """The void pointer of an integer address"""

    def codegen(context, builder, signature, args):
        return builder.inttoptr(args[0], cgutils.voidptr_t)

    return types.voidptr(address), codegen


@numba.jit(nopython=True, cache=True, nogil=True)
def _keys_at(address, n):
    """The n uint64 at address (keys, or byte offsets | pages, of hits), only to be read"""
    return numba.carray(_address_as_pointer(address), n, np.uint64)


@numba.jit(nopython=True, cache=True, nogil=True)
def _seek(keys, start, key):
    """The index of the first of keys (in order) from start that is key or after it, by galloping: the first hit of a
    document from doc_key(starts, doc), or of the word at a position of a sentence"""
    n = keys.shape[0]
    if start >= n or keys[start] >= key:
        return start
    low, step = start, 1  # keys[low] is before key
    while low + step < n and keys[low + step] < key:
        low += step
        step *= 2
    high = min(low + step, n)  # keys[high] is key or after, if there is one
    low += 1
    while low < high:
        middle = (low + high) // 2
        if keys[middle] < key:
            low = middle + 1
        else:
            high = middle
    return low


@numba.jit(nopython=True, cache=True, nogil=True)
def _heap_less(heaps, a, b):
    """Whether heap slot a comes before slot b: by its key (heaps[0]), then its item (heaps[1]). A form's key is the
    document of its next hit, a run's (see _merged) the byte offset of its next hit."""
    return heaps[0, a] < heaps[0, b] or (heaps[0, a] == heaps[0, b] and heaps[1, a] < heaps[1, b])


@numba.jit(nopython=True, cache=True, nogil=True)
def _heap_swap(heaps, a, b):
    """Swap the forms of heap slots a and b"""
    for row in range(2):
        heaps[row, a], heaps[row, b] = heaps[row, b], heaps[row, a]


@numba.jit(nopython=True, cache=True, nogil=True)
def _heap_push(heaps, base, size, key, item):
    """Add item, of key, to the heap of the size slots from base (a binary min-heap: each slot before the two after it,
    at 2i + 1 and 2i + 2); return its new size"""
    i = size
    heaps[0, base + i] = key
    heaps[1, base + i] = item
    while i > 0:
        parent = (i - 1) // 2
        if not _heap_less(heaps, base + i, base + parent):
            break
        _heap_swap(heaps, base + i, base + parent)
        i = parent
    return size + 1


@numba.jit(nopython=True, cache=True, nogil=True)
def _heap_pop(heaps, base, size):
    """Remove the first item of the heap of the size slots from base; return its new size"""
    size -= 1
    if size > 0:
        heaps[0, base] = heaps[0, base + size]
        heaps[1, base] = heaps[1, base + size]
        _heap_sift(heaps, base, size)
    return size


@numba.jit(nopython=True, cache=True, nogil=True)
def _heap_sift(heaps, base, size):
    """Move the first item of the heap of the size slots from base (its key changed) to where it belongs"""
    i = 0
    while True:
        child = 2 * i + 1
        if child >= size:
            break
        if child + 1 < size and _heap_less(heaps, base + child + 1, base + child):
            child += 1
        if not _heap_less(heaps, base + child, base + i):
            break
        _heap_swap(heaps, base + i, base + child)
        i = child


@numba.jit(nopython=True, cache=True, nogil=True)
def _form_keys(lay, f):
    """All the keys of form f"""
    return _keys_at(lay[1, f], lay[0, f])


@numba.jit(nopython=True, cache=True, nogil=True)
def _group_next_doc(lay, cursors, heaps, state, g, base, doc, starts):
    """The first document from doc on with hits of group g (whose forms have the slots of heaps from base), its forms
    with hits before it moved to their first hit there or after; NO_DOC if none."""
    size = state[2 + g]
    first_key = doc_key(starts, doc)
    while size > 0 and heaps[0, base] < doc:
        f = heaps[1, base]
        size = _heap_pop(heaps, base, size)
        keys = _form_keys(lay, f)
        cursors[f] = _seek(keys, cursors[f], first_key)
        if cursors[f] < lay[0, f]:
            size = _heap_push(heaps, base, size, doc_from(starts, keys[cursors[f]], doc), f)
    state[2 + g] = size
    return heaps[0, base] if size > 0 else NO_DOC


@numba.jit(nopython=True, cache=True, nogil=True)
def _next_doc(lay, group_start, cursors, heaps, state, rare, starts, corpus_docs):
    """The next document from state[0] on with hits of every group, and objects of the corpus if any (corpus_docs, from
    state[1]): each group, the rarest first, looks from the next document of the one before. The forms with hits
    before it are left at their first hit there or after. -1 if there is none."""
    n_groups = len(group_start) - 1
    doc = state[0]
    while True:
        if len(corpus_docs):
            p = state[1]
            while p < len(corpus_docs) and corpus_docs[p] < doc:
                p += 1
            state[1] = p
            if p == len(corpus_docs):
                return -1
            doc = np.int64(corpus_docs[p])
        agreed = True
        for k in range(n_groups):
            g = (rare + k) % n_groups
            next_doc = _group_next_doc(lay, cursors, heaps, state, g, group_start[g], doc, starts)
            if next_doc == NO_DOC:
                return -1
            if next_doc > doc:
                doc = next_doc
                agreed = False
                break
        if agreed:
            return doc


@numba.jit(nopython=True, cache=True, nogil=True)
def _hit(refs, f, first, i):
    """Where hit i of a document's hits of a group is: its form and its index there (see the comment above _Forms)"""
    if len(refs) == 0:
        return f, first + i
    return np.int64(refs[i] >> REF_SHIFT), np.int64(refs[i] & REF_MASK)


@numba.jit(nopython=True, cache=True, nogil=True)
def _field(lay, refs, f, first, i, k):
    """Field k (see hits.FIELDS) of hit i of a document's hits of a group"""
    form, index = _hit(refs, f, first, i)
    return field_at(lay, form, index, k)


@numba.jit(nopython=True, cache=True, nogil=True)
def _write_row(out, r, division_ids, lay, refs, f, first, i):
    """The hitlist row of hit i of a document's hits of a group in out[r]"""
    form, index = _hit(refs, f, first, i)
    write_row_at(out, r, division_ids, lay, form, index)


@numba.jit(nopython=True, cache=True, nogil=True)
def _merged(run_keys, run_refs, run_bytes, bounds):
    """The hits of runs (the keys, references and byte offsets of run k from bounds[k] to bounds[k + 1], each by byte
    offset), all of them by byte offset, those of the earlier runs first on ties: their keys and references, in one
    pass, the runs in a heap by the byte offset of their next hit"""
    n_runs = len(bounds) - 1
    heap = np.empty((2, n_runs), np.int64)
    at = bounds[:n_runs].copy()  # (each run's next hit)
    size = 0
    for k in range(n_runs):
        if at[k] < bounds[k + 1]:
            size = _heap_push(heap, 0, size, np.int64(run_bytes[at[k]]), k)
    total = bounds[n_runs]
    keys = np.empty(total, np.uint64)
    refs = np.empty(total, np.uint64)
    for i in range(total):
        k = heap[1, 0]
        j = at[k]
        keys[i] = run_keys[j]
        refs[i] = run_refs[j]
        at[k] = j + 1
        if j + 1 < bounds[k + 1]:
            heap[0, 0] = np.int64(run_bytes[j + 1])
            _heap_sift(heap, 0, size)
        else:
            size = _heap_pop(heap, 0, size)
    return keys, refs


@numba.jit(nopython=True, cache=True, nogil=True)
def _doc_forms(lay, cursors, heaps, state, g, base, doc, starts):
    """The forms of group g (whose forms have the slots of heaps from base; doc is its next document) with hits in doc,
    in their order: put in heaps[2] from base, and where their hits there end in heaps[3] (they start at their
    cursor). Returns how many, and how many hits they have there. _past_doc moves them past doc."""
    size = state[2 + g]
    n_forms, total = 0, 0
    next_key = doc_key(starts, doc + 1)
    while size > 0 and heaps[0, base] == doc:
        f = heaps[1, base]
        size = _heap_pop(heaps, base, size)
        heaps[2, base + n_forms] = f
        heaps[3, base + n_forms] = _seek(_form_keys(lay, f), cursors[f], next_key)
        total += heaps[3, base + n_forms] - cursors[f]
        n_forms += 1
    state[2 + g] = size
    return n_forms, total


@numba.jit(nopython=True, cache=True, nogil=True)
def _past_doc(lay, cursors, heaps, state, g, base, n_forms, starts, doc):
    """Move the n_forms forms of group g that _doc_forms found in document doc past it"""
    size = state[2 + g]
    for k in range(n_forms):
        f = heaps[2, base + k]
        cursors[f] = heaps[3, base + k]
        if cursors[f] < lay[0, f]:
            size = _heap_push(heaps, base, size, doc_from(starts, key_at(lay, f, cursors[f]), doc + 1), f)
    state[2 + g] = size


@numba.jit(nopython=True, cache=True, nogil=True)
def _group_doc_hits(
    lay, cursors, heaps, state, g, base, doc, starts, division_ids, corpus_rows, depth_starts, in_part, skips=False
):
    """The hits in doc of group g (whose forms have the slots of heaps from base; doc is its next document), moving its
    forms past them: their keys, references (none: those of the form f from its hit first), f and first (see the
    comment above _Forms). Those of one form if only one has some there, else those of all, sorted by byte offset,
    form after form on ties (as a stable sort of them form after form: each form's are in order already). With
    in_part, only those within the corpus objects corpus_rows (see _kept): each form's, before they are merged. Not
    those a form is to skip (see hits.set_skips), unless with skips those of one form, not in_part: then they are
    there (see _doc_skips)."""
    n_forms, total = _doc_forms(lay, cursors, heaps, state, g, base, doc, starts)
    f = heaps[2, base]
    if n_forms == 1:
        first, end = cursors[f], heaps[3, base]
        keys = _keys_at(lay[1, f] + 8 * first, end - first)
        refs = _no_refs()
        if in_part or (not skips and skips_in(lay, f, first, end)):
            keys, refs = _kept(lay, keys, f, first, division_ids, corpus_rows, depth_starts, doc, in_part)
            first = 0
    else:
        # the hits of each form are a run, one after the other (bounds): straight from the index, or those of them in
        # the corpus, but those to skip
        run_keys = np.empty(total, np.uint64)
        run_refs = np.empty(total, np.uint64)
        run_bytes = np.empty(total, np.uint32)
        bounds = np.zeros(n_forms + 1, np.int64)
        for k in range(n_forms):
            f = heaps[2, base + k]
            first, end = cursors[f], heaps[3, base + k]
            r = bounds[k]
            if in_part or skips_in(lay, f, first, end):
                keys = _keys_at(lay[1, f] + 8 * first, end - first)
                keys, refs = _kept(lay, keys, f, first, division_ids, corpus_rows, depth_starts, doc, in_part)
                for i in range(len(keys)):
                    run_keys[r + i] = keys[i]
                    run_refs[r + i] = refs[i]
                    run_bytes[r + i] = field_at(lay, f, np.int64(refs[i] & REF_MASK), BYTE)
                bounds[k + 1] = r + len(keys)
            else:
                form = np.uint64(f) << REF_SHIFT
                for i in range(first, end):
                    run_keys[r + i - first] = load_u64(lay[1, f] + 8 * i)
                    run_refs[r + i - first] = form | np.uint64(i)
                bytes_into(lay, f, first, end, run_bytes, r)
                bounds[k + 1] = r + end - first
        keys, refs = _merged(run_keys, run_refs, run_bytes, bounds)
        f, first = 0, 0
    _past_doc(lay, cursors, heaps, state, g, base, n_forms, starts, doc)
    return keys, refs, f, first


@numba.jit(nopython=True, cache=True, nogil=True)
def _whole_doc(doc, whole_docs):
    """Whether the corpus has doc whole"""
    i = np.searchsorted(whole_docs, doc)
    return i < len(whole_docs) and whole_docs[i] == doc


@numba.jit(nopython=True, cache=True, nogil=True)
def _hit_id(lay, refs, f, first, i, division_ids, c):
    """Id c of hit i of a document's hits of a group, as a hitlist row has it (0-3 its division's, 4 para, 5 sent, 6
    the page)"""
    form, index = _hit(refs, f, first, i)
    if c < 4:
        d = np.int64(field_at(lay, form, index, DIVISION))
        ids = division_ids[d, c >> 1]
        return (ids >> S32) if c % 2 == 0 else (ids & M32)
    return field_at(lay, form, index, PARA if c == 4 else SENT if c == 5 else PAGE)


@numba.jit(nopython=True, cache=True, nogil=True)
def _before_object(lay, refs, f, first, i, division_ids, rows, o, depth, past):
    """Whether hit i of a document's hits of a group is before the text object of rows[o] (its first depth ids, the
    hit's 7th its page); with past, or within it"""
    for c in range(depth):
        v = _hit_id(lay, refs, f, first, i, division_ids, c)
        if v != rows[o, c]:
            return v < rows[o, c]
    return past


@numba.jit(nopython=True, cache=True, nogil=True)
def _hits_from(lay, n, refs, f, first, start, division_ids, rows, o, depth, past):
    """The first of a document's n hits of a group from start (in text order) not before the text object of rows[o]
    (its first depth ids); with past, nor within it: by galloping, as _seek"""
    if start >= n or not _before_object(lay, refs, f, first, start, division_ids, rows, o, depth, past):
        return start
    low, step = start, 1  # hit low is before
    while low + step < n and _before_object(lay, refs, f, first, low + step, division_ids, rows, o, depth, past):
        low += step
        step *= 2
    high = min(low + step, n)  # hit high is not, if there is one
    low += 1
    while low < high:
        middle = (low + high) // 2
        if _before_object(lay, refs, f, first, middle, division_ids, rows, o, depth, past):
            low = middle + 1
        else:
            high = middle
    return low


@numba.jit(nopython=True, cache=True, nogil=True)
def _corpus_keep(lay, n, refs, f, first, division_ids, corpus_rows, depth_starts, doc):
    """Which of a document's n hits of a group (refs, f, first: see the comment above _Forms; of document doc, in text
    order) are within one of the corpus objects corpus_rows: those of depth d (the length of their id up to its first
    0) from depth_starts[d] to depth_starts[d + 1], in order. A hit is within an object if it has the first d ids of
    its id (for depth 7, the last its page): those within one are a range of hits, found by search for each of the
    document's objects."""
    keep = np.zeros(n, np.bool_)
    if n:
        for depth in range(2, 8):
            low, high = depth_starts[depth], depth_starts[depth + 1]
            while low < high:  # the document's first object of this depth
                middle = (low + high) // 2
                if corpus_rows[middle, 0] < doc:
                    low = middle + 1
                else:
                    high = middle
            start = 0
            for o in range(low, depth_starts[depth + 1]):
                if corpus_rows[o, 0] != doc:
                    break
                start = _hits_from(lay, n, refs, f, first, start, division_ids, corpus_rows, o, depth, False)
                end = _hits_from(lay, n, refs, f, first, start, division_ids, corpus_rows, o, depth, True)
                keep[start:end] = True
                start = end
    return keep


@numba.jit(nopython=True, cache=True, nogil=True)
def _skip(keep, lay, f, first):
    """Set keep (over hits first... of form f) to False for the hits form f is to skip (see hits.set_skips)"""
    end = first + keep.shape[0]
    j = skips_from(lay, f, first)
    while j < lay[5, f]:
        i = skip_at(lay, f, j)
        if i >= end:
            break
        keep[i - first] = False
        j += 1


@numba.jit(nopython=True, cache=True, nogil=True)
def _doc_skips(lay, refs, f, first, n):
    """Which of the hits form f is to skip (see hits.set_skips) are among a document's n hits of a group (refs, f,
    first: see the comment above _Forms), a range of them: (from, to) (none if they have references: see
    _group_doc_hits)"""
    if len(refs) or lay[5, f] == 0:
        return 0, 0
    return skips_from(lay, f, first), skips_from(lay, f, first + n)


@numba.jit(nopython=True, cache=True, nogil=True)
def _skip_from(lay, f, first, j, end, i):
    """The first of the hits to skip j to end of form f (see _doc_skips) that is hit i of a document's hits (from its
    hit first) or after it"""
    while j < end and skip_at(lay, f, j) - first < i:
        j += 1
    return j


@numba.jit(nopython=True, cache=True, nogil=True)
def _skipped(lay, f, i):
    """Whether hit i of form f is one it is to skip (see hits.set_skips)"""
    if lay[5, f] == 0:
        return False
    j = skips_from(lay, f, i)
    return j < lay[5, f] and skip_at(lay, f, j) == i


@numba.jit(nopython=True, cache=True, nogil=True)
def _kept(lay, keys, f, first, division_ids, corpus_rows, depth_starts, doc, in_part):
    """Those of a document's hits of form f (keys, from its hit first: of document doc, in text order) it isn't to
    skip (see hits.set_skips), with in_part only those within one of the corpus objects corpus_rows (see
    _corpus_keep): their keys and references"""
    n = keys.shape[0]
    if in_part:
        keep = _corpus_keep(lay, n, _no_refs(), f, first, division_ids, corpus_rows, depth_starts, doc)
    else:
        keep = np.ones(n, np.bool_)
    _skip(keep, lay, f, first)
    n_kept = keep.sum()
    kept_keys = np.empty(n_kept, np.uint64)
    kept_refs = np.empty(n_kept, np.uint64)
    form = np.uint64(f) << REF_SHIFT
    row = 0
    for i in range(n):
        if keep[i]:
            kept_keys[row] = keys[i]
            kept_refs[row] = form | np.uint64(first + i)
            row += 1
    return kept_keys, kept_refs


@numba.jit(nopython=True, cache=True, nogil=True)
def _room(out, n_out, n):
    """out, or if it can't take n more rows after its first n_out, a copy of these in an array twice as large (or
    more): copied as the flat memory of both, which is in row order"""
    if n_out + n <= out.shape[0]:
        return out
    grown = np.empty((max(2 * out.shape[0], n_out + n), out.shape[1]), out.dtype)
    grown.reshape(-1)[: n_out * out.shape[1]] = out.reshape(-1)[: n_out * out.shape[1]]
    return grown


@numba.jit(nopython=True, cache=True, nogil=True)
def _append(out, n_out, rows):
    """out (see _room) with rows after its first n_out, and the number it has then"""
    n, n_cols = rows.shape[0], out.shape[1]
    out = _room(out, n_out, n)
    out.reshape(-1)[n_out * n_cols : (n_out + n) * n_cols] = np.ascontiguousarray(rows).reshape(-1)
    return out, n_out + n


# (one-word searches: the rows of each form in a document, kept to the corpus, then merged)


@numba.jit(nopython=True, cache=True, nogil=True)
def _form_rows(out, r, lay, f, first, end, division_ids, corpus_rows, depth_starts, doc, in_part):
    """The rows of hits first to end of form f (of document doc), with in_part only those within the corpus objects
    (see _corpus_keep), but those to skip (see hits.set_skips), in out from its row r (out has room for all): returns
    the row after them"""
    if not in_part:
        return rows_at(lay, f, first, end, division_ids, out, r)
    n = end - first
    keep = _corpus_keep(lay, n, _no_refs(), f, first, division_ids, corpus_rows, depth_starts, doc)
    _skip(keep, lay, f, first)
    i = 0
    while i < n:  # (each range of kept hits block after block)
        if not keep[i]:
            i += 1
            continue
        j = i + 1
        while j < n and keep[j]:
            j += 1
        rows_at(lay, f, first + i, first + j, division_ids, out, r)
        r += j - i
        i = j
    return r


@numba.jit(nopython=True, cache=True, nogil=True)
def _merge_runs(runs, bounds, out, n_out):
    """The rows of runs (rows of run k from bounds[k] to bounds[k + 1], each by byte offset) in out after its first
    n_out (which has room for them), all of them by byte offset, those of the earlier runs first on ties (as main's
    search merged them): in one pass, the runs in a heap by the byte offset of their next row"""
    n_runs = len(bounds) - 1
    heap = np.empty((2, n_runs), np.int64)
    at = bounds[:n_runs].copy()  # (each run's next row)
    size = 0
    for k in range(n_runs):
        if at[k] < bounds[k + 1]:
            size = _heap_push(heap, 0, size, np.int64(runs[at[k], 8]), k)
    for i in range(n_out, n_out + bounds[n_runs]):
        k = heap[1, 0]
        for c in range(ROW_COLUMNS):
            out[i, c] = runs[at[k], c]
        at[k] += 1
        if at[k] < bounds[k + 1]:
            heap[0, 0] = np.int64(runs[at[k], 8])
            _heap_sift(heap, 0, size)
        else:
            size = _heap_pop(heap, 0, size)


@numba.jit(nopython=True, cache=True, nogil=True)
def _group_doc_rows(
    lay, cursors, heaps, state, g, base, doc, starts, division_ids, corpus_rows, depth_starts, in_part, out, n_out
):
    """out (see _room) with the rows of the hits in doc of group g after its first n_out (see _group_doc_hits), and the
    number it has then: each form's (with in_part, those in the corpus) made block after block (see hits.rows_at),
    those of several forms one after the other, then merged"""
    n_forms, total = _doc_forms(lay, cursors, heaps, state, g, base, doc, starts)
    out = _room(out, n_out, total)
    if n_forms == 1:
        f = heaps[2, base]
        n_out = _form_rows(
            out, n_out, lay, f, cursors[f], heaps[3, base], division_ids, corpus_rows, depth_starts, doc, in_part
        )
    else:
        runs = np.empty((total, ROW_COLUMNS), np.uint32)
        bounds = np.zeros(n_forms + 1, np.int64)
        for k in range(n_forms):
            f = heaps[2, base + k]
            bounds[k + 1] = _form_rows(
                runs, bounds[k], lay, f, cursors[f], heaps[3, base + k], division_ids, corpus_rows, depth_starts, doc,
                in_part
            )
        _merge_runs(runs, bounds, out, n_out)
        n_out += bounds[n_forms]
    _past_doc(lay, cursors, heaps, state, g, base, n_forms, starts, doc)
    return out, n_out


@numba.jit(nopython=True, cache=True, nogil=True)
def _before(hits, i, j):
    """Whether hits[i] is before hits[j] in the text: by the byte offset of their first word, then of the next ones"""
    for c in range(8, hits.shape[1], 2):
        if hits[i, c] != hits[j, c]:
            return hits[i, c] < hits[j, c]
    return False


@numba.jit(nopython=True, cache=True, nogil=True)
def _radix_order(hits, rows):
    """rows (indices of hits) in the order of the text: a stable sort by the byte offset of each word, from the last
    to the first (as np.lexsort), each a sort of their bytes from the lowest, those above the range of the offsets
    left out (as offsets minus the lowest one)."""
    n = len(rows)
    src, dst = rows.copy(), np.empty(n, rows.dtype)
    keys, dst_keys = np.empty(n, np.uint32), np.empty(n, np.uint32)
    counts = np.empty(257, np.int64)
    for c in range(hits.shape[1] - 1, 7, -2):
        low = hits[src[0], c]
        high = low
        for i in range(n):
            keys[i] = hits[src[i], c]
            if keys[i] < low:
                low = keys[i]
            elif keys[i] > high:
                high = keys[i]
        for i in range(n):
            keys[i] -= low
        span = high - low
        shift = 0
        while shift < 32 and (span >> shift) > 0:
            counts[:] = 0
            for i in range(n):
                counts[((keys[i] >> shift) & 255) + 1] += 1
            for d in range(256):
                counts[d + 1] += counts[d]
            for i in range(n):
                d = (keys[i] >> shift) & 255
                dst[counts[d]] = src[i]
                dst_keys[counts[d]] = keys[i]
                counts[d] += 1
            src, dst = dst, src
            keys, dst_keys = dst_keys, keys
            shift += 8
    return src


@numba.jit(nopython=True, cache=True, nogil=True)
def _text_order_rows(hits, cooc_slice):
    """The rows of hits in the order of the text: by the byte offset of their first word, then of the next ones. The
    kernels make hits text object by text object (the first cooc_slice ids), in the order they go through the
    combinations of each one's hits: so each object's are sorted, stably (as a stable sort of all, since objects are
    in order), by insertion if they are few."""
    n = hits.shape[0]
    order = np.arange(n)
    start = 0
    while start < n:
        end = start + 1
        while end < n and _compare_sentences(hits, end, hits, start, cooc_slice) == 0:
            end += 1
        if end - start <= 16:  # insertion sort: stable
            for i in range(start + 1, end):
                current = order[i]
                j = i - 1
                while j >= start and _before(hits, current, order[j]):
                    order[j + 1] = order[j]
                    j -= 1
                order[j + 1] = current
        else:
            order[start:end] = _radix_order(hits, order[start:end])
        start = end
    return order


@numba.jit(nopython=True, cache=True, nogil=True)
def _text_order(hits, cooc_slice):
    """hits in the order of the text (see _text_order_rows), themselves if they are already"""
    if hits.shape[0] < 2 or _is_in_text_order(hits):
        return hits
    return hits[_text_order_rows(hits, cooc_slice)]


@numba.jit(nopython=True, cache=True, nogil=True)
def _append_in_text_order(out, n_out, hits, cooc_slice):
    """_append of hits in the order of the text (see _text_order), put in out in that order"""
    n = hits.shape[0]
    if n < 2 or _is_in_text_order(hits):
        return _append(out, n_out, hits)
    order = _text_order_rows(hits, cooc_slice)
    out = _room(out, n_out, n)
    for i in range(n):
        out[n_out + i] = hits[order[i]]
    return out, n_out + n


@numba.jit(nopython=True, cache=True, nogil=True)
def _one_group_docs(lay, group_start, cursors, heaps, state, rare, starts, division_ids, corpus_docs, whole_docs,
                    corpus_rows, depth_starts, out, want):
    """The hits of the forms of a word in the documents from state[0] on, by byte offset in each (only those in the
    corpus if any), put in out (grown if need be) until there are want: returns out, the number of hits in it, and
    whether no document is left (a document's rows may be all it has: some documents have none in the corpus)."""
    n_out = 0
    while True:
        doc = _next_doc(lay, group_start, cursors, heaps, state, rare, starts, corpus_docs)
        if doc < 0:
            return out, n_out, True
        state[0] = doc + 1
        in_part = len(corpus_rows) > 0 and not _whole_doc(doc, whole_docs)
        out, n_out = _group_doc_rows(
            lay, cursors, heaps, state, 0, group_start[0], doc, starts, division_ids, corpus_rows, depth_starts,
            in_part, out, n_out
        )
        if n_out >= want:
            return out, n_out, False


@numba.jit(nopython=True, cache=True, nogil=True)
def _two_groups_docs(lay, group_start, cursors, heaps, state, rare, starts, division_ids, corpus_docs, whole_docs,
                     corpus_rows, depth_starts, out, want, cooc_slice, cooc_order, max_distance, exact_distance, dedup,
                     keys1, refs1, f1, first1, keys2, refs2, f2, first2):
    """The hits of a search of two word groups (see _cooc_match_doc_two_groups) in the documents from state[0] on, in
    the order of the text, put in out (grown if need be) until there are want: returns out, the number of hits in it,
    whether no document is left, and the hits of each group in the last document. A document's are made a part at a
    time, text objects that fill what room out has left: where the next part starts is state[-1] (-1 for the next
    document), the hits of each group keys1, refs1, f1, first1 and keys2... (see the comment above _Forms)."""
    n_out = 0
    while True:
        if state[-1] < 0:
            doc = _next_doc(lay, group_start, cursors, heaps, state, rare, starts, corpus_docs)
            if doc < 0:
                return out, n_out, True, keys1, refs1, f1, first1, keys2, refs2, f2, first2
            state[0] = doc + 1
            in_part = len(corpus_rows) > 0 and not _whole_doc(doc, whole_docs)
            keys1, refs1, f1, first1 = _group_doc_hits(
                lay, cursors, heaps, state, 0, group_start[0], doc, starts, division_ids, corpus_rows, depth_starts,
                in_part, True
            )
            keys2, refs2, f2, first2 = _group_doc_hits(
                lay, cursors, heaps, state, 1, group_start[1], doc, starts, division_ids, corpus_rows, depth_starts,
                in_part, True
            )
            state[-1] = 0
        hits, next_part = _cooc_match_doc_two_groups(
            lay, division_ids, keys1, refs1, f1, first1, keys2, refs2, f2, first2, cooc_slice, cooc_order,
            max_distance, exact_distance, dedup, state[-1], len(out) - n_out
        )
        state[-1] = next_part
        if hits.shape[0]:
            out, n_out = _append_in_text_order(out, n_out, hits, cooc_slice)
        if n_out >= want:
            return out, n_out, False, keys1, refs1, f1, first1, keys2, refs2, f2, first2


@numba.jit(nopython=True, cache=True, nogil=True)
def _n_groups_docs(lay, group_start, cursors, heaps, state, rare, starts, division_ids, corpus_docs, whole_docs,
                   corpus_rows, depth_starts, out, want, cooc_slice, cooc_order, max_distance, exact_distance,
                   phrase_next, phrase_words, dedup, common, sizes):
    """The hits of a search of N word groups (see _process_n_groups_numba) in the documents from state[0] on, in the
    order of the text, put in out (grown if need be) until there are want: returns out, the number of hits in it,
    whether no document is left, and the hits of the last document in the sentences of all groups (see
    _common_sentence_hits). A document's are made a part at a time, as in _two_groups_docs: from sentence state[-1]
    of common and sizes."""
    n_groups = len(group_start) - 1
    n_out = 0
    offsets = np.empty(n_groups, dtype=np.int64)
    while True:
        if state[-1] < 0:
            doc = _next_doc(lay, group_start, cursors, heaps, state, rare, starts, corpus_docs)
            if doc < 0:
                return out, n_out, True, common, sizes
            state[0] = doc + 1
            in_part = len(corpus_rows) > 0 and not _whole_doc(doc, whole_docs)
            group_hits = [
                _group_doc_hits(
                    lay, cursors, heaps, state, g, group_start[g], doc, starts, division_ids, corpus_rows,
                    depth_starts, in_part, True
                )
                for g in range(n_groups)
            ]
            common, _, sizes, _ = _common_sentence_hits(group_hits, cooc_slice, lay, division_ids)
            state[-1] = 0
        n_sentences = sizes.shape[1]
        offsets[0] = 0
        for g in range(1, n_groups):
            offsets[g] = offsets[g - 1] + sizes[g - 1].sum()
        if max_distance > 0:
            hits, next_part = _process_n_groups_within(
                common, sizes, offsets, n_groups, n_sentences, cooc_order, max_distance, exact_distance, phrase_next,
                phrase_words, dedup, state[-1], len(out) - n_out
            )
        else:
            hits, next_part = _process_n_groups_numba(
                common, sizes, offsets, n_groups, n_sentences, cooc_order, max_distance, exact_distance, phrase_next,
                phrase_words, dedup, state[-1], len(out) - n_out
            )
        state[-1] = next_part
        if hits.shape[0]:
            out, n_out = _append_in_text_order(out, n_out, hits, cooc_slice)
        if n_out >= want:
            return out, n_out, False, common, sizes


@numba.jit(nopython=True, cache=True, nogil=True)
def _phrase_docs(lay, group_start, cursors, heaps, state, rare, starts, division_ids, corpus_docs, whole_docs,
                 corpus_rows, depth_starts, out, want):
    """The phrases of the word groups (see _phrase_match_doc) in the documents from state[0] on, put in out (grown if
    need be) until there are want: returns out, the number of hits in it, and whether no document is left.

    The rarest group's hits in a document are gone through; those of the others are only looked in, so they are
    looked in form by form, in the index, rather than merged (which copies all of them). Not in documents only part
    of which is in the corpus: each group's hits there are those in it, merged (see _group_doc_hits)."""
    n_groups = len(group_start) - 1
    out_cols = ROW_COLUMNS + 2 * (n_groups - 1)
    n_out = 0
    n_forms = np.zeros(n_groups, np.int64)
    # each group's runs (one a form at most): the address of their keys and of their references (0: none), their
    # number of hits, and the form and first hit of those without references
    runs = np.zeros((5, lay.shape[1]), np.int64)
    group_runs = np.zeros(n_groups + 1, np.int64)
    # the hits runs are in, if not the index's: kept until the next document
    kept = [(_no_refs(), _no_refs())]
    while True:
        doc = _next_doc(lay, group_start, cursors, heaps, state, rare, starts, corpus_docs)
        if doc < 0:
            return out, n_out, True
        state[0] = doc + 1
        in_part = len(corpus_rows) > 0 and not _whole_doc(doc, whole_docs)
        kept.clear()
        for g in range(n_groups):
            group_runs[g + 1] = group_runs[g]
            base = group_start[g]
            if g == rare or in_part:
                keys, refs, f, first = _group_doc_hits(
                    lay, cursors, heaps, state, g, base, doc, starts, division_ids, corpus_rows, depth_starts, in_part
                )
                kept.append((keys, refs))
                k = group_runs[g + 1]
                runs[0, k] = keys.ctypes.data
                runs[1, k] = refs.ctypes.data if len(refs) else 0
                runs[2, k] = len(keys)
                runs[3, k] = f
                runs[4, k] = first
                group_runs[g + 1] += 1
            else:
                n_forms[g], _ = _doc_forms(lay, cursors, heaps, state, g, base, doc, starts)
                for j in range(n_forms[g]):
                    f = heaps[2, base + j]
                    k = group_runs[g + 1]
                    runs[0, k] = lay[1, f] + 8 * cursors[f]
                    runs[1, k] = 0
                    runs[2, k] = heaps[3, base + j] - cursors[f]
                    runs[3, k] = f
                    runs[4, k] = cursors[f]
                    group_runs[g + 1] += 1
        hits = _phrase_match_doc(runs, group_runs, rare, out_cols, lay, division_ids)
        if not in_part:
            for g in range(n_groups):
                if g != rare:
                    _past_doc(lay, cursors, heaps, state, g, group_start[g], n_forms[g], starts, doc)
        if hits.shape[0]:
            out, n_out = _append(out, n_out, hits)
            if n_out >= want:
                return out, n_out, False


# ── Matching kernels ──────────────────────────────────────────────────────────


@numba.jit(nopython=True, cache=True, nogil=True)
def _ref_field(lay, ref, k):
    """Field k (see hits.FIELDS) of the hit a reference is to"""
    return field_at(lay, np.int64(ref >> REF_SHIFT), np.int64(ref & REF_MASK), k)


@numba.jit(nopython=True, cache=True, nogil=True)
def _write_ref_row(out, r, division_ids, lay, ref):
    """The hitlist row of the hit a reference is to in out[r]"""
    write_row_at(out, r, division_ids, lay, np.int64(ref >> REF_SHIFT), np.int64(ref & REF_MASK))


@numba.jit(nopython=True, cache=True, nogil=True)
def _compare_sentences(hits_a, i, hits_b, j, n_cols):
    """-1, 0 or 1 as the text object (first n_cols ids) of hits_a[i] is before, the same as or after that of
    hits_b[j]"""
    for c in range(n_cols):
        if hits_a[i, c] < hits_b[j, c]:
            return -1
        if hits_a[i, c] > hits_b[j, c]:
            return 1
    return 0


@numba.jit(nopython=True, cache=True, nogil=True)
def _object_id(lay, keys, refs, f, first, i, cooc_slice):
    """The text object of hit i of a document's hits of a group, as a number in the order of the text: its sentence's
    row (cooc_slice 6), or its division << 32 | its para (5, a paragraph)"""
    if cooc_slice >= 6:
        return keys[i] >> ROW_SHIFT
    form, index = _hit(refs, f, first, i)
    return (field_at(lay, form, index, DIVISION) << S32) | field_at(lay, form, index, PARA)


@numba.jit(nopython=True, cache=True, nogil=True)
def _object_end(lay, keys, refs, f, first, start, cooc_slice):
    """The first of a document's hits of a group from start past the text object of hit start"""
    if cooc_slice >= 6:
        return _seek(keys, start + 1, ((keys[start] >> ROW_SHIFT) + np.uint64(1)) << ROW_SHIFT)
    o = _object_id(lay, keys, refs, f, first, start, cooc_slice)
    end = start + 1
    while end < keys.shape[0] and _object_id(lay, keys, refs, f, first, end, cooc_slice) == o:
        end += 1
    return end


@numba.jit(nopython=True, cache=True, nogil=True)
def _objects_from(lay, keys, refs, f, first, start, o, cooc_slice):
    """The first of a document's hits of a group from start whose text object is o or after it"""
    if cooc_slice >= 6:
        return _seek(keys, start, o << ROW_SHIFT)
    while start < keys.shape[0] and _object_id(lay, keys, refs, f, first, start, cooc_slice) < o:
        start += 1
    return start


@numba.jit(nopython=True, cache=True, nogil=True)
def _common_sentence_hits(group_hits, cooc_slice, lay, division_ids):
    """The hits of each group in the text objects (sentences: their first cooc_slice ids) where every group has hits.

    group_hits has the hits of a document of each group (see the comment above _Forms), each group's in text order.
    Returns their rows group after group, the offset of each group, the number of hits of each group in each common
    sentence (groups x sentences), and the number of sentences, as _process_n_groups_numba takes them. A group's hits
    its form is to skip (see _doc_skips) are left out: a sentence where they are all a group has isn't common."""
    n_groups = len(group_hits)
    in_sentence = cooc_slice >= 6  # (a sentence's hits: those of its row, found from the keys)
    # Each group's keys, references, form and first hit, read at their addresses (an array of a list is counted each
    # time it is read)
    places = np.empty((6, n_groups), dtype=np.int64)
    skipping = False  # (whether some group has hits to skip: only then looked for)
    for g in range(n_groups):
        keys, refs, f, first = group_hits[g]
        places[0, g], places[1, g] = keys.ctypes.data, keys.shape[0]
        places[2, g], places[3, g] = refs.ctypes.data, refs.shape[0]
        places[4, g], places[5, g] = f, first
        j, end_j = _doc_skips(lay, refs, f, first, keys.shape[0])
        skipping = skipping or end_j > j
    pos = np.zeros(n_groups, dtype=np.int64)
    end = places[1].copy()
    most = end.min()  # no more common sentences than the hits of the group with the fewest
    run_start = np.empty((n_groups, most), dtype=np.int64)
    run_length = np.empty((n_groups, most), dtype=np.int64)
    run_kept = run_length if not skipping else np.empty((n_groups, most), dtype=np.int64)  # (but those to skip)
    n_sentences = 0
    exhausted = most == 0
    while not exhausted:
        lead_object = np.uint64(0)  # the furthest next object: the groups catch up with it
        for g in range(n_groups):
            keys, refs = _keys_at(places[0, g], end[g]), _keys_at(places[2, g], places[3, g])
            if in_sentence:
                o = keys[pos[g]] >> ROW_SHIFT
            else:
                o = _object_id(lay, keys, refs, places[4, g], places[5, g], pos[g], cooc_slice)
            lead_object = max(lead_object, o)
        same = True
        for g in range(n_groups):
            keys, refs = _keys_at(places[0, g], end[g]), _keys_at(places[2, g], places[3, g])
            if in_sentence:
                pos[g] = _seek(keys, pos[g], lead_object << ROW_SHIFT)
            else:
                pos[g] = _objects_from(lay, keys, refs, places[4, g], places[5, g], pos[g], lead_object, cooc_slice)
            if pos[g] == end[g]:
                exhausted = True
                break
            if in_sentence:
                o = keys[pos[g]] >> ROW_SHIFT
            else:
                o = _object_id(lay, keys, refs, places[4, g], places[5, g], pos[g], cooc_slice)
            if o != lead_object:
                same = False
        if exhausted or not same:
            continue
        for g in range(n_groups):
            keys, refs = _keys_at(places[0, g], end[g]), _keys_at(places[2, g], places[3, g])
            start = pos[g]
            if in_sentence:
                pos[g] = _seek(keys, start + 1, (lead_object + np.uint64(1)) << ROW_SHIFT)
            else:
                pos[g] = _object_end(lay, keys, refs, places[4, g], places[5, g], start, cooc_slice)
            run_start[g, n_sentences] = start
            run_length[g, n_sentences] = pos[g] - start
            if pos[g] == end[g]:
                exhausted = True
        if skipping:
            common_one = True
            for g in range(n_groups):
                start, n = run_start[g, n_sentences], run_length[g, n_sentences]
                f, first = places[4, g], places[5, g]
                if places[3, g] == 0 and lay[5, f] > 0:
                    n -= skips_from(lay, f, first + start + n) - skips_from(lay, f, first + start)
                run_kept[g, n_sentences] = n
                common_one = common_one and n > 0
            if not common_one:
                continue
        n_sentences += 1
    offsets = np.empty(n_groups, dtype=np.int64)
    sizes = np.empty((n_groups, n_sentences), dtype=np.int64)
    n_rows = 0
    for g in range(n_groups):
        offsets[g] = n_rows
        for k in range(n_sentences):
            sizes[g, k] = run_kept[g, k]
            n_rows += run_kept[g, k]
    common = np.empty((n_rows, ROW_COLUMNS), dtype=np.uint32)
    row = 0
    for g in range(n_groups):
        refs, f, first = _keys_at(places[2, g], places[3, g]), places[4, g], places[5, g]
        for k in range(n_sentences):
            start, n = run_start[g, k], run_length[g, k]
            if len(refs) == 0:  # (those of one form: block after block, but those to skip)
                row = rows_at(lay, f, first + start, first + start + n, division_ids, common, row)
            else:
                for i in range(start, start + n):
                    _write_row(common, row + i - start, division_ids, lay, refs, f, first, i)
                row += n
    return common, offsets, sizes, n_sentences


@numba.jit(nopython=True, cache=True, nogil=True)
def _is_in_text_order(hits):
    """Whether each hit follows the previous one, by the bytes of its words (numba: called once a document)."""
    for i in range(1, hits.shape[0]):
        for c in range(8, hits.shape[1], 2):
            if hits[i, c] > hits[i - 1, c]:
                break
            if hits[i, c] < hits[i - 1, c]:
                return False
    return True


def _groups_overlap(word_groups):
    """Whether a word of the text can be a hit of two query groups: only then can an unordered search make the same hit
    twice (from the same words taken by the groups in another order). In order, the position order decides."""
    return any(set(a) & set(b) for i, a in enumerate(word_groups) for b in word_groups[i + 1:])


@numba.jit(nopython=True, cache=True, nogil=True)
def _drop_repeated_rows(output, start, end):
    """Remove from output[start:end] the rows equal to an earlier one of that range, keeping the order of the others;
    return the range's new end. By sorting a hash of the rows: O(n log n), where comparing each row with all earlier
    ones took hours for a sentence with hundreds of hits of each query group."""
    n = end - start
    if n < 2:
        return end
    n_cols = output.shape[1]
    hashes = np.empty(n, dtype=np.uint64)
    for i in range(n):
        h = np.uint64(14695981039346656037)  # FNV-1a
        for c in range(n_cols):
            h = (h ^ np.uint64(output[start + i, c])) * np.uint64(1099511628211)
        hashes[i] = h
    order = np.argsort(hashes, kind="mergesort")  # stable: rows of equal hash in their order
    keep = np.ones(n, dtype=np.bool_)
    i = 0
    while i < n:
        j = i + 1
        while j < n and hashes[order[j]] == hashes[order[i]]:
            j += 1
        for a in range(i, j):
            if not keep[order[a]]:
                continue
            for b in range(a + 1, j):
                if keep[order[b]]:
                    same = True
                    for c in range(n_cols):
                        if output[start + order[a], c] != output[start + order[b], c]:
                            same = False
                            break
                    if same:
                        keep[order[b]] = False
        i = j
    kept = start
    for i in range(n):
        if keep[i]:
            if kept != start + i:
                output[kept] = output[start + i]
            kept += 1
    return kept


@numba.jit(nopython=True, cache=True, nogil=True)
def _phrases_together(all_hits, sent_starts, indices, positions, phrase_next, n_groups):
    """Whether the words of each phrase of a combination of hits are next to each other, in order, in the same
    sentence (see _process_n_groups_numba)."""
    for g in range(n_groups - 1):
        if phrase_next[g]:
            if positions[g + 1] != positions[g] + 1:
                return False
            hit_a = sent_starts[g] + indices[g]
            hit_b = sent_starts[g + 1] + indices[g + 1]
            for c in range(6):
                if all_hits[hit_a, c] != all_hits[hit_b, c]:
                    return False
    return True


@numba.jit(nopython=True, cache=True, nogil=True)
def _sentence_starts(all_sizes, group_offsets, n_groups, first_sentence):
    """Where the hits of each group in sentence first_sentence start in all_hits (see _process_n_groups_numba)"""
    group_pos = np.zeros(n_groups, dtype=np.int64)
    for g in range(n_groups):
        group_pos[g] = group_offsets[g]
        for k in range(first_sentence):
            group_pos[g] += all_sizes[g, k]
    return group_pos


@numba.jit(nopython=True, cache=True, nogil=True)
def _process_n_groups_numba(all_hits, all_sizes, group_offsets, n_groups, n_sentences,
                            cooc_order, max_distance, exact_distance, phrase_next, phrase_words, dedup,
                            first_sentence, room):
    """Process N word groups using Numba with odometer-style iteration.

    From sentence first_sentence, and only the sentences whose combinations make room hits at most (one at least):
    returns the hits, and the sentence to start from for the next ones, -1 if there are none.

    Args:
        all_hits: Concatenated hits array (total_hits x 9)
        all_sizes: 2D array of sizes (n_groups x n_sentences)
        group_offsets: Starting offset for each group in all_hits (n_groups,)
        n_groups: Number of word groups
        n_sentences: Number of sentences to process
        cooc_order: Whether to enforce query order
        max_distance: Maximum word distance (0 = no limit)
        exact_distance: If True, distance must equal max_distance
        phrase_next: For each group, whether the next one is the next word of the same phrase (n_groups,), or None
        phrase_words: The number of words of the phrases after their first: a phrase is one word for the distance
        dedup: Whether the same hit can come out twice (see _groups_overlap)

    Returns:
        Output array of valid hits, and the next sentence
    """
    # Calculate output row size: 9 + 2*(n_groups-1)
    out_cols = 9 + 2 * (n_groups - 1)

    # Estimate max output size (will trim later)
    max_output = 0
    last_sentence = first_sentence
    while last_sentence < n_sentences:
        combo_count = 1
        for g in range(n_groups):
            combo_count *= all_sizes[g, last_sentence]
        if max_output > 0 and max_output + combo_count > room:
            break
        max_output += combo_count
        last_sentence += 1
    next_sentence = last_sentence if last_sentence < n_sentences else -1

    if max_output == 0:
        return np.empty((0, out_cols), dtype=np.uint32), next_sentence

    output = np.empty((max_output, out_cols), dtype=np.uint32)
    out_idx = 0

    # Track current position in each group's hits
    group_pos = _sentence_starts(all_sizes, group_offsets, n_groups, first_sentence) - group_offsets

    # Arrays for current sentence processing
    indices = np.zeros(n_groups, dtype=np.int64)
    positions = np.zeros(n_groups, dtype=np.int64)
    sorted_indices = np.zeros(n_groups, dtype=np.int64)

    for sent_idx in range(first_sentence, last_sentence):
        # Get sizes for this sentence
        sent_sizes = np.empty(n_groups, dtype=np.int64)
        sent_starts = np.empty(n_groups, dtype=np.int64)
        total_combos = 1

        for g in range(n_groups):
            sent_sizes[g] = all_sizes[g, sent_idx]
            sent_starts[g] = group_offsets[g] + group_pos[g]
            total_combos *= sent_sizes[g]
            group_pos[g] += sent_sizes[g]

        if total_combos == 0:
            continue

        sentence_start = out_idx

        # Reset indices for odometer
        for g in range(n_groups):
            indices[g] = 0

        # Iterate through all combinations
        for _ in range(total_combos):
            # Get positions for current combination
            for g in range(n_groups):
                hit_idx = sent_starts[g] + indices[g]
                positions[g] = all_hits[hit_idx, 7]

            valid = True

            if cooc_order:
                # Check that the positions are in query order
                for g in range(n_groups - 1):
                    if positions[g] >= positions[g + 1]:
                        valid = False
                        break
            else:
                # Unordered: just check for duplicate positions
                for g in range(n_groups):
                    for g2 in range(g + 1, n_groups):
                        if positions[g] == positions[g2]:
                            valid = False
                            break
                    if not valid:
                        break

            # (None without phrases: numba then compiles this kernel without this check, which slows it down)
            if valid and phrase_next is not None:
                valid = _phrases_together(all_hits, sent_starts, indices, positions, phrase_next, n_groups)

            if valid and max_distance > 0:
                # Find min and max position
                min_pos = positions[0]
                max_pos = positions[0]
                for g in range(1, n_groups):
                    if positions[g] < min_pos:
                        min_pos = positions[g]
                    if positions[g] > max_pos:
                        max_pos = positions[g]

                span = max_pos - min_pos - phrase_words
                if exact_distance:
                    if span != max_distance:
                        valid = False
                else:
                    if span > max_distance:
                        valid = False

            if valid:
                # Sort hits by position for output
                # Simple insertion sort since n_groups is small
                for g in range(n_groups):
                    sorted_indices[g] = g

                for i in range(1, n_groups):
                    key_pos = positions[sorted_indices[i]]
                    key_idx = sorted_indices[i]
                    j = i - 1
                    while j >= 0 and positions[sorted_indices[j]] > key_pos:
                        sorted_indices[j + 1] = sorted_indices[j]
                        j -= 1
                    sorted_indices[j + 1] = key_idx

                # Build output row
                row = np.empty(out_cols, dtype=np.uint32)

                # First word: all 9 columns
                first_g = sorted_indices[0]
                first_hit_idx = sent_starts[first_g] + indices[first_g]
                for c in range(9):
                    row[c] = all_hits[first_hit_idx, c]

                # Remaining words: columns 7-8 only
                col = 9
                for g_idx in range(1, n_groups):
                    g = sorted_indices[g_idx]
                    hit_idx = sent_starts[g] + indices[g]
                    row[col] = all_hits[hit_idx, 7]
                    row[col + 1] = all_hits[hit_idx, 8]
                    col += 2

                output[out_idx] = row
                out_idx += 1

            # Increment odometer
            for g in range(n_groups - 1, -1, -1):
                indices[g] += 1
                if indices[g] < sent_sizes[g]:
                    break
                indices[g] = 0

        if dedup:
            out_idx = _drop_repeated_rows(output, sentence_start, out_idx)

    return output[:out_idx], next_sentence


@numba.jit(nopython=True, cache=True, nogil=True)
def _first_after(all_hits, start, by_position, size, position):
    """The index in by_position (the indices of size hits from start, by position) of the first hit after position"""
    low, high = 0, size
    while low < high:
        middle = (low + high) // 2
        if all_hits[start + by_position[middle], 7] <= position:
            low = middle + 1
        else:
            high = middle
    return low


@numba.jit(nopython=True, cache=True, nogil=True)
def _process_n_groups_within(all_hits, all_sizes, group_offsets, n_groups, n_sentences, cooc_order, max_distance,
                             exact_distance, phrase_next, phrase_words, dedup, first_sentence, room):
    """_process_n_groups_numba for searches within max_distance (or at exactly it): the same hits, in the same order,
    but trying only the combinations of hits within the distance of their first word, rather than all, which in long
    sentences are too many to try or to make room for (two sentences of chinese_classics have 10^11): each hit of each
    group with the hits of the other groups after it within the distance. The hits of a sentence are then put in the
    order of the combinations of all, by the index of each group's hit. From sentence first_sentence, until room hits
    are made, at the end of a sentence: returns them, and the sentence to start from for the next ones, -1 if none."""
    out_cols = 9 + 2 * (n_groups - 1)
    output = np.empty((64, out_cols), dtype=np.uint32)
    combos = np.empty((64, n_groups), dtype=np.int64)  # each hit's index in the sentence's hits of each group
    out_idx = 0
    reach = max_distance + phrase_words  # how far after the first word the last can be
    group_pos = _sentence_starts(all_sizes, group_offsets, n_groups, first_sentence) - group_offsets
    sent_sizes = np.empty(n_groups, dtype=np.int64)
    sent_starts = np.empty(n_groups, dtype=np.int64)
    indices = np.zeros(n_groups, dtype=np.int64)
    positions = np.zeros(n_groups, dtype=np.int64)
    sorted_indices = np.zeros(n_groups, dtype=np.int64)
    low = np.zeros(n_groups, dtype=np.int64)
    high = np.zeros(n_groups, dtype=np.int64)
    current = np.zeros(n_groups, dtype=np.int64)

    for sent_idx in range(first_sentence, n_sentences):
        if out_idx >= room and sent_idx > first_sentence:  # (one sentence at least, whatever the room)
            return output[:out_idx], sent_idx
        longest = 0
        for g in range(n_groups):
            sent_sizes[g] = all_sizes[g, sent_idx]
            sent_starts[g] = group_offsets[g] + group_pos[g]
            group_pos[g] += sent_sizes[g]
            longest = max(longest, sent_sizes[g])
        if sent_sizes.min() == 0:
            continue
        # each group's hits by position: they are by byte offset, which two words share where a contraction is split
        by_position = np.empty((n_groups, longest), dtype=np.int64)
        for g in range(n_groups):
            for i in range(sent_sizes[g]):  # insertion sort: stable, and quick for hits nearly in order
                j = i - 1
                while j >= 0 and all_hits[sent_starts[g] + by_position[g, j], 7] > all_hits[sent_starts[g] + i, 7]:
                    by_position[g, j + 1] = by_position[g, j]
                    j -= 1
                by_position[g, j + 1] = i
        sentence_start = out_idx

        for first in range(n_groups):  # the group of the first word
            if cooc_order and first > 0:
                break  # in query order, it is the first group's
            for k in range(sent_sizes[first]):
                first_position = all_hits[sent_starts[first] + k, 7]
                found = True
                for g in range(n_groups):
                    if g != first:
                        low[g] = _first_after(all_hits, sent_starts[g], by_position[g], sent_sizes[g], first_position)
                        high[g] = _first_after(
                            all_hits, sent_starts[g], by_position[g], sent_sizes[g], first_position + reach
                        )
                        if low[g] == high[g]:
                            found = False
                            break
                        current[g] = low[g]
                if not found:
                    continue
                while True:
                    for g in range(n_groups):
                        indices[g] = k if g == first else by_position[g, current[g]]
                        positions[g] = all_hits[sent_starts[g] + indices[g], 7]

                    # (as in _process_n_groups_numba)
                    valid = True
                    if cooc_order:
                        for g in range(n_groups - 1):
                            if positions[g] >= positions[g + 1]:
                                valid = False
                                break
                    else:
                        for g in range(n_groups):
                            for g2 in range(g + 1, n_groups):
                                if positions[g] == positions[g2]:
                                    valid = False
                                    break
                            if not valid:
                                break
                    if valid and phrase_next is not None:
                        valid = _phrases_together(all_hits, sent_starts, indices, positions, phrase_next, n_groups)
                    if valid:
                        min_pos = positions[0]
                        max_pos = positions[0]
                        for g in range(1, n_groups):
                            if positions[g] < min_pos:
                                min_pos = positions[g]
                            if positions[g] > max_pos:
                                max_pos = positions[g]
                        span = max_pos - min_pos - phrase_words
                        if exact_distance:
                            if span != max_distance:
                                valid = False
                        else:
                            if span > max_distance:
                                valid = False

                    if valid:
                        for g in range(n_groups):
                            sorted_indices[g] = g
                        for i in range(1, n_groups):
                            key_pos = positions[sorted_indices[i]]
                            key_idx = sorted_indices[i]
                            j = i - 1
                            while j >= 0 and positions[sorted_indices[j]] > key_pos:
                                sorted_indices[j + 1] = sorted_indices[j]
                                j -= 1
                            sorted_indices[j + 1] = key_idx
                        if out_idx == output.shape[0]:
                            grown = np.empty((2 * out_idx, out_cols), dtype=np.uint32)
                            grown[:out_idx] = output[:out_idx]
                            output = grown
                            grown_combos = np.empty((2 * out_idx, n_groups), dtype=np.int64)
                            grown_combos[:out_idx] = combos[:out_idx]
                            combos = grown_combos
                        first_hit_idx = sent_starts[sorted_indices[0]] + indices[sorted_indices[0]]
                        for c in range(9):
                            output[out_idx, c] = all_hits[first_hit_idx, c]
                        col = 9
                        for g_idx in range(1, n_groups):
                            g = sorted_indices[g_idx]
                            hit_idx = sent_starts[g] + indices[g]
                            output[out_idx, col] = all_hits[hit_idx, 7]
                            output[out_idx, col + 1] = all_hits[hit_idx, 8]
                            col += 2
                        for g in range(n_groups):
                            combos[out_idx, g] = indices[g]
                        out_idx += 1

                    g = n_groups - 1  # the next combination of the hits within the distance
                    while g >= 0:
                        if g != first:
                            current[g] += 1
                            if current[g] < high[g]:
                                break
                            current[g] = low[g]
                        g -= 1
                    if g < 0:
                        break

        n = out_idx - sentence_start
        if n > 1:  # in the order of the combinations of all: by the index of each group's hit, the last's first
            order = np.arange(n)
            keys = np.empty(n, dtype=np.int64)
            for g in range(n_groups - 1, -1, -1):
                for i in range(n):
                    keys[i] = combos[sentence_start + order[i], g]
                order = order[np.argsort(keys, kind="mergesort")]
            output[sentence_start:out_idx] = output[sentence_start:out_idx][order]
        if dedup:
            out_idx = _drop_repeated_rows(output, sentence_start, out_idx)

    return output[:out_idx], -1


@numba.jit(nopython=True, cache=True, nogil=True)
def _run_hit(runs, k, i):
    """Where hit i of run k (see _phrase_docs) is: its form and its index there"""
    if runs[1, k] == 0:
        return runs[3, k], runs[4, k] + i
    ref = _keys_at(runs[1, k] + 8 * i, 1)[0]
    return np.int64(ref >> REF_SHIFT), np.int64(ref & REF_MASK)


@numba.jit(nopython=True, cache=True, nogil=True)
def _phrase_match_doc(runs, group_runs, rare_group_idx, out_cols, lay, division_ids):
    """The phrases of a document: hits of each group in a sentence, one after the other, in order.

    Each group's hits in the document are in runs (see _phrase_docs), those of group g from group_runs[g] to
    group_runs[g + 1]: the rarest group's in one, the others' in one, or one a form (whose hit of a word is the same
    as any other's). For each hit of the rarest group, the position of each other group's word follows, and a search
    of its keys (by sentence and position) finds it. A hit has the 9 columns of the first word's hit, then the
    position and byte offset of each other's; one hit is kept of identical ones in a row (of a word under several of
    its group's keys). Those runs straight from the index don't have the hits their form is to skip (see
    hits.set_skips)."""
    n_groups = len(group_runs) - 1
    rare_run = group_runs[rare_group_idx]
    rare_keys = _keys_at(runs[0, rare_run], runs[2, rare_run])
    n_rare = len(rare_keys)
    if n_rare == 0:
        return np.empty((0, out_cols), dtype=np.uint32)
    max_out = n_rare
    output = np.empty((max_out, out_cols), dtype=np.uint32)
    out_idx = 0
    prev_row = np.zeros(out_cols, dtype=np.uint32)
    have_prev = False
    matched_runs = np.empty(n_groups, dtype=np.int64)
    matched_indices = np.empty(n_groups, dtype=np.int64)
    row = np.empty((1, out_cols), dtype=np.uint32)
    cursors = np.zeros(group_runs[n_groups], dtype=np.int64)  # each run's

    for r in range(n_rare):
        rare_pos = np.int64(rare_keys[r] & POS_MASK)  # word position within sentence
        if rare_pos < rare_group_idx:
            continue  # the phrase would start before the sentence
        word0_key = rare_keys[r] - np.uint64(rare_group_idx)  # (the key of the phrase's first word)

        all_found = True
        for g in range(n_groups):
            if g == rare_group_idx:
                matched_runs[g] = rare_run
                matched_indices[g] = r
                continue
            found = False
            key = word0_key + np.uint64(g)
            for k in range(group_runs[g], group_runs[g + 1]):
                keys = _keys_at(runs[0, k], runs[2, k])
                # the words of later phrases come later: look from where the last phrase's was looked for
                at = _seek(keys, cursors[k], key)
                cursors[k] = at
                if at < len(keys) and keys[at] == key:
                    if runs[1, k] == 0 and _skipped(lay, runs[3, k], runs[4, k] + at):  # (straight from the index)
                        continue
                    matched_runs[g] = k
                    matched_indices[g] = at
                    found = True
                    break
            if not found:
                all_found = False
                break
        if not all_found:
            continue

        form, index = _run_hit(runs, matched_runs[0], matched_indices[0])
        write_row_at(row, 0, division_ids, lay, form, index)
        col = ROW_COLUMNS
        for g in range(1, n_groups):
            form, index = _run_hit(runs, matched_runs[g], matched_indices[g])
            row[0, col] = np.uint32(key_at(lay, form, index) & POS_MASK)  # word position
            row[0, col + 1] = np.uint32(field_at(lay, form, index, BYTE))  # byte offset
            col += 2

        if have_prev:
            is_dup = True
            for c in range(out_cols):
                if row[0, c] != prev_row[c]:
                    is_dup = False
                    break
            if is_dup:
                continue

        if out_idx >= max_out:
            max_out *= 2
            grown = np.empty((max_out, out_cols), dtype=np.uint32)
            grown[:out_idx] = output[:out_idx]
            output = grown
        for c in range(out_cols):
            output[out_idx, c] = row[0, c]
            prev_row[c] = row[0, c]
        have_prev = True
        out_idx += 1

    return output[:out_idx]


@numba.jit(nopython=True, cache=True, nogil=True, inline="always")
def _rows_into(buffer, lay, division_ids, keys, refs, f, first, start, end, in_sentence):
    """The rows of hits start to end of a document's hits of a group (from its first) in buffer, which has room for
    them, from its first row. in_sentence, they are hits of a sentence: only their page, position and byte offset
    (columns 6 to 8), the others those of the sentence."""
    if not in_sentence:
        if len(refs) == 0:  # (those of one form: block after block)
            rows_at(lay, f, first + start, first + end, division_ids, buffer, 0)
        else:
            for i in range(start, end):
                _write_row(buffer, i - start, division_ids, lay, refs, f, first, i)
        return
    if len(refs) == 0:
        locations_at(lay, f, first + start, first + end, buffer, 0)
    else:
        for i in range(start, end):
            form, index = _hit(refs, f, first, i)
            buffer[i - start, 6] = np.uint32(field_at(lay, form, index, PAGE))
            buffer[i - start, 7] = np.uint32(keys[i] & POS_MASK)
            buffer[i - start, 8] = np.uint32(field_at(lay, form, index, BYTE))


@numba.jit(nopython=True, cache=True, nogil=True)
def _is_pair(scan_key, other_key, scan_is_w1, cooc_order, max_distance, exact_distance):
    """Whether a hit of each group in a text object (their keys; the first of the group gone through, see
    _cooc_match_doc_two_groups) make a pair"""
    scan_pos, other_pos = np.int64(scan_key & POS_MASK), np.int64(other_key & POS_MASK)
    if scan_pos == other_pos or (cooc_order and (scan_pos > other_pos) == scan_is_w1):
        return False
    if max_distance > 0:
        distance = abs(scan_pos - other_pos)
        if distance > max_distance or (exact_distance and distance != max_distance):
            return False
    return True


@numba.jit(nopython=True, cache=True, nogil=True)
def _cooc_match_doc_two_groups(
    lay, division_ids, keys1, refs1, f1, first1, keys2, refs2, f2, first2, cooc_slice, cooc_order, max_distance,
    exact_distance, dedup, start, room
):
    """The pairs of a hit of each of two word groups (their hits in a document, see the comment above _Forms, each by
    byte offset) in a text object (their first cooc_slice ids: 6 a sentence, 5 a paragraph): with cooc_order, group 0's
    first; with max_distance, at most that many words apart (with exact_distance, exactly); with dedup, each once (see
    _groups_overlap). The text objects of the group with fewer hits are gone through, the other's hits in each found by
    search: from the hit start of that group (that of a text object), until room pairs are made, at the end of a text
    object. Returns the pairs, each the hit of its earlier word, then the position and byte offset of the later one,
    and where to start for the next ones, -1 if there are none. The rows of a text object's hits are made once, if it
    has pairs (in a sentence, the ids of the sentence once). A group's hits its form is to skip (see _doc_skips) are
    never in pairs."""
    j1, end1 = _doc_skips(lay, refs1, f1, first1, len(keys1))
    j2, end2 = _doc_skips(lay, refs2, f2, first2, len(keys2))
    scan_is_w1 = len(keys1) - (end1 - j1) <= len(keys2) - (end2 - j2)
    if scan_is_w1:
        sk, sr, sf, s0, ok, orf, of, o0 = keys1, refs1, f1, first1, keys2, refs2, f2, first2
        ps, s_end_skips, po, o_end_skips = j1, end1, j2, end2
    else:
        sk, sr, sf, s0, ok, orf, of, o0 = keys2, refs2, f2, first2, keys1, refs1, f1, first1
        ps, s_end_skips, po, o_end_skips = j2, end2, j1, end1
    output = np.empty((max(64, 4 * len(sk)), ROW_COLUMNS + 2), dtype=np.uint32)
    scan_rows = np.empty((16, ROW_COLUMNS), np.uint32)
    other_rows = np.empty((16, ROW_COLUMNS), np.uint32)
    sentence = np.empty((1, ROW_COLUMNS), np.uint32)  # (the row of its first hit, in a sentence)
    in_sentence = cooc_slice >= 6
    first_column = 6 if in_sentence else 0  # (of the rows of hits: before it, those of the sentence)
    out_idx = 0
    if len(ok) == o_end_skips - po:
        return output[:0], -1
    skipping = s_end_skips > ps or o_end_skips > po  # (hits to skip: only then looked for)
    s, low = start, 0
    while s < len(sk):
        if out_idx >= room and s > start:  # (one text object at least, whatever the room)
            return output[:out_idx], s
        if in_sentence:  # (from the keys: a sentence's hits are those of its row)
            next_key = ((sk[s] >> ROW_SHIFT) + np.uint64(1)) << ROW_SHIFT
            s_end = _seek(sk, s + 1, next_key)
            low = _seek(ok, low, next_key - (np.uint64(1) << ROW_SHIFT))
            high = _seek(ok, low, next_key)
        else:
            o = _object_id(lay, sk, sr, sf, s0, s, cooc_slice)
            s_end = _object_end(lay, sk, sr, sf, s0, s, cooc_slice)
            low = _objects_from(lay, ok, orf, of, o0, low, o, cooc_slice)
            high = _objects_from(lay, ok, orf, of, o0, low, o + np.uint64(1), cooc_slice)
        object_start = out_idx
        has_pairs = False
        if not skipping:
            for si in range(s, s_end):
                for oi in range(low, high):
                    if _is_pair(sk[si], ok[oi], scan_is_w1, cooc_order, max_distance, exact_distance):
                        has_pairs = True
                        break
                if has_pairs:
                    break
        else:  # (the same, but the hits to skip)
            ps = _skip_from(lay, sf, s0, ps, s_end_skips, s)
            po = _skip_from(lay, of, o0, po, o_end_skips, low)
            sj = ps
            for si in range(s, s_end):
                if sj < s_end_skips and skip_at(lay, sf, sj) - s0 == si:
                    sj += 1
                    continue
                oj = po
                for oi in range(low, high):
                    if oj < o_end_skips and skip_at(lay, of, oj) - o0 == oi:
                        oj += 1
                        continue
                    if _is_pair(sk[si], ok[oi], scan_is_w1, cooc_order, max_distance, exact_distance):
                        has_pairs = True
                        break
                if has_pairs:
                    break
        if not has_pairs:
            s = s_end
            continue
        # the rows of the object's hits (grown here: an array a call returns is counted, each time)
        if scan_rows.shape[0] < s_end - s:
            scan_rows = np.empty((2 * (s_end - s), ROW_COLUMNS), np.uint32)
        if other_rows.shape[0] < high - low:
            other_rows = np.empty((2 * (high - low), ROW_COLUMNS), np.uint32)
        if in_sentence:
            _write_row(sentence, 0, division_ids, lay, sr, sf, s0, s)
        _rows_into(scan_rows, lay, division_ids, sk, sr, sf, s0, s, s_end, in_sentence)
        _rows_into(other_rows, lay, division_ids, ok, orf, of, o0, low, high, in_sentence)
        if not skipping:
            for si in range(s, s_end):
                scan_pos = np.int64(sk[si] & POS_MASK)
                for oi in range(low, high):
                    if not _is_pair(sk[si], ok[oi], scan_is_w1, cooc_order, max_distance, exact_distance):
                        continue
                    other_pos = np.int64(ok[oi] & POS_MASK)
                    if out_idx == output.shape[0]:
                        output = _room(output, out_idx, 1)
                    if scan_pos < other_pos:  # (the hit of the earlier word, then the later one's position, offset)
                        for c in range(first_column, ROW_COLUMNS):
                            output[out_idx, c] = scan_rows[si - s, c]
                        output[out_idx, 9] = np.uint32(other_pos)
                        output[out_idx, 10] = other_rows[oi - low, 8]
                    else:
                        for c in range(first_column, ROW_COLUMNS):
                            output[out_idx, c] = other_rows[oi - low, c]
                        output[out_idx, 9] = np.uint32(scan_pos)
                        output[out_idx, 10] = scan_rows[si - s, 8]
                    for c in range(first_column):
                        output[out_idx, c] = sentence[0, c]
                    out_idx += 1
        else:  # (the same, but the hits to skip)
            sj = ps
            for si in range(s, s_end):
                if sj < s_end_skips and skip_at(lay, sf, sj) - s0 == si:
                    sj += 1
                    continue
                scan_pos = np.int64(sk[si] & POS_MASK)
                oj = po
                for oi in range(low, high):
                    if oj < o_end_skips and skip_at(lay, of, oj) - o0 == oi:
                        oj += 1
                        continue
                    if not _is_pair(sk[si], ok[oi], scan_is_w1, cooc_order, max_distance, exact_distance):
                        continue
                    other_pos = np.int64(ok[oi] & POS_MASK)
                    if out_idx == output.shape[0]:
                        output = _room(output, out_idx, 1)
                    if scan_pos < other_pos:  # (the hit of the earlier word, then the later one's position, offset)
                        for c in range(first_column, ROW_COLUMNS):
                            output[out_idx, c] = scan_rows[si - s, c]
                        output[out_idx, 9] = np.uint32(other_pos)
                        output[out_idx, 10] = other_rows[oi - low, 8]
                    else:
                        for c in range(first_column, ROW_COLUMNS):
                            output[out_idx, c] = other_rows[oi - low, c]
                        output[out_idx, 9] = np.uint32(scan_pos)
                        output[out_idx, 10] = scan_rows[si - s, 8]
                    for c in range(first_column):
                        output[out_idx, c] = sentence[0, c]
                    out_idx += 1
        if dedup:
            out_idx = _drop_repeated_rows(output, object_start, out_idx)
        s = s_end
    return output[:out_idx], -1


# ── Python search entry points ────────────────────────────────────────────────

def _no_hits(n_groups):
    """No hits of a document for each of n_groups groups (keys, references, form, first hit: see the comment above
    _Forms): what _two_groups_docs starts with"""
    return tuple(x for _ in range(n_groups) for x in (np.empty(0, np.uint64), np.empty(0, np.uint64), 0, 0))


def _no_sentences(n_groups):
    """No hits of a document in the sentences of all n_groups groups: what _n_groups_docs starts with"""
    return np.empty((0, ROW_COLUMNS), dtype=np.uint32), np.empty((n_groups, 0), dtype=np.int64)


def search_forms(output_file, arrays, corpus, tables, doc_order=None, head=None):
    """Write the hits of the forms of a word (arrays, the Hits of each, in index order) to output_file: document after
    document, by byte offset in each, only those in the metadata corpus if any (see Query.search_word). tables are the
    database's small tables (see hits.tables). The documents in doc_order if any, each with the hits of head (rows) in
    it first (see _search_docs)."""
    _search_docs(
        output_file, _one_group_docs, _Forms([arrays], tables), corpus, ROW_COLUMNS, doc_order=doc_order, head=head
    )


def search_terms(db_path, hitlist_filename, words, overflow_words, corpus=None, doc_order=None, excluded=()):
    """Query.search_word for the words of the .terms file (words) if some are terms of word properties alone (see
    attribute_terms), without the words of the forms excluded (see _group_items): one term's hits as they are made,
    their number counted meanwhile (see Query.write_total), without a corpus or doc_order; else as those of the forms
    of a word (see search_forms). False if none is such a term."""
    with lmdb_env(index_path(db_path)) as env, env.begin(buffers=True) as txn:
        group_items = _group_items(db_path, txn, [words], overflow_words, corpus, [excluded])
        if group_items is None:
            return False
        items = group_items[0]
        with hitlist_writer(hitlist_filename) as output_file:
            if len(items) == 1 and corpus is None and doc_order is None:
                scan = TermScan(db_path, items, EARLY_FLUSH_HITS, len(_batch(ROW_COLUMNS)))
                counter = threading.Thread(target=lambda: write_total(hitlist_filename, scan.count()), daemon=True)
                counter.start()
                try:
                    while (parts := scan.next()) is not None:
                        output_file.write(scan.rows(*parts[0]))
                        output_file.flush()
                finally:
                    counter.join()
            else:
                forms = AttributeForms(db_path, group_items, tables(db_path), corpus=corpus)
                _search_docs(output_file, _one_group_docs, forms, corpus, ROW_COLUMNS, doc_order=doc_order)
    return True


def search_phrase(db_path, hitlist_filename, overflow_words, corpus=None, doc_order=None, attributes=None):
    """Phrase searches: a word of each group of the query one after the other, in order, in a sentence. The documents
    in doc_order if any (see _search_docs_in_order). With attributes, the forms each group excludes (see
    Query._run_search), the groups may have terms of word properties alone (see attribute_terms)."""
    word_groups = get_word_groups(f"{hitlist_filename}.terms")
    if len(word_groups) <= 1:
        search_word(
            db_path, hitlist_filename, overflow_words, corpus=corpus, doc_order=doc_order, attributes=attributes
        )
        return
    with lmdb_env(index_path(db_path)) as env, env.begin(buffers=True) as txn:
        group_items = (
            _group_items(db_path, txn, word_groups, overflow_words, corpus, attributes) if attributes else None
        )
        if group_items is not None:
            if not all(group_items):
                return
            forms = AttributeForms(db_path, group_items, tables(db_path), corpus=corpus)
        else:
            excluded = attributes or [()] * len(word_groups)
            group_arrays = [
                _load_word_arrays(db_path, txn, words, overflow_words, e) for words, e in zip(word_groups, excluded)
            ]
            if not all(group_arrays):
                return
            if corpus is not None:  # (those of the forms of a group at the same byte offset in their merge order)
                group_arrays = [merge_order(arrays) for arrays in group_arrays]
            forms = _Forms(group_arrays, tables(db_path))
        out_cols = ROW_COLUMNS + 2 * (len(word_groups) - 1)
        with hitlist_writer(hitlist_filename, hit_bytes=4 * out_cols) as output_file:
            _search_docs(output_file, _phrase_docs, forms, corpus, out_cols, doc_order=doc_order)


def search_cooccurrences(db_path, hitlist_filename, overflow_words, cooc_order, corpus=None, level=None,
                         max_distance=0, exact_distance=False, phrases=None, doc_order=None, limit=None,
                         attributes=None):
    """Search for a word of each group of the query in a text object (level: the sentence, or the paragraph), in query
    order with cooc_order, and with max_distance, whose span, from the first word to the last, is at most max_distance
    words (with exact_distance, exactly). n groups side by side span n - 1. phrases are the number of word groups of
    each term of the query (see Query.phrase_lengths), if any is a phrase: a phrase is one term, one word of the
    span. The documents in doc_order if any (see _search_docs_in_order). The hits take limit bytes at most, if not
    None: past it, the search stops, raising TooManyResults (see HitlistWriter). With attributes, the forms each group
    excludes (see Query._run_search), the groups may have terms of word properties alone (see attribute_terms)."""
    word_groups = get_word_groups(f"{hitlist_filename}.terms")
    cooc_slice = 6 if level in (None, "sent") else 5
    n_groups = len(word_groups)
    # For each group, whether the next one is the next word of the same phrase: only the N-group path checks it
    phrase_next = np.zeros(n_groups, dtype=np.bool_)
    first = 0
    for length in phrases or []:
        phrase_next[first:first + length - 1] = True
        first += length
    phrase_words = int(phrase_next.sum())
    if not phrase_words:
        phrase_next = None
    dedup = not cooc_order and _groups_overlap(word_groups)
    out_cols = ROW_COLUMNS + 2 * (n_groups - 1)

    # Keep transaction open for the entire processing to use zero-copy views
    with lmdb_env(index_path(db_path)) as env, env.begin(buffers=True) as txn:
        group_items = _group_items(db_path, txn, word_groups, overflow_words, None, attributes) if attributes else None
        if group_items is None:
            excluded = attributes or [()] * len(word_groups)
            group_arrays = [
                _load_word_arrays(db_path, txn, words, overflow_words, e) for words, e in zip(word_groups, excluded)
            ]
        with hitlist_writer(hitlist_filename, limit, 4 * out_cols) as output_file:
            if group_items is not None:
                if not all(group_items):
                    return
                forms = AttributeForms(db_path, group_items, tables(db_path), cooc_slice, corpus)
            else:
                if not all(group_arrays):
                    return
                forms = _Forms(group_arrays, tables(db_path))
            if n_groups == 2 and not phrase_words:
                _search_docs(
                    output_file, _two_groups_docs, forms, corpus, out_cols, cooc_slice, cooc_order, max_distance,
                    exact_distance, dedup, pending=_no_hits(2), doc_order=doc_order
                )
            else:
                _search_docs(
                    output_file, _n_groups_docs, forms, corpus, out_cols, cooc_slice, cooc_order, max_distance,
                    exact_distance, phrase_next, phrase_words, dedup, pending=_no_sentences(n_groups),
                    doc_order=doc_order
                )


def warm_up():
    """Compile the search kernels, or load them from Numba's cache, for the arguments searches give them: done by a
    process before it forks the workers that search (gunicorn's preload_app), it spares each worker the wait in its
    first searches (the first call of a kernel in a process takes a few hundred milliseconds). The small tables are
    read-only, as searches have them (mapped)."""
    starts = np.array([0, 0, 1], dtype=np.int64)  # one sentence, of document 1, in division 0
    division_ids = np.array([[(1 << 32) | 1, (1 << 32) | 1]], dtype=np.uint64)
    starts.setflags(write=False)
    division_ids.setflags(write=False)
    small_tables = (starts, division_ids)
    keys = np.arange(1, 5, dtype=np.uint64)  # (sentence row 0, positions 1 to 4)
    fields = np.zeros((4, 5), dtype=np.uint32)
    fields[:, BYTE] = 10 * np.arange(4)
    fields[:, PARA] = fields[:, SENT] = 1
    first, second, third = (hits_of(keys[i], fields[i]) for i in ([0, 2], [1], [3]))
    out = io.BytesIO()
    for corpus in (None, np.array([[1, 1, 0, 0, 0, 0, 0]], dtype=np.uint32)):
        _search_docs(out, _one_group_docs, _Forms([[first, second]], small_tables), corpus, ROW_COLUMNS)
        _search_docs(  # (in an order of documents: see _search_docs_in_order)
            out, _one_group_docs, _Forms([[first, second]], small_tables), corpus, ROW_COLUMNS,
            doc_order=(np.array([1], dtype=np.uint32), np.array([4], dtype=np.int64))
        )
        _search_docs(out, _phrase_docs, _Forms([[first], [second]], small_tables), corpus, 11)
        _search_docs(
            out, _two_groups_docs, _Forms([[first], [second]], small_tables), corpus, 11, 6, False, 10, False, False,
            pending=_no_hits(2)
        )
        for phrase_next, phrase_words in ((None, 0), (np.array([True, False, False]), 1)):
            _search_docs(
                out, _n_groups_docs, _Forms([[first], [second], [third]], small_tables), corpus, 13, 6, False, 10,
                False, phrase_next, phrase_words, False, pending=_no_sentences(3)
            )
    # (the rows of one form's hits, as one-word searches write them, and the first hits of several)
    rows_at(layouts(np.array([first.data.ctypes.data], dtype=np.int64)), 0, 0, 2, division_ids,
            np.empty((2, ROW_COLUMNS), dtype=np.uint32), 0)
    _partial_merge_first_n([first, second], EARLY_FLUSH_HITS, starts)
    # (a word's hits of its most common value of an attribute, another's but some, from the read-only values of the
    # index: see index_hits)
    values = {"a": memoryview(value_bytes(hits_of(keys, fields)))}
    values["b"] = memoryview(derived_value(3, "a", np.array([1], dtype=np.uint32)))
    derived = index_hits(values.get, "b")
    rows_at(hits_layout(derived), 0, 0, 4, division_ids, np.empty((4, ROW_COLUMNS), dtype=np.uint32), 0)
    _partial_merge_first_n([derived, second], EARLY_FLUSH_HITS, starts)
    # (terms of word properties alone, from the read-only arrays of the collocations: see attribute_terms)
    sentences = np.array([[1, 1, 0, 0, 1, 1]], dtype=np.uint32)
    offsets, pages = np.array([0, 4], dtype=np.uint64), np.zeros(1, dtype=np.int64)
    token_bytes, page_ids = 10 * np.arange(4, dtype=np.uint32), np.zeros(1, dtype=np.uint32)
    column = np.zeros(4, dtype=np.uint32)
    for array in (sentences, offsets, pages, token_bytes, page_ids, column):
        array.setflags(write=False)
    ranges = intersect(np.array([[0, 1]], dtype=np.int64), np.array([[0, 1]], dtype=np.int64))
    masks = np.ones(1, dtype=np.bool_)
    table = term_table(
        np.array([column.ctypes.data], dtype=np.int64), masks, np.zeros((2, 1), dtype=np.int64),
        np.zeros((0, 1), dtype=np.int64), np.zeros(0, dtype=np.int64)
    )
    terms = np.int64(table.ctypes.data)
    for one in (True, False):
        term_keys, term_fields, *_ = _scan(
            ranges, 0, 0, 1, starts, division_ids, sentences, offsets, token_bytes, pages, page_ids, terms, one,
            column, masks
        )
        _count(np.int64(0), np.int64(4), terms, one, column, masks)
    _rows(term_keys, term_fields, division_ids)
    forms = _Forms([[first], [second]], small_tables)
    _group_heap(forms.lay, forms.cursors, forms.group_start, forms.heaps, forms.state, forms.starts, 0)
    for hits_list in ([index_hits(values.get, "a")], [first, second]):  # (one word's keys read-only, as the index's)
        hit_rows(hits_list, starts, False)
