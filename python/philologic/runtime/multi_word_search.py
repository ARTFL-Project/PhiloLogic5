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
import time

import numba
import numpy as np
from numba import types
from numba.core import cgutils
from numba.extending import intrinsic

from philologic.runtime.HitList import HitlistWriter, hitlist_writer
from philologic.runtime.lmdb_env import lmdb_env
from philologic.runtime.Query import EARLY_FLUSH_HITS, _load_word_arrays, get_word_groups, merge_order, search_word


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
# overflow file, through their address: no copy, unless several forms of a group have hits in a document.

NO_DOC = 1 << 62
_CALL_BYTES = 8 << 20  # the hits a kernel call gathers at most before they are written (past the first page)


class _Forms:
    """The hit arrays of the forms of each word group of a search, as the kernels take them: their addresses and
    lengths, group after group (group g's forms from group_start[g] to group_start[g + 1]). The arrays must stay
    readable (their LMDB transaction open) while the kernels run."""

    def __init__(self, group_arrays):
        self.arrays = [np.ascontiguousarray(arr) for arrays in group_arrays for arr in arrays]
        n = len(self.arrays)
        self.addresses = np.empty(n, dtype=np.int64)
        for f, arr in enumerate(self.arrays):
            self.addresses[f] = arr.ctypes.data
            if f % 1024 == 1023:  # (thousands of forms: let a reader waiting for its first page have the GIL)
                time.sleep(0)
        self.lengths = np.fromiter((len(arr) for arr in self.arrays), dtype=np.int64, count=n)
        self.group_start = np.cumsum([0] + [len(arrays) for arrays in group_arrays]).astype(np.int64)
        self.cursors = np.zeros(n, dtype=np.int64)  # where each form's hits were left
        self.rare = int(np.argmin([sum(len(arr) for arr in arrays) for arrays in group_arrays]))
        # Each group's forms with hits left, by their next document (then form): a heap (see _heap_push) in the group's
        # slots of heaps[0] (documents) and heaps[1] (forms), heaps[2] and [3] room for the forms of a document and
        # where their hits there end. The search's state: the next document to look at, where the corpus's documents
        # were left, the size of each group's heap, and last, where to go on in a document whose hits were only
        # partly made (see _two_groups_docs), -1 if none.
        self.heaps = np.zeros((4, n), dtype=np.int64)
        self.state = np.zeros(3 + len(group_arrays), dtype=np.int64)
        self.restart()

    def restart(self):
        """Back to the first hits of every form, to search documents from the first"""
        self.cursors[:] = 0
        self.heaps[:] = 0
        self.state[:] = 0
        self.state[-1] = -1
        _start_heaps(self.addresses, self.lengths, self.group_start, self.heaps, self.state)


@numba.jit(nopython=True, cache=True, nogil=True)
def _start_heaps(addresses, lengths, group_start, heaps, state):
    """Each group's heap of its forms by their first document (then form): sorted, which a heap may be"""
    for g in range(len(group_start) - 1):
        first, last = group_start[g], group_start[g + 1]
        docs = np.empty(last - first, dtype=np.int64)
        for f in range(first, last):
            docs[f - first] = _hits_at(addresses[f], lengths[f])[0, 0]
        order = np.argsort(docs, kind="mergesort")  # (stable: the forms of a document in their order)
        for i in range(last - first):
            heaps[0, first + i] = docs[order[i]]
            heaps[1, first + i] = first + order[i]
        state[2 + g] = last - first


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
        out, n, done, *pending = kernel(
            forms.addresses, forms.lengths, forms.group_start, forms.cursors, forms.heaps, forms.state, forms.rare,
            *corpus, out, want, *args, *pending
        )
        _write_hits(output_file, out[:n])
        written += n
        if done:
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
        others = np.setdiff1d(np.arange(1, _last_doc(forms.addresses, forms.lengths) + 1, dtype=np.uint32), docs)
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
        forms.restart()
        corpus_arrays = _window_corpus(np.sort(window), corpus)
        window_found = 0
        if len(window) == 1:  # as found
            head_rows = _in_window_order(np.empty((0, out_cols), np.uint32), window, head)
            _write_hits(output_file, head_rows)
            window_found += len(head_rows)
            part_pending = pending
            while True:
                out, n, done, *part_pending = kernel(
                    forms.addresses, forms.lengths, forms.group_start, forms.cursors, forms.heaps, forms.state,
                    forms.rare, *corpus_arrays, out, max(1, len(out) // 2), *args, *part_pending
                )
                _write_hits(output_file, out[:n])
                window_found += n
                if done:
                    break
        else:  # all at once (in out, grown if need be), then in doc_order
            everything = 1 << 62
            out, n, done, *_ = kernel(
                forms.addresses, forms.lengths, forms.group_start, forms.cursors, forms.heaps, forms.state,
                forms.rare, *corpus_arrays, out, everything, *args, *pending
            )
            hits = _in_window_order(out[:n], window, head)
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
    forms.restart()
    corpus_arrays = _window_corpus(np.sort(docs), corpus)
    name = getattr(output_file, "name", None)
    with tempfile.TemporaryFile(dir=os.path.dirname(name) if isinstance(name, str) else None) as found:
        found_writer = HitlistWriter(found, getattr(output_file, "limit", None), 4 * out_cols)
        doc_ids, doc_ends, rows = [], [], 0  # the documents found, in order, and where their hits end
        while True:
            out, n, done, *pending = kernel(
                forms.addresses, forms.lengths, forms.group_start, forms.cursors, forms.heaps, forms.state,
                forms.rare, *corpus_arrays, out, max(1, len(out) // 2), *args, *pending
            )
            if n:
                found_writer.write(out[:n])
                col = out[:n, 0]
                ends = np.append(np.flatnonzero(col[1:] != col[:-1]) + 1, n)
                doc_ids.append(col[np.append(0, ends[:-1])].astype(np.int64))
                doc_ends.append(rows + ends.astype(np.int64))
                rows += n
            if done:
                break
        found.flush()
        doc_ids = np.concatenate(doc_ids) if doc_ids else np.empty(0, np.int64)
        doc_ends = np.concatenate(doc_ends) if doc_ends else np.empty(0, np.int64)
        last = np.append(doc_ids[1:] != doc_ids[:-1], True)  # (a document's hits over batches: where they end)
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
def _last_doc(addresses, lengths):
    """The last document with hits of the forms of a search"""
    last = 0
    for f in range(len(addresses)):
        last = max(last, np.int64(_hits_at(addresses[f], lengths[f])[lengths[f] - 1, 0]))
    return last


@intrinsic
def _address_as_pointer(typingctx, address):
    """The void pointer of an integer address"""

    def codegen(context, builder, signature, args):
        return builder.inttoptr(args[0], cgutils.voidptr_t)

    return types.voidptr(address), codegen


@numba.jit(nopython=True, cache=True, nogil=True)
def _hits_at(address, n):
    """The n hits at address, as an (n, 9) array, only to be read"""
    return numba.carray(_address_as_pointer(address), (n, 9), np.uint32)


@numba.jit(nopython=True, cache=True, nogil=True)
def _seek(hits, start, doc):
    """The index of the first of hits from start that is in doc or a later document, by galloping (hits are in
    document order)"""
    n = hits.shape[0]
    if start >= n or hits[start, 0] >= doc:
        return start
    low, step = start, 1  # hits[low] is before doc
    while low + step < n and hits[low + step, 0] < doc:
        low += step
        step *= 2
    high = min(low + step, n)  # hits[high] is in doc or after, if there is one
    low += 1
    while low < high:
        middle = (low + high) // 2
        if hits[middle, 0] < doc:
            low = middle + 1
        else:
            high = middle
    return low


@numba.jit(nopython=True, cache=True, nogil=True)
def _heap_less(heaps, a, b):
    """Whether the form of heap slot a has its next hit before that of slot b: in an earlier document, or the same one
    and it is the earlier form"""
    return heaps[0, a] < heaps[0, b] or (heaps[0, a] == heaps[0, b] and heaps[1, a] < heaps[1, b])


@numba.jit(nopython=True, cache=True, nogil=True)
def _heap_swap(heaps, a, b):
    """Swap the forms of heap slots a and b"""
    for row in range(2):
        heaps[row, a], heaps[row, b] = heaps[row, b], heaps[row, a]


@numba.jit(nopython=True, cache=True, nogil=True)
def _heap_push(heaps, base, size, doc, form):
    """Add form, whose next hit is in doc, to the heap of the size slots from base (a binary min-heap: each slot before
    the two after it, at 2i + 1 and 2i + 2); return its new size"""
    i = size
    heaps[0, base + i] = doc
    heaps[1, base + i] = form
    while i > 0:
        parent = (i - 1) // 2
        if not _heap_less(heaps, base + i, base + parent):
            break
        _heap_swap(heaps, base + i, base + parent)
        i = parent
    return size + 1


@numba.jit(nopython=True, cache=True, nogil=True)
def _heap_pop(heaps, base, size):
    """Remove the first form of the heap of the size slots from base; return its new size"""
    size -= 1
    if size > 0:
        heaps[0, base] = heaps[0, base + size]
        heaps[1, base] = heaps[1, base + size]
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
    return size


@numba.jit(nopython=True, cache=True, nogil=True)
def _group_next_doc(addresses, lengths, cursors, heaps, state, g, base, doc):
    """The first document from doc on with hits of group g (whose forms have the slots of heaps from base), its forms
    with hits before it moved to their first hit there or after; NO_DOC if none."""
    size = state[2 + g]
    while size > 0 and heaps[0, base] < doc:
        f = heaps[1, base]
        size = _heap_pop(heaps, base, size)
        hits = _hits_at(addresses[f], lengths[f])
        cursors[f] = _seek(hits, cursors[f], doc)
        if cursors[f] < lengths[f]:
            size = _heap_push(heaps, base, size, np.int64(hits[cursors[f], 0]), f)
    state[2 + g] = size
    return heaps[0, base] if size > 0 else NO_DOC


@numba.jit(nopython=True, cache=True, nogil=True)
def _next_doc(addresses, lengths, group_start, cursors, heaps, state, rare, corpus_docs):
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
            next_doc = _group_next_doc(addresses, lengths, cursors, heaps, state, g, group_start[g], doc)
            if next_doc == NO_DOC:
                return -1
            if next_doc > doc:
                doc = next_doc
                agreed = False
                break
        if agreed:
            return doc


@numba.jit(nopython=True, cache=True, nogil=True)
def _merge_by_byte(hits_a, hits_b, out, start):
    """Put hits_a and hits_b (each sorted by byte offset) in out from start, sorted by byte offset, those of hits_a
    first on ties; return where they end"""
    i, j, k = 0, 0, start
    while i < hits_a.shape[0] and j < hits_b.shape[0]:
        if hits_b[j, 8] < hits_a[i, 8]:
            out[k] = hits_b[j]
            j += 1
        else:
            out[k] = hits_a[i]
            i += 1
        k += 1
    while i < hits_a.shape[0]:
        out[k] = hits_a[i]
        i += 1
        k += 1
    while j < hits_b.shape[0]:
        out[k] = hits_b[j]
        j += 1
        k += 1
    return k


@numba.jit(nopython=True, cache=True, nogil=True)
def _doc_forms(addresses, lengths, cursors, heaps, state, g, base, doc):
    """The forms of group g (whose forms have the slots of heaps from base; doc is its next document) with hits in doc,
    in their order: put in heaps[2] from base, and where their hits there end in heaps[3] (they start at their
    cursor). Returns how many, and how many hits they have there. _past_doc moves them past doc."""
    size = state[2 + g]
    n_forms, total = 0, 0
    while size > 0 and heaps[0, base] == doc:
        f = heaps[1, base]
        size = _heap_pop(heaps, base, size)
        heaps[2, base + n_forms] = f
        heaps[3, base + n_forms] = _seek(_hits_at(addresses[f], lengths[f]), cursors[f], doc + 1)
        total += heaps[3, base + n_forms] - cursors[f]
        n_forms += 1
    state[2 + g] = size
    return n_forms, total


@numba.jit(nopython=True, cache=True, nogil=True)
def _past_doc(addresses, lengths, cursors, heaps, state, g, base, n_forms):
    """Move the n_forms forms of group g that _doc_forms found in a document past it"""
    size = state[2 + g]
    for k in range(n_forms):
        f = heaps[2, base + k]
        cursors[f] = heaps[3, base + k]
        if cursors[f] < lengths[f]:
            size = _heap_push(heaps, base, size, np.int64(_hits_at(addresses[f], lengths[f])[cursors[f], 0]), f)
    state[2 + g] = size


@numba.jit(nopython=True, cache=True, nogil=True)
def _group_doc_hits(addresses, lengths, cursors, heaps, state, g, base, doc, corpus_rows, depth_starts, in_part):
    """The hits in doc of group g (whose forms have the slots of heaps from base; doc is its next document), moving its
    forms past them: the index's own if only one form has some there, else those of all, sorted by byte offset, form
    after form on ties (as a stable sort of them form after form: each form's are in order already). With in_part,
    only those within the corpus objects corpus_rows (see _in_corpus): each form's, before they are merged."""
    n_forms, total = _doc_forms(addresses, lengths, cursors, heaps, state, g, base, doc)
    if n_forms == 1:
        f, end = heaps[2, base], heaps[3, base]
        hits = _hits_at(addresses[f] + 36 * cursors[f], end - cursors[f])
        if in_part:
            hits = _in_corpus(hits, corpus_rows, depth_starts)
    else:
        # the hits of each form are a run: merge them two by two, the first runs straight from the index
        f = heaps[2, base]
        runs = [_hits_at(addresses[f], 0)]  # (typed by its first element)
        runs.clear()
        total = 0
        for k in range(n_forms):
            f = heaps[2, base + k]
            run = _hits_at(addresses[f] + 36 * cursors[f], heaps[3, base + k] - cursors[f])
            if in_part:
                run = _in_corpus(run, corpus_rows, depth_starts)
            runs.append(run)
            total += len(run)
        merged = np.empty((total, 9), np.uint32)
        other = np.empty((total, 9), np.uint32)
        bounds = np.empty(len(runs) + 1, np.int64)
        n_runs, k = 0, 0
        for r in range(0, len(runs), 2):
            bounds[n_runs] = k
            if r + 1 < len(runs):
                k = _merge_by_byte(runs[r], runs[r + 1], merged, k)
            else:
                k = _merge_by_byte(runs[r], runs[r][:0], merged, k)
            n_runs += 1
        bounds[n_runs] = k
        while n_runs > 1:
            n_merged, k = 0, 0
            for r in range(0, n_runs, 2):
                low = bounds[r]
                if r + 1 < n_runs:
                    k = _merge_by_byte(merged[low : bounds[r + 1]], merged[bounds[r + 1] : bounds[r + 2]], other, k)
                else:
                    k = _merge_by_byte(merged[low : bounds[r + 1]], merged[low:low], other, k)
                bounds[n_merged] = low
                n_merged += 1
            bounds[n_merged] = k
            n_runs = n_merged
            merged, other = other, merged
        hits = merged
    _past_doc(addresses, lengths, cursors, heaps, state, g, base, n_forms)
    return hits


@numba.jit(nopython=True, cache=True, nogil=True)
def _whole_doc(doc, whole_docs):
    """Whether the corpus has doc whole"""
    i = np.searchsorted(whole_docs, doc)
    return i < len(whole_docs) and whole_docs[i] == doc


@numba.jit(nopython=True, cache=True, nogil=True)
def _hits_from(hits, start, corpus_rows, o, depth, past):
    """The first of hits from start (in text order) not before object o of corpus_rows (its first depth ids); with
    past, nor within it"""
    low, high = start, hits.shape[0]
    while low < high:
        middle = (low + high) // 2
        order = _compare_sentences(hits, middle, corpus_rows, o, depth)
        if order < 0 or (past and order == 0):
            low = middle + 1
        else:
            high = middle
    return low


@numba.jit(nopython=True, cache=True, nogil=True)
def _in_corpus(hits, corpus_rows, depth_starts):
    """Those of hits (of one document, in text order) within one of the corpus objects corpus_rows: those of depth d
    (the length of their id up to its first 0) from depth_starts[d] to depth_starts[d + 1], in order. A hit is within
    an object if it has the first d ids of its id: those within one are a range of hits, found by search for each of
    the document's objects."""
    keep = np.zeros(hits.shape[0], np.bool_)
    if hits.shape[0]:
        doc = hits[0, 0]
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
                start = _hits_from(hits, start, corpus_rows, o, depth, False)
                end = _hits_from(hits, start, corpus_rows, o, depth, True)
                keep[start:end] = True
                start = end
    n_kept = keep.sum()
    kept = np.empty((n_kept, hits.shape[1]), hits.dtype)
    row = 0
    for i in range(hits.shape[0]):
        if keep[i]:
            kept[row] = hits[i]
            row += 1
    return kept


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
def _one_group_docs(addresses, lengths, group_start, cursors, heaps, state, rare, corpus_docs, whole_docs, corpus_rows,
                    depth_starts, out, want):
    """The hits of the forms of a word in the documents from state[0] on, by byte offset in each (only those in the
    corpus if any), put in out (grown if need be) until there are want: returns out, the number of hits in it, and
    whether no document is left."""
    n_out = 0
    while True:
        doc = _next_doc(addresses, lengths, group_start, cursors, heaps, state, rare, corpus_docs)
        if doc < 0:
            return out, n_out, True
        state[0] = doc + 1
        in_part = len(corpus_rows) > 0 and not _whole_doc(doc, whole_docs)
        hits = _group_doc_hits(
            addresses, lengths, cursors, heaps, state, 0, group_start[0], doc, corpus_rows, depth_starts, in_part
        )
        if hits.shape[0]:
            out, n_out = _append(out, n_out, hits)
            if n_out >= want:
                return out, n_out, False


@numba.jit(nopython=True, cache=True, nogil=True)
def _two_groups_docs(addresses, lengths, group_start, cursors, heaps, state, rare, corpus_docs, whole_docs, corpus_rows,
                     depth_starts, out, want, cooc_slice, cooc_order, max_distance, exact_distance, dedup, first,
                     second):
    """The hits of a search of two word groups (see _cooc_match_doc_two_groups) in the documents from state[0] on, in
    the order of the text, put in out (grown if need be) until there are want: returns out, the number of hits in it,
    whether no document is left, and the hits of each group in the last document. A document's are made a part at a
    time, text objects that fill what room out has left: where the next part starts is state[-1] (-1 for the next
    document), the hits of each group first and second."""
    n_out = 0
    while True:
        if state[-1] < 0:
            doc = _next_doc(addresses, lengths, group_start, cursors, heaps, state, rare, corpus_docs)
            if doc < 0:
                return out, n_out, True, first, second
            state[0] = doc + 1
            in_part = len(corpus_rows) > 0 and not _whole_doc(doc, whole_docs)
            first = _group_doc_hits(
                addresses, lengths, cursors, heaps, state, 0, group_start[0], doc, corpus_rows, depth_starts, in_part
            )
            second = _group_doc_hits(
                addresses, lengths, cursors, heaps, state, 1, group_start[1], doc, corpus_rows, depth_starts, in_part
            )
            state[-1] = 0
        hits, next_part = _cooc_match_doc_two_groups(
            first, second, cooc_slice, cooc_order, max_distance, exact_distance, dedup, state[-1], len(out) - n_out
        )
        state[-1] = next_part
        if hits.shape[0]:
            out, n_out = _append_in_text_order(out, n_out, hits, cooc_slice)
        if n_out >= want:
            return out, n_out, False, first, second


@numba.jit(nopython=True, cache=True, nogil=True)
def _n_groups_docs(addresses, lengths, group_start, cursors, heaps, state, rare, corpus_docs, whole_docs, corpus_rows,
                   depth_starts, out, want, cooc_slice, cooc_order, max_distance, exact_distance, phrase_next,
                   phrase_words, dedup, common, sizes):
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
            doc = _next_doc(addresses, lengths, group_start, cursors, heaps, state, rare, corpus_docs)
            if doc < 0:
                return out, n_out, True, common, sizes
            state[0] = doc + 1
            in_part = len(corpus_rows) > 0 and not _whole_doc(doc, whole_docs)
            group_hits = [
                _group_doc_hits(
                    addresses,
                    lengths,
                    cursors,
                    heaps,
                    state,
                    g,
                    group_start[g],
                    doc,
                    corpus_rows,
                    depth_starts,
                    in_part,
                )
                for g in range(n_groups)
            ]
            common, _, sizes, _ = _common_sentence_hits(group_hits, cooc_slice)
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
def _phrase_docs(addresses, lengths, group_start, cursors, heaps, state, rare, corpus_docs, whole_docs, corpus_rows,
                 depth_starts, out, want):
    """The phrases of the word groups (see _phrase_match_doc) in the documents from state[0] on, put in out (grown if
    need be) until there are want: returns out, the number of hits in it, and whether no document is left.

    The rarest group's hits in a document are gone through; those of the others are only looked in, so they are
    looked in form by form, in the index, rather than merged (which copies all of them). Not in documents only part
    of which is in the corpus: each group's hits there are those in it, merged (see _group_doc_hits)."""
    n_groups = len(group_start) - 1
    out_cols = 9 + 2 * (n_groups - 1)
    n_out = 0
    n_forms = np.zeros(n_groups, np.int64)
    runs = np.empty((2, len(addresses)), np.int64)  # (one a form at most)
    group_runs = np.zeros(n_groups + 1, np.int64)
    kept = [np.empty((0, 9), np.uint32)]  # the hits runs are in, if not the index's: kept until the next document
    while True:
        doc = _next_doc(addresses, lengths, group_start, cursors, heaps, state, rare, corpus_docs)
        if doc < 0:
            return out, n_out, True
        state[0] = doc + 1
        in_part = len(corpus_rows) > 0 and not _whole_doc(doc, whole_docs)
        kept.clear()
        for g in range(n_groups):
            group_runs[g + 1] = group_runs[g]
            base = group_start[g]
            if g == rare or in_part:
                doc_hits = _group_doc_hits(
                    addresses, lengths, cursors, heaps, state, g, base, doc, corpus_rows, depth_starts, in_part
                )
                kept.append(doc_hits)
                runs[0, group_runs[g + 1]] = doc_hits.ctypes.data
                runs[1, group_runs[g + 1]] = len(doc_hits)
                group_runs[g + 1] += 1
            else:
                n_forms[g], _ = _doc_forms(addresses, lengths, cursors, heaps, state, g, base, doc)
                for k in range(n_forms[g]):
                    f = heaps[2, base + k]
                    runs[0, group_runs[g + 1]] = addresses[f] + 36 * cursors[f]
                    runs[1, group_runs[g + 1]] = heaps[3, base + k] - cursors[f]
                    group_runs[g + 1] += 1
        hits = _phrase_match_doc(runs, group_runs, rare, out_cols)
        if not in_part:
            for g in range(n_groups):
                if g != rare:
                    _past_doc(addresses, lengths, cursors, heaps, state, g, group_start[g], n_forms[g])
        if hits.shape[0]:
            out, n_out = _append(out, n_out, hits)
            if n_out >= want:
                return out, n_out, False


# ── Matching kernels ──────────────────────────────────────────────────────────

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
def _common_sentence_hits(group_hits, cooc_slice):
    """The hits of each group in the text objects (sentences: their first cooc_slice ids) where every group has hits.

    group_hits has the hits of a document of each group, each group's sorted. Returns them group after group, the
    offset of each group, the number of hits of each group in each common sentence (groups x sentences), and the
    number of sentences, as _process_n_groups_numba takes them."""
    n_groups = len(group_hits)
    pos = np.zeros(n_groups, dtype=np.int64)
    end = np.empty(n_groups, dtype=np.int64)
    for g in range(n_groups):
        end[g] = group_hits[g].shape[0]
    most = end.min()  # no more common sentences than the hits of the group with the fewest
    run_start = np.empty((n_groups, most), dtype=np.int64)
    run_length = np.empty((n_groups, most), dtype=np.int64)
    n_sentences = 0
    exhausted = most == 0
    while not exhausted:
        lead = 0  # the group whose next sentence is the furthest: the others catch up with it
        for g in range(1, n_groups):
            if _compare_sentences(group_hits[g], pos[g], group_hits[lead], pos[lead], cooc_slice) > 0:
                lead = g
        same = True
        for g in range(n_groups):
            hits, lead_hits = group_hits[g], group_hits[lead]
            while pos[g] < end[g] and _compare_sentences(hits, pos[g], lead_hits, pos[lead], cooc_slice) < 0:
                pos[g] += 1
            if pos[g] == end[g]:
                exhausted = True
                break
            if _compare_sentences(hits, pos[g], lead_hits, pos[lead], cooc_slice) != 0:
                same = False
        if exhausted or not same:
            continue
        for g in range(n_groups):
            hits = group_hits[g]
            first = pos[g]
            pos[g] += 1
            while pos[g] < end[g] and _compare_sentences(hits, pos[g], hits, first, cooc_slice) == 0:
                pos[g] += 1
            run_start[g, n_sentences] = first
            run_length[g, n_sentences] = pos[g] - first
            if pos[g] == end[g]:
                exhausted = True
        n_sentences += 1
    offsets = np.empty(n_groups, dtype=np.int64)
    sizes = np.empty((n_groups, n_sentences), dtype=np.int64)
    n_rows = 0
    for g in range(n_groups):
        offsets[g] = n_rows
        for k in range(n_sentences):
            sizes[g, k] = run_length[g, k]
            n_rows += run_length[g, k]
    common = np.empty((n_rows, 9), dtype=np.uint32)
    row = 0
    for g in range(n_groups):
        hits = group_hits[g]
        for k in range(n_sentences):
            for i in range(run_start[g, k], run_start[g, k] + run_length[g, k]):
                common[row] = hits[i]
                row += 1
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
def _phrase_compare(hits, i, rare_hits, r, position):
    """-1, 0 or 1 as hits[i] is before, at or after the word at position in the sentence of rare_hits[r]"""
    for c in range(6):
        if hits[i, c] != rare_hits[r, c]:
            return -1 if hits[i, c] < rare_hits[r, c] else 1
    if hits[i, 7] != position:
        return -1 if hits[i, 7] < position else 1
    return 0


@numba.jit(nopython=True, cache=True, nogil=True)
def _phrase_seek(hits, start, rare_hits, r, position):
    """The index of the first of hits from start at or after the word at position in the sentence of rare_hits[r]
    (hits are in text order), by galloping"""
    n = hits.shape[0]
    if start >= n or _phrase_compare(hits, start, rare_hits, r, position) >= 0:
        return start
    low, step = start, 1  # hits[low] is before
    while low + step < n and _phrase_compare(hits, low + step, rare_hits, r, position) < 0:
        low += step
        step *= 2
    high = min(low + step, n)
    low += 1
    while low < high:
        middle = (low + high) // 2
        if _phrase_compare(hits, middle, rare_hits, r, position) < 0:
            low = middle + 1
        else:
            high = middle
    return low


@numba.jit(nopython=True, cache=True, nogil=True)
def _phrase_match_doc(runs, group_runs, rare_group_idx, out_cols):
    """The phrases of a document: hits of each group in a sentence, one after the other, in order.

    Each group's hits in the document are in runs (their address and number), those of group g from group_runs[g] to
    group_runs[g + 1]: the rarest group's in one, the others' in one, or one a form (whose hit of a word is the same
    as any other's). For each hit of the rarest group, the position of each other group's word follows, and a search
    of its hits (by sentence and position) finds it. A hit has the 9 columns of the first word's hit, then the
    position and byte offset of each other's; one hit is kept of identical ones in a row (of a word under several of
    its group's keys)."""
    n_groups = len(group_runs) - 1
    rare_run = group_runs[rare_group_idx]
    rare_hits = _hits_at(runs[0, rare_run], runs[1, rare_run])
    n_rare = len(rare_hits)
    if n_rare == 0:
        return np.empty((0, out_cols), dtype=np.uint32)
    max_out = n_rare
    output = np.empty((max_out, out_cols), dtype=np.uint32)
    out_idx = 0
    prev_row = np.zeros(out_cols, dtype=np.uint32)
    have_prev = False
    matched_runs = np.empty(n_groups, dtype=np.int64)
    matched_indices = np.empty(n_groups, dtype=np.int64)
    row = np.empty(out_cols, dtype=np.uint32)
    cursors = np.zeros(group_runs[n_groups], dtype=np.int64)  # each run's

    for r in range(n_rare):
        rare_pos = rare_hits[r, 7]  # word position within sentence
        if rare_pos < rare_group_idx:
            continue  # the phrase would start before the sentence
        word0_pos = rare_pos - rare_group_idx

        all_found = True
        for g in range(n_groups):
            if g == rare_group_idx:
                matched_runs[g] = rare_run
                matched_indices[g] = r
                continue
            found = False
            for k in range(group_runs[g], group_runs[g + 1]):
                hits = _hits_at(runs[0, k], runs[1, k])
                # the words of later phrases come later: look from where the last phrase's was looked for
                at = _phrase_seek(hits, cursors[k], rare_hits, r, word0_pos + g)
                cursors[k] = at
                if at < len(hits) and _phrase_compare(hits, at, rare_hits, r, word0_pos + g) == 0:
                    matched_runs[g] = k
                    matched_indices[g] = at
                    found = True
                    break
            if not found:
                all_found = False
                break
        if not all_found:
            continue

        k = matched_runs[0]
        first_hit = _hits_at(runs[0, k], runs[1, k])[matched_indices[0]]
        for c in range(9):
            row[c] = first_hit[c]
        col = 9
        for g in range(1, n_groups):
            k = matched_runs[g]
            hit = _hits_at(runs[0, k], runs[1, k])[matched_indices[g]]
            row[col] = hit[7]  # word position
            row[col + 1] = hit[8]  # byte offset
            col += 2

        if have_prev:
            is_dup = True
            for c in range(out_cols):
                if row[c] != prev_row[c]:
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
            output[out_idx, c] = row[c]
            prev_row[c] = row[c]
        have_prev = True
        out_idx += 1

    return output[:out_idx]


@numba.jit(nopython=True, cache=True, nogil=True)
def _cooc_match_doc_two_groups(w1_hits, w2_hits, cooc_slice,
                                cooc_order, max_distance, exact_distance, dedup, start, room):
    """Find co-occurring pairs of two word groups within the same text object in one document.

    Computes sentence boundaries for the smaller group, then binary-searches
    the larger group for matching sentence ranges. From the hit start of the smaller group (that of a sentence), and
    only until room pairs are made, at the end of a sentence: returns the pairs, and where to start for the next ones,
    -1 if there are none.

    Args:
        w1_hits: Group 0's hits for this document (N1 x 9, sorted by byte_offset)
        w2_hits: Group 1's hits for this document (N2 x 9, sorted by byte_offset)
        cooc_slice: Number of columns defining the text object (6=sent, 5=para)
        cooc_order: Whether group 0 must precede group 1
        max_distance: Max word distance (0=no limit)
        exact_distance: If True, distance must equal max_distance
        dedup: Whether the same pair can come out twice (see _groups_overlap)

    Returns:
        Output array (M x 11, uint32) of valid co-occurrence pairs
    """
    n1 = len(w1_hits)
    n2 = len(w2_hits)

    if n1 == 0 or n2 == 0:
        return np.empty((0, 11), dtype=np.uint32), -1

    # Determine which group to scan for sentences (smaller) vs binary search (larger)
    if n1 <= n2:
        scan_hits = w1_hits
        search_hits = w2_hits
        scan_is_w1 = True
    else:
        scan_hits = w2_hits
        search_hits = w1_hits
        scan_is_w1 = False

    n_scan = len(scan_hits)
    n_search = len(search_hits)

    # Pre-allocate output (will grow if needed)
    max_out = n_scan * 4
    if max_out < 64:
        max_out = 64
    output = np.empty((max_out, 11), dtype=np.uint32)
    out_idx = 0

    # Process each unique sentence in scan_hits
    s = start
    while s < n_scan:
        if out_idx >= room and s > start:  # (one sentence at least, whatever the room)
            return output[:out_idx], s
        # Current sentence ID
        sent = scan_hits[s, :cooc_slice]

        # Find end of this sentence in scan_hits
        s_end = s + 1
        while s_end < n_scan:
            same = True
            for c in range(cooc_slice):
                if scan_hits[s_end, c] != sent[c]:
                    same = False
                    break
            if not same:
                break
            s_end += 1

        # Binary search for lower bound of this sentence in search_hits
        lo = 0
        hi = n_search
        while lo < hi:
            mid = (lo + hi) // 2
            cmp = 0
            for c in range(cooc_slice):
                if search_hits[mid, c] < sent[c]:
                    cmp = -1
                    break
                elif search_hits[mid, c] > sent[c]:
                    cmp = 1
                    break
            if cmp < 0:
                lo = mid + 1
            else:
                hi = mid
        search_start = lo

        # Binary search for upper bound
        lo2 = search_start
        hi2 = n_search
        while lo2 < hi2:
            mid = (lo2 + hi2) // 2
            cmp = 0
            for c in range(cooc_slice):
                if search_hits[mid, c] < sent[c]:
                    cmp = -1
                    break
                elif search_hits[mid, c] > sent[c]:
                    cmp = 1
                    break
            if cmp <= 0:
                lo2 = mid + 1
            else:
                hi2 = mid
        search_end = lo2

        # Produce all valid pairs from this sentence
        if search_start < search_end:
            sent_output_start = out_idx

            for si in range(s, s_end):
                for sj in range(search_start, search_end):
                    # Map back to w1/w2
                    if scan_is_w1:
                        pos1 = scan_hits[si, 7]
                        pos2 = search_hits[sj, 7]
                    else:
                        pos1 = search_hits[sj, 7]
                        pos2 = scan_hits[si, 7]

                    # Check ordering constraint
                    if cooc_order:
                        if pos1 >= pos2:
                            continue
                    else:
                        if pos1 == pos2:
                            continue

                    # Check distance constraint
                    if max_distance > 0:
                        if pos1 > pos2:
                            dist = pos1 - pos2
                        else:
                            dist = pos2 - pos1
                        if exact_distance:
                            if dist != max_distance:
                                continue
                        else:
                            if dist > max_distance:
                                continue

                    # Build output row: earlier by position first
                    if scan_is_w1:
                        if pos1 < pos2:
                            first_hit = scan_hits[si]
                            second_hit = search_hits[sj]
                        else:
                            first_hit = search_hits[sj]
                            second_hit = scan_hits[si]
                    else:
                        if pos1 < pos2:
                            first_hit = search_hits[sj]
                            second_hit = scan_hits[si]
                        else:
                            first_hit = scan_hits[si]
                            second_hit = search_hits[sj]

                    # Grow output if needed
                    if out_idx >= max_out:
                        max_out *= 2
                        new_output = np.empty((max_out, 11), dtype=np.uint32)
                        for i in range(out_idx):
                            for c2 in range(11):
                                new_output[i, c2] = output[i, c2]
                        output = new_output

                    for c in range(9):
                        output[out_idx, c] = first_hit[c]
                    output[out_idx, 9] = second_hit[7]
                    output[out_idx, 10] = second_hit[8]
                    out_idx += 1

            if dedup:
                out_idx = _drop_repeated_rows(output, sent_output_start, out_idx)

        s = s_end

    return output[:out_idx], -1


# ── Python search entry points ────────────────────────────────────────────────

def _no_hits(n_groups):
    """No hits of a document for each of n_groups groups: what _two_groups_docs starts with"""
    return tuple(np.empty((0, 9), dtype=np.uint32) for _ in range(n_groups))


def _no_sentences(n_groups):
    """No hits of a document in the sentences of all n_groups groups: what _n_groups_docs starts with"""
    return np.empty((0, 9), dtype=np.uint32), np.empty((n_groups, 0), dtype=np.int64)


def search_forms(output_file, arrays, corpus, doc_order=None, head=None):
    """Write the hits of the forms of a word (arrays, each in index order) to output_file: document after document,
    by byte offset in each, only those in the metadata corpus if any (see Query.search_word). The documents in
    doc_order if any, each with the hits of head in it first (see _search_docs)."""
    _search_docs(output_file, _one_group_docs, _Forms([arrays]), corpus, 9, doc_order=doc_order, head=head)


def search_phrase(db_path, hitlist_filename, overflow_words, corpus=None, doc_order=None):
    """Phrase searches: a word of each group of the query one after the other, in order, in a sentence. The documents
    in doc_order if any (see _search_docs_in_order)."""
    word_groups = get_word_groups(f"{hitlist_filename}.terms")
    if len(word_groups) <= 1:
        search_word(db_path, hitlist_filename, overflow_words, corpus=corpus, doc_order=doc_order)
        return
    with lmdb_env(f"{db_path}/words.lmdb") as env, env.begin(buffers=True) as txn:
        group_arrays = [_load_word_arrays(db_path, txn, g, overflow_words) for g in word_groups]
        if not all(group_arrays):
            return
        if corpus is not None:  # (those of the forms of a group at the same byte offset in the order they were merged)
            group_arrays = [merge_order(arrays) for arrays in group_arrays]
        with hitlist_writer(hitlist_filename, hit_bytes=4 * (9 + 2 * (len(word_groups) - 1))) as output_file:
            _search_docs(
                output_file, _phrase_docs, _Forms(group_arrays), corpus, 9 + 2 * (len(word_groups) - 1),
                doc_order=doc_order
            )


def search_cooccurrences(db_path, hitlist_filename, overflow_words, cooc_order, corpus=None, level=None,
                         max_distance=0, exact_distance=False, phrases=None, doc_order=None, limit=None):
    """Search for a word of each group of the query in a text object (level: the sentence, or the paragraph), in query
    order with cooc_order, and with max_distance, whose span, from the first word to the last, is at most max_distance
    words (with exact_distance, exactly). n groups side by side span n - 1. phrases are the number of word groups of
    each term of the query (see Query.phrase_lengths), if any is a phrase: a phrase is one term, one word of the
    span. The documents in doc_order if any (see _search_docs_in_order). The hits take limit bytes at most, if not
    None: past it, the search stops, raising TooManyResults (see HitlistWriter)."""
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

    # Keep transaction open for the entire processing to use zero-copy views
    with lmdb_env(f"{db_path}/words.lmdb") as env, env.begin(buffers=True) as txn:
        group_arrays = [_load_word_arrays(db_path, txn, g, overflow_words) for g in word_groups]
        with hitlist_writer(hitlist_filename, limit, 4 * (9 + 2 * (n_groups - 1))) as output_file:
            if not all(group_arrays):
                return
            if n_groups == 2 and not phrase_words:
                _search_docs(
                    output_file, _two_groups_docs, _Forms(group_arrays), corpus, 11, cooc_slice, cooc_order,
                    max_distance, exact_distance, dedup, pending=_no_hits(2), doc_order=doc_order
                )
            else:
                _search_docs(
                    output_file, _n_groups_docs, _Forms(group_arrays), corpus, 9 + 2 * (n_groups - 1), cooc_slice,
                    cooc_order, max_distance, exact_distance, phrase_next, phrase_words, dedup,
                    pending=_no_sentences(n_groups), doc_order=doc_order
                )


def warm_up():
    """Compile the search kernels, or load them from Numba's cache, for the arguments searches give them: done by a
    process before it forks the workers that search (gunicorn's preload_app), it spares each worker the wait in its
    first searches (the first call of a kernel in a process takes a few hundred milliseconds)."""
    hits = np.zeros((4, 9), dtype=np.uint32)
    hits[:, :6] = 1  # one sentence of document 1
    hits[:, 7] = np.arange(1, 5)
    hits[:, 8] = 10 * np.arange(4)
    first, second, third = hits[[0, 2]], hits[[1]], hits[[3]]
    out = io.BytesIO()
    for corpus in (None, np.array([[1, 1, 0, 0, 0, 0, 0]], dtype=np.uint32)):
        _search_docs(out, _one_group_docs, _Forms([[first, second]]), corpus, 9)
        _search_docs(  # (in an order of documents: see _search_docs_in_order)
            out, _one_group_docs, _Forms([[first, second]]), corpus, 9,
            doc_order=(np.array([1], dtype=np.uint32), np.array([4], dtype=np.int64))
        )
        _search_docs(out, _phrase_docs, _Forms([[first], [second]]), corpus, 11)
        _search_docs(
            out, _two_groups_docs, _Forms([[first], [second]]), corpus, 11, 6, False, 10, False, False,
            pending=_no_hits(2)
        )
        for phrase_next, phrase_words in ((None, 0), (np.array([True, False, False]), 1)):
            _search_docs(
                out, _n_groups_docs, _Forms([[first], [second], [third]]), corpus, 13, 6, False, 10, False,
                phrase_next, phrase_words, False, pending=_no_sentences(3)
            )
