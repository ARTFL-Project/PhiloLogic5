#!/var/lib/philologic5/philologic_env/bin/python3

import os
import sys
import threading
import time
from bisect import bisect_left, bisect_right
from contextlib import ExitStack
from pathlib import Path

import numba
import numpy as np
import regex as re

from philologic.runtime import HitList
from philologic.runtime.attribute_terms import Term, attribute_term, without_excluded
from philologic.runtime.exceptions import BadRequest
from philologic.runtime.hitlist_dir import cooccurrence_hitlist_limit
from philologic.runtime.hits import (
    BYTE,
    DERIVED,
    INDEX,
    ROW_COLUMNS,
    ROW_SHIFT,
    Hits,
    doc_from,
    doc_of,
    field_at,
    gather,
    hits_layout,
    derived_hits,
    index_path,
    key_at,
    layouts,
    no_hits,
    overflow_file,
    rows,
    rows_at,
    set_skips,
    skip_at,
    skips_from,
    tables,
)
from philologic.runtime.lmdb_env import lmdb_env
from philologic.runtime.QuerySyntax import group_terms, parse_query, quoted_text
from philologic.runtime.word_properties import hits_with_properties, keys_with_properties, property_names
from philologic.utils.ligatures import ligatures_as_letters


def _load_word_arrays(db_path, txn, words, overflow_words, excluded=()):
    """The Hits of each of words that has some (see _words_hits), in their order, not merged."""
    return [hits for hits in _words_hits(db_path, txn, words, overflow_words, excluded) if hits is not None]


def _words_hits(db_path, txn, words, overflow_words, excluded=()):
    """_word_hits of each of words, in their order: those of words with several properties found together (see
    word_properties.keys_with_properties); those of lemmas without the words of the forms their group excludes
    (excluded, see attribute_terms.without_excluded), whose keys aren't forms (lemma:say NOT said)"""
    found, with_colons = [], []
    for word in words:
        if ":" in word:
            with_colons.append(len(found))
            found.append(None)
        else:
            hits = _stored_hits(db_path, txn, word, overflow_words)
            found.append(hits if hits is not None and len(hits) > 0 else None)
    if with_colons:
        stored = lambda key: _stored_hits(db_path, txn, key, overflow_words)  # noqa: E731
        for i, hits in zip(with_colons, keys_with_properties(db_path, [words[i] for i in with_colons], stored)):
            hits = stored(words[i]) if hits is None else hits
            found[i] = hits if hits is not None and len(hits) > 0 else None
    lemmas = [i for i, word in enumerate(words) if word.startswith("lemma:") and found[i] is not None]
    if excluded and lemmas:
        for i, hits in zip(lemmas, without_excluded(db_path, [found[i] for i in lemmas], excluded)):
            found[i] = hits if len(hits) > 0 else None
    return found


def _stored_value(db_path, txn, key, overflow_words):
    """The value the index has under a key, None if none: its LMDB value, or its overflow file"""
    if key not in overflow_words:
        return txn.get(key.encode("utf8"))
    return overflow_file(db_path, key)


def _stored_hits(db_path, txn, word, overflow_words):
    """The Hits the index has under a key (see hits.py), None if none: zero-copy views of its LMDB value, or of its
    overflow file (those of another key, but some, if its value is made of the other's: see hits.derived_hits)"""
    if word not in overflow_words:
        value = txn.get(word.encode("utf8"))
        if not value:
            return None
    else:
        value = overflow_file(db_path, word)
    data = np.frombuffer(value, dtype=np.uint64)  # (as hits.stored)
    if not data.flags.aligned:
        data = data.copy()
    n = int(data[0])
    if n < DERIVED:
        return Hits(data, n)
    return derived_hits(data, lambda key: _stored_value(db_path, txn, key, overflow_words), word)


def _word_hits(db_path, txn, word, overflow_words):
    """The hits of a key of the .terms file: those the index has under it, or those of a word with several properties
    (see word_properties). None if none."""
    if ":" not in word:  # (a word alone: no properties)
        return _stored_hits(db_path, txn, word, overflow_words)
    hits = hits_with_properties(db_path, word, lambda key: _stored_hits(db_path, txn, key, overflow_words))
    if hits is None:
        return _stored_hits(db_path, txn, word, overflow_words)
    return hits if len(hits) > 0 else None


@numba.jit(nopython=True, cache=True, nogil=True)
def _first_hits(lay, firsts, takes, starts):
    """The first takes[f] hits of each value f of layouts lay from hit firsts[f], but those to skip (see
    hits.set_skips): each one's (document, byte offset), as doc << 32 | byte, and its reference (f << 40 | its index),
    value after value"""
    total = takes.sum()
    order = np.empty(total, dtype=np.uint64)
    refs = np.empty(total, dtype=np.uint64)
    r = 0
    for f in range(lay.shape[1]):
        doc = doc_of(starts, key_at(lay, f, firsts[f])) if takes[f] else 0
        j = skips_from(lay, f, firsts[f])
        i = firsts[f]
        taken = 0
        while taken < takes[f]:
            if j < lay[5, f] and skip_at(lay, f, j) == i:
                i += 1
                j += 1
                continue
            doc = doc_from(starts, key_at(lay, f, i), doc)  # (a value's hits are in order)
            order[r] = (np.uint64(doc) << np.uint64(32)) | field_at(lay, f, i, BYTE)
            refs[r] = (np.uint64(f) << np.uint64(40)) | np.uint64(i)
            r += 1
            i += 1
            taken += 1
    return order, refs


def _partial_merge_first_n(arrays, n, starts):
    """Extract the first n globally-sorted hits from k sorted arrays (Hits, see hits.py; starts, where the sentences
    of each document start among the rows of the sentence table their keys have, see hits.doc_starts).

    Uses numpy sampling: the first n globally-sorted hits from k sorted arrays
    must come from the first n elements of each individual array. Those at the same place come in the order of
    arrays. Nor can they be of an array whose first hit is in a document after those of the first hits of n others
    (each of these has one before its hits): only those of the others are read.

    Returns (first_n, remaining_slices) where first_n are those hits, as a value of their own, and remaining_slices[i]
    is the unconsumed tail of arrays[i].
    """
    lengths = np.fromiter((len(arr) for arr in arrays), dtype=np.int64, count=len(arrays))
    forms = np.flatnonzero(lengths)
    if not len(forms):
        return no_hits(), [arr[0:0] for arr in arrays]
    if len(forms) > n:
        first_keys = np.fromiter(
            (
                arr.data[1 + (arr.start if arr.skips is None else arr.index_of(0))]
                for arr in (arrays[i] for i in forms.tolist())
            ),
            dtype=np.uint64,
            count=len(forms),
        )
        first_docs = np.searchsorted(starts, (first_keys >> np.uint64(ROW_SHIFT)).astype(np.int64), side="right")
        forms = forms[first_docs <= np.partition(first_docs, n - 1)[n - 1]]
    chosen = [arrays[i] for i in forms.tolist()]

    takes = np.minimum(lengths[forms], n)
    lay = layouts(np.array([arr.data.ctypes.data for arr in chosen], dtype=np.int64))
    for f in [f for f, arr in enumerate(chosen) if arr.skips is not None]:
        set_skips(lay, f, chosen[f])
    firsts = np.array([arr.start for arr in chosen], dtype=np.int64)
    sources = np.repeat(forms, takes)

    # By (doc_id, byte_offset): the n smallest, found without sorting them all (of thousands of forms, a lot), sorted
    key, refs = _first_hits(lay, firsts, takes, starts)
    candidates = np.flatnonzero(key <= np.partition(key, n - 1)[n - 1]) if len(key) > n else np.arange(len(key))
    sort_idx = candidates[np.argsort(key[candidates], kind="stable")][:n]
    first_n = Hits(gather(lay, refs[sort_idx]), len(sort_idx))

    # Count how many elements from each original array were consumed
    consumed = np.bincount(sources[sort_idx], minlength=len(arrays))
    remaining = list(arrays)
    for i in np.flatnonzero(consumed).tolist():
        remaining[i] = arrays[i][int(consumed[i]) :]

    return first_n, remaining


def merge_order(arrays):
    """The forms of a word (their hit arrays) in the order whose hits come first among those at the same byte offset
    (the words a contraction is split into): as merging them two by two did, two in their order, more from the
    shortest."""
    return arrays if len(arrays) <= 2 else sorted(arrays, key=len)


def __filter_philo_ids_on_void(corpus_philo_ids, philo_ids):
    """Filter philo_ids based on corpus metadata."""

    def __rows_as_void(rows):
        arr_contiguous = np.ascontiguousarray(rows) # ensure array is C-contiguous for a valid view
        # Create a dtype for a row; itemsize is element_size_in_bytes * num_columns
        void_dtype = np.dtype((np.void, arr_contiguous.dtype.itemsize * arr_contiguous.shape[1]))
        return arr_contiguous.view(void_dtype).ravel()

    corpus_philo_ids_void = __rows_as_void(corpus_philo_ids)
    philo_ids_void = __rows_as_void(philo_ids)
    matching_indices_void = np.isin(philo_ids_void, corpus_philo_ids_void)
    return matching_indices_void


def filter_philo_ids(corpus_philo_ids, philo_ids) -> np.ndarray:
    """Filter philo_ids to only include hits matching corpus metadata.

    corpus_philo_ids are the object ids of the metadata corpus (see HitList.read_array). Both arrays are sorted by
    doc_id (column 0). We use bisect binary search directly on the strided column view — O(m·log n) with no contiguous
    copy, avoiding numpy searchsorted's implicit copy of the full column.
    """
    if len(philo_ids) == 0:
        return philo_ids
    if len(corpus_philo_ids) == 0:
        return np.empty((0, philo_ids.shape[1]), dtype=philo_ids.dtype)


    # Narrow philo_ids to the doc range covered by the corpus.
    # bisect on the strided view avoids numpy's O(n) contiguous copy.
    doc_col = philo_ids[:, 0]
    first_doc = int(corpus_philo_ids[0, 0])
    last_doc = int(corpus_philo_ids[-1, 0])
    lo = bisect_left(doc_col, first_doc)
    hi = bisect_right(doc_col, last_doc)
    philo_ids = philo_ids[lo:hi]
    if len(philo_ids) == 0:
        return philo_ids

    # Determine corpus object level (number of non-zero columns per row).
    corpus_padded = np.pad(corpus_philo_ids, ((0, 0), (0, 1)), "constant", constant_values=0)
    actual_corpus_lengths = np.argmax(corpus_padded == 0, axis=1)
    uniform = np.all(actual_corpus_lengths == actual_corpus_lengths[0])
    object_level = int(actual_corpus_lengths[0]) if uniform else None

    # Collect hits for each corpus doc via bisect on the narrowed strided view.
    doc_col = philo_ids[:, 0]
    empty = np.empty((0, philo_ids.shape[1]), dtype=philo_ids.dtype)

    if object_level == 1:
        # Doc-level corpus: bisect gives exact matches, no further filtering.
        slices = []
        for doc_id in corpus_philo_ids[:, 0]:
            d = int(doc_id)
            s = bisect_left(doc_col, d)
            e = bisect_right(doc_col, d)
            if e > s:
                slices.append(philo_ids[s:e])
        return np.concatenate(slices) if slices else empty

    # Multi-level or mixed-level corpus: narrow by doc_id first, then use
    # np.isin on the reduced array for precise multi-column matching.
    corpus_unique_docs = np.unique(corpus_philo_ids[:, 0])
    slices = []
    for doc_id in corpus_unique_docs:
        d = int(doc_id)
        s = bisect_left(doc_col, d)
        e = bisect_right(doc_col, d)
        if e > s:
            slices.append(philo_ids[s:e])
    if not slices:
        return empty
    philo_ids = np.concatenate(slices)

    if uniform:
        matching = __filter_philo_ids_on_void(corpus_philo_ids[:, :object_level], philo_ids[:, :object_level])
        return philo_ids[matching]
    else:
        unique_lengths = np.unique(actual_corpus_lengths)
        overall_mask = np.zeros(len(philo_ids), dtype=bool)
        for current_len in unique_lengths:
            relevant = corpus_philo_ids[actual_corpus_lengths == current_len, :current_len]
            overall_mask |= __filter_philo_ids_on_void(relevant, philo_ids[:, :current_len])
        return philo_ids[overall_mask]


EARLY_FLUSH_HITS = 100  # hits a search writes out at once, enough for a first page
_ROW_BATCH = (1 << 20) // (4 * ROW_COLUMNS)  # rows _write_rows makes at once: a buffer of 1 MB, kept by each thread
_row_batches = threading.local()


def _write_rows(output_file, hits, division_ids, hitlist_filename=None):
    """Write the rows of Hits (see hits.rows) with an early flush so the HitList reader can see the first page
    immediately; then, with hitlist_filename, the number of hits (see write_total). The rows are made a batch at a
    time, in a buffer the thread keeps for the next search."""
    batch = getattr(_row_batches, "rows", None)
    if batch is None:
        batch = _row_batches.rows = np.empty((_ROW_BATCH, ROW_COLUMNS), dtype=np.uint32)
    lay = hits_layout(hits)
    done = hits.index_of(EARLY_FLUSH_HITS)
    output_file.write(batch[: rows_at(lay, 0, hits.start, done, division_ids, batch, 0)])
    output_file.flush()
    if hitlist_filename is not None:
        write_total(hitlist_filename, len(hits))
    while done < hits.n:
        end = min(hits.n, done + len(batch))
        output_file.write(batch[: rows_at(lay, 0, done, end, division_ids, batch, 0)])
        done = end


def write_total(hitlist_filename, total):
    """Tell readers the number of hits a search will have written once done, as soon as it knows it (see
    HitList.total): in the .total file of its hitlist, written whole under a temporary name."""
    tmp = f"{hitlist_filename}.total.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf8") as total_file:
        total_file.write(str(total))
    os.replace(tmp, f"{hitlist_filename}.total")


def search_word(db_path, hitlist_filename, overflow_words, corpus=None, doc_order=None, attributes=None):
    """Search for a single word: the words of the .terms file, one a line (lemma:νῦν δή is one), the forms of the term
    (as the index has them, each in index order). The hits of one form are written as the index has them; those of
    several, or only those in the metadata corpus, document after document, by byte offset in each (see merge_order
    for those at the same one). Without a corpus, all the hits of its forms: their number is known at once (see
    write_total). The documents in doc_order if any (see multi_word_search._search_docs_in_order), each one's hits as
    without it. With attributes, the forms each group excludes (see _run_search), the words may be terms of word
    properties alone (see multi_word_search.search_terms), and lemmas lose the words of those forms (see
    _words_hits)."""
    with open(f"{hitlist_filename}.terms", "r", encoding="utf8") as terms_file:
        words = [line.strip() for line in terms_file if line.strip()]
    if attributes:
        from philologic.runtime.multi_word_search import search_terms  # (it imports this module)

        if search_terms(db_path, hitlist_filename, words, overflow_words, corpus, doc_order, attributes[0]):
            return
    with lmdb_env(index_path(db_path)) as env:
        with env.begin(buffers=True) as txn, HitList.hitlist_writer(hitlist_filename) as output_file:
            small_tables = tables(db_path)
            excluded = attributes[0] if attributes else ()
            if len(words) == 1 and corpus is None and doc_order is None:
                hits = _words_hits(db_path, txn, words, overflow_words, excluded)[0]
                _write_rows(output_file, no_hits() if hits is None else hits, small_tables[1], hitlist_filename)
                return
            arrays = _load_word_arrays(db_path, txn, words, overflow_words, excluded)
            if not arrays:
                if corpus is None:
                    write_total(hitlist_filename, 0)
                return
            from philologic.runtime.multi_word_search import search_forms  # (it imports this module)

            head = None
            if corpus is None:
                total = sum(len(hits) for hits in arrays)
                if len(words) > 1:
                    # the first hits at once (those of the forms in their order first at the same byte offset)
                    head, rest = _partial_merge_first_n(arrays, EARLY_FLUSH_HITS, small_tables[0])
                    arrays = [hits for hits in rest if len(hits) > 0]
                if doc_order is None:
                    output_file.write(rows(head, small_tables[1]))
                    output_file.flush()
                    head = None
                write_total(hitlist_filename, total)
                time.sleep(0)  # (the GIL to a reader waiting for them)
            if head is not None and not arrays:  # (all its hits among the first)
                arrays, head = [head], None
            if arrays:
                head_rows = None if head is None else rows(head, small_tables[1])
                search_forms(output_file, merge_order(arrays), corpus, small_tables, doc_order, head_rows)


def get_word_array(txn, word, overflow_words, db_path):
    """The Hits of a key (see hits.py), from the index, or those of a word with several properties"""
    hits = _word_hits(db_path, txn, word, overflow_words)
    return no_hits() if hits is None else hits


def get_word_groups(terms_file):
    """The words each group of the query expanded to, from its .terms file: one per line, with a blank line between
    groups. A group that matches no word is kept, empty: a search that did without it would write hits of fewer words
    than readers take them to have (see words_per_hit), and they would be the hits of another query."""
    word_groups = [[]]
    with open(terms_file, "r", encoding="utf8") as terms_file:
        for line in terms_file:
            word = line.strip()
            if word:
                word_groups[-1].append(word)
            else:
                word_groups.append([])
    return word_groups


def words_per_hit(method, split):
    """The number of words in each hit of a search for the query groups split: single_term searches merge the words
    of every group into hits of one word."""
    return 1 if method == "single_term" else len(split)


def has_attribute_terms(split, names):
    """Whether the query groups split have terms of word properties alone (see attribute_terms; names, those of the
    database), quoted or not"""
    return any(
        attribute_term(quoted_text(token) if kind == "QUOTE" else token, names)
        for group in split
        for kind, token in group
        if kind in ("ATTR", "QUOTE")
    )


def query_terms(db, qs):
    """The terms of word properties alone of query qs (attribute_terms.Term, with the forms each one's group excludes:
    see term_expansion.excluded_forms), in their order: what the reports tell the words of the query by"""
    split = split_terms(group_terms(parse_query(qs, query_patterns=db.locals.query_patterns)))
    names = property_names(db.path)
    if not has_attribute_terms(split, names):
        return []
    from philologic.runtime.term_expansion import excluded_forms  # (lazy, as in write_terms_file)

    exclusions = excluded_forms(
        split,
        db.path + "/frequencies/normalized_word_frequencies",
        db.locals.ascii_conversion,
        db.locals["lowercase_index"],
        db.locals["flatten_ligatures"],
    )
    terms = []
    for group, excluded in zip(split, exclusions):
        for kind, token in group:
            if kind == "NOT":
                break
            pairs = attribute_term(quoted_text(token) if kind == "QUOTE" else token, names)
            if kind in ("ATTR", "QUOTE") and pairs:
                terms.append(Term(pairs, frozenset(excluded)))
    return terms


def write_terms_file(filename, split, frequency_file, ascii_conversion, lowercase_index, flatten_ligatures=False):
    """Write the expanded search terms of a query to filename.terms.

    Readers (e.g. collocation) wait for .terms to exist, so it has to appear complete: write it under a
    temporary name and rename it, even if expansion fails, so that no reader waits forever. Returns the forms each
    group excludes (see term_expansion.expand_query_not).
    """
    # Lazy import to avoid circular dependency
    from philologic.runtime.term_expansion import expand_query_not

    terms_tmp = f"{filename}.terms.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(terms_tmp, "w", encoding="utf8") as terms_file:
            return expand_query_not(
                split, frequency_file, terms_file, ascii_conversion, lowercase_index, flatten_ligatures
            )
    finally:
        os.replace(terms_tmp, f"{filename}.terms")


def rewrite_terms_file(db, qs, filename):
    """Write filename.terms again for query qs, for a finished search whose .terms file was removed."""
    split = split_terms(group_terms(parse_query(qs, query_patterns=db.locals.query_patterns)))
    frequency_file = db.path + "/frequencies/normalized_word_frequencies"
    write_terms_file(
        filename,
        split,
        frequency_file,
        db.locals.ascii_conversion,
        db.locals["lowercase_index"],
        db.locals["flatten_ligatures"],
    )


# The searches of co-occurrences: whether they are in query order, at exactly the distance, and in a text object
# (rather than within the distance)
COOCCURRENCE_METHODS = {
    "phrase_unordered": (False, False, False),
    "proxy_ordered": (True, False, False),
    "proxy_unordered": (False, False, False),
    "exact_cooc_ordered": (True, True, False),
    "exact_cooc_unordered": (False, True, False),
    "sentence_ordered": (True, False, True),
    "sentence_unordered": (False, False, True),
}


def _run_search(db_path, filename, split, frequency_file, ascii_conversion, lowercase_index, flatten_ligatures,
                method, method_arg, overflow_words, object_level, corpus, lock, phrases=None, doc_sort=None):
    """Run search in a background thread. Always finishes the hitlist: as failed if the search raises, as refused if
    it stops for having too many results (see HitList.HitlistWriter: a co-occurrence search's hits may take
    cooccurrence_hitlist_limit bytes). phrases are the number of groups of split each term of the query is (see
    phrase_lengths). With doc_sort, fields of documents (see HitList.sorts_documents), its hits are written sorted by
    them."""
    # (multi_word_search imports this module)
    from philologic.runtime.multi_word_search import search_cooccurrences, search_phrase

    try:
        exclusions = write_terms_file(
            filename, split, frequency_file, ascii_conversion, lowercase_index, flatten_ligatures
        )
        # (with terms of word properties alone or exclusions, the forms each group excludes, which the words of those
        # terms and of lemmas can't be)
        attributes = exclusions if any(exclusions) or has_attribute_terms(split, property_names(db_path)) else None
        doc_order = HitList.docs_in_sort_order(db_path, doc_sort, ascii_conversion) if doc_sort else None

        if phrases is not None and len(phrases) == 1 and method not in ("single_term", "phrase_ordered"):
            # The query is one phrase, a unit for the other searches: whatever they ask of it, it is the phrase
            method = "phrase_ordered"
        # The span of a match, from its first term to its last: no distance means side by side, which for n terms
        # is n - 1 (check_method refuses distances below that). A phrase is one term.
        n_terms = len(phrases) if phrases is not None else len(split)
        span = int(method_arg) if method_arg and int(method_arg) > 0 else max(n_terms - 1, 1)
        if method == "single_term":
            search_word(db_path, filename, overflow_words, corpus=corpus, doc_order=doc_order, attributes=attributes)
        elif method == "phrase_ordered":
            search_phrase(db_path, filename, overflow_words, corpus=corpus, doc_order=doc_order, attributes=attributes)
        elif method in COOCCURRENCE_METHODS:
            ordered, exact, in_object = COOCCURRENCE_METHODS[method]
            search_cooccurrences(
                db_path, filename, overflow_words, ordered, corpus=corpus, level=object_level if in_object else None,
                max_distance=0 if in_object else span, exact_distance=exact, phrases=phrases, doc_order=doc_order,
                limit=cooccurrence_hitlist_limit(), attributes=attributes,
            )
    except HitList.TooManyResults as refusal:
        HitList.refuse_hitlist(filename, lock, str(refusal))
        return
    except BaseException:
        # What it holds is not the result: don't let it pass for one, and have the next request search again
        HitList.fail_hitlist(filename, lock)
        raise
    HitList.finish_hitlist(filename, lock, f"{method} search complete\n")


def start_search(
    db, terms, filename, lock=None, corpus=None, method=None, method_arg=None, object_level="sent", doc_sort=None
):
    """Start the search for terms into filename in a background thread, which releases lock (see
    HitList.claim_hitlist) once done. Returns the number of words per hit. With doc_sort, fields of documents (see
    HitList.sorts_documents), the hits are written sorted by them."""
    parsed = parse_query(terms, query_patterns=db.locals.query_patterns)
    grouped = group_terms(parsed)
    split = split_terms(grouped)
    frequency_file = db.path + "/frequencies/normalized_word_frequencies"
    thread = threading.Thread(
        target=_run_search,
        args=(
            db.path, filename, split, frequency_file,
            db.locals.ascii_conversion, db.locals["lowercase_index"], db.locals["flatten_ligatures"],
            method, method_arg, db.locals.overflow_words, object_level, corpus, lock, phrase_lengths(grouped),
            doc_sort,
        ),
        daemon=True,
    )
    thread.start()
    if lock is not None:
        lock.hand_over()  # the thread finishes the hitlist whatever happens, so errors here must not undo the claim
    return words_per_hit(method, split)


def query(
    db,
    terms,
    corpus=None,
    method=None,
    method_arg=None,
    filename="",
    query_debug=False,
    sort_order=None,
    raw_results=False,
    raw_bytes=False,
    ascii_conversion=True,
    object_level="sent",
    lock=None,
    doc_sort=None,
):
    """Runs concordance queries. With doc_sort, fields of documents (see HitList.sorts_documents), the search writes
    its hits sorted by them (rather than have them sorted by sort_order once all are found)."""
    sys.stdout.flush()
    if not filename:
        filename = os.path.join(db.hitlist_dir, str(os.getpid()) + ".hitlist")
    if not os.path.exists(filename):
        Path(filename).touch()

    words_per_hit = start_search(db, terms, filename, lock, corpus, method, method_arg, object_level, doc_sort)

    hits = HitList.HitList(
        filename,
        words_per_hit,
        db,
        method=method,
        sort_order=sort_order,
        raw=raw_results,
        raw_bytes=raw_bytes,
        ascii_conversion=ascii_conversion,
    )
    return hits


def get_expanded_query(hitlist):
    fn = hitlist.filename + ".terms"
    query = []
    term = []
    try:
        grep_results = open(fn, "r", encoding="utf8")
    except:
        return []
    for line in grep_results:
        if line == "\n":
            query.append(term)
            term = []
        else:
            term.append('"' + line[:-1] + '"')
    if term:
        query.append(term)
    return query


def check_method(split, method, method_arg, phrases=None):
    """Raise BadRequest for a search of several groups by an unknown method, which found nothing, with a negative
    distance, which had no limit, or with a distance its groups can't fit in. A distance is the span of a match, from
    its first word to its last: n groups side by side already span n - 1, so "within 2" found nothing for 4 words,
    while "within 1" was quietly taken as 3. (One group is searched by single_term whatever the method.) phrases are
    the number of groups of each term (see phrase_lengths): a phrase is one term, one word of the span, and a query of
    one phrase is searched as the phrase whatever the distance."""
    if len(split) < 2 or not method:
        return
    if method not in SEARCH_METHODS:
        raise BadRequest(f"Unknown search method: {method}")
    try:
        distance = int(method_arg)
    except (ValueError, TypeError):
        distance = 0
    if distance < 0:
        raise BadRequest(f"The number of words a search spans can't be negative: {method_arg}")
    terms = len(phrases) if phrases is not None else len(split)
    least = terms - 1
    if method.startswith(("proxy", "exact_cooc")) and 0 < distance < least:
        how = "span exactly" if method.startswith("exact_cooc") else "fit within"
        what = f"{terms} words" if terms == len(split) else f"{terms} terms (a quoted phrase is one)"
        raise BadRequest(
            f"{what} can't {how} {distance} word{'s' if distance > 1 else ''}: side by side, the last is "
            f"already {least} words after the first. Use {least} or more, or no distance to search them side by side"
        )


def check_phrases(grouped):
    """Raise BadRequest for a quoted phrase in a group of several terms ("a b" | c, or c NOT "a b"): a phrase is
    searched as the words of several groups, one each, so it can only be a group of its own. Searched as one word of
    its group, it silently matched nothing, or each of its words. And for NOT with no term before it, which filters
    nothing: the search found nothing."""
    for group in grouped:
        if group and group[0][0] == "NOT":
            raise BadRequest("NOT can only filter the words of a term before it, as in a.* NOT abalone")
        if len(group) > 1:
            for kind, token in group:
                if kind == "QUOTE" and " " in token.strip('"').strip():
                    raise BadRequest(
                        f"{token}: a quoted phrase (or a word this database splits, as at an apostrophe or a hyphen) "
                        "can't be combined with | or NOT, only searched for on its own"
                    )


def _parentheses_pair_up(token):
    """Whether the parentheses of a term pair up within it, as a regex group's do: escaped ones and those of a bracket
    expression aside."""
    depth, in_brackets, i = 0, False, 0
    while i < len(token):
        char = token[i]
        if char == "\\":
            i += 2
            continue
        if in_brackets:
            in_brackets = char != "]"
        elif char == "[":
            in_brackets = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0


def check_parentheses(grouped):
    """Raise BadRequest for a term whose parentheses don't pair up within it. | splits terms before anything else, so
    in (amour|haine), libert(é|e)s? or (Chine | Canton) NOT machine the parentheses meant to group became part of
    terms, which silently matched nothing. Parentheses within a term, as in (re)?faire, are a regex group."""
    for group in grouped:
        for kind, token in group:
            if kind in ("TERM", "LEMMA", "ATTR", "LEMMA_ATTR") and not _parentheses_pair_up(token):
                raise BadRequest(
                    f"{token}: unmatched parenthesis. Remove it: parentheses can't group words or alternatives "
                    "(write amour | haine, or libert[ée]s? for letters)"
                )


def split_terms(grouped):
    split = []
    for group in grouped:
        if len(group) == 1:
            kind, token = group[0]
            if kind == "QUOTE" and len(quoted_text(token).split()) > 1:  # a phrase: one group a word
                for split_tok in quoted_text(token).split():
                    split.append((("QUOTE", '"' + split_tok + '"'),))
            elif kind == "RANGE":
                split.append((("TERM", token),))
            else:
                split.append(group)
        else:
            split.append(group)
    return split


def phrase_lengths(grouped):
    """The number of groups each term of grouped is split into by split_terms, in order: more than one for a quoted
    phrase, whose words searches of terms in a sentence or within n words keep together, in order, as one term. Within
    n words of a phrase is within n words of its first or last word."""
    lengths = []
    for group in grouped:
        kind, token = group[0]
        if len(group) == 1 and kind == "QUOTE" and len(quoted_text(token).split()) > 1:  # as split_terms splits it
            lengths.append(len(quoted_text(token).split()))
        else:
            lengths.append(1)
    return lengths


# Typographic apostrophes and hyphens as their ASCII twins, which the index's normalization (unidecode, with
# ascii_conversion) already makes them, and the em dash, which separates words, as a space
TYPOGRAPHIC_TWINS = str.maketrans(
    {
        "\u2019": "'",  # ’
        "\u2018": "'",  # ‘
        "\u02bc": "'",  # ʼ
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u2012": "-",  # figure dash
        "\u2013": "-",  # en dash
        "\u2014": " ",  # em dash
    }
)


# Parts of a search the query_parser_regex rules leave alone: the bracket expressions of regexes, whose hyphens make
# ranges ("[a-z]"), and what follows a colon, the lemma of lemma:peut-être and the attributes of être:pos:VERB (with
# their own bracket expressions), which only get the rules that don't split words
BRACKET_EXPRESSION = r"\[[^\]]*\]"
KEPT_PARTS = re.compile(rf'({BRACKET_EXPRESSION}|:(?:{BRACKET_EXPRESSION}|[^\s|"])+)')


def query_parse(query_terms, config):
    """The search terms query_terms with the database's query_parser_regex rules applied, as hyphens and apostrophes
    turned into spaces (where its index splits words). Not inside the bracket expressions of regexes, whose hyphens
    make ranges ("[a-z]"). Lemmas and the attributes of words (what follows a colon: lemma:peut-être, être:pos:VERB)
    are kept whole, as the index has them: they only get the rules that don't split words (whose replacement has no
    space). (Metadata values have their own grammar: QuerySyntax.parse_metadata_query.)

    A word the rules would change is left whole when the index has it whole: aujourd'hui and peut-être stay words of
    their own in a database whose words spaCy's tokenizer split (see the language load option), where l'homme and
    dit-il are still split, into the words the index has. Quoted words too.

    With ascii_conversion, typographic apostrophes and hyphens (’, ‐, –) are first made their ASCII twins, so that the
    rules for ' and - apply to them too: aujourd’hui gave 0 where aujourd'hui gives 61,505 in frantext. Without it,
    the index keeps forms as they are, so they are left alone, as they are in lemmas and attributes, which the tagger
    gives as the text has them."""
    db_locals = getattr(config, "db_locals", None)
    twins = db_locals is not None and db_locals["ascii_conversion"] is True
    rules = config.query_parser_regex
    parts = KEPT_PARTS.split(query_terms)
    with IndexedWords(config) as indexed:
        for i in range(0, len(parts), 2):  # those between the kept ones
            text = parts[i].translate(TYPOGRAPHIC_TWINS) if twins else parts[i]
            parts[i] = apply_rules(text, rules)
            if parts[i] == text:  # most often: nothing to rewrite, so no word to look up
                continue
            pieces, start = [], 0  # the rules apply to all but the words left whole
            for word in re.finditer(r"\S+", text):
                if NOT_A_WORD_CHARACTER.search(word.group()) and indexed(word.group().strip('"')):
                    pieces += [apply_rules(text[start : word.start()], rules), word.group()]
                    start = word.end()
            if pieces:
                parts[i] = "".join(pieces) + apply_rules(text[start:], rules)
    whole_word_rules = [rule for rule in rules if not re.search(r"\s", rule[1])]
    for i in range(1, len(parts), 2):
        if parts[i].startswith(":"):
            pieces = re.split(rf"({BRACKET_EXPRESSION})", parts[i])
            for j in range(0, len(pieces), 2):
                pieces[j] = apply_rules(pieces[j], whole_word_rules)
            parts[i] = "".join(pieces)
    return "".join(parts)


NOT_A_WORD_CHARACTER = re.compile(r"[^\p{L}\p{M}\p{N}]")  # in a word the rules may split, which the index may have


def apply_rules(text, rules):
    """text with the query_parser_regex rules applied"""
    for pattern, replacement in rules:
        text = re.sub(rf"{pattern}", rf"{replacement}", text)
    return text


class IndexedWords:
    """Whether the index of the database of a web config has a word (as a search for it would find it), its index
    opened the first time it's asked: with ascii_conversion, norm_word.lmdb, and the unaccented words for a word with a
    letter of another script than Latin, or in Latin letters with the database's transliteration (see
    term_expansion._foldings)"""

    def __init__(self, config):
        db_path = getattr(config, "db_path", None)
        self.path = None
        if db_path:
            self.ascii_conversion = config.db_locals["ascii_conversion"] is True
            self.lowercase = config.db_locals["lowercase_index"] is not False
            self.flatten_ligatures = config.db_locals["flatten_ligatures"] is True
            index = "frequencies/normalized_word_frequencies.lmdb" if self.ascii_conversion else INDEX
            self.path = os.path.join(db_path, "data", index)
        self.txn = None
        self.context = ExitStack()

    def __enter__(self):
        return self

    def __call__(self, word):
        if self.path is None or not word:
            return False
        if self.txn is None:
            if not os.path.exists(self.path):
                self.path = None
                return False
            if self.ascii_conversion:
                from philologic.runtime.term_expansion import _norm_txn  # lazy, as in write_terms_file

                self.txn = self.context.enter_context(_norm_txn(self.path.removesuffix(".lmdb"), True))
            else:
                env = self.context.enter_context(lmdb_env(self.path))
                self.txn = self.context.enter_context(env.begin(buffers=True))
        if self.ascii_conversion:
            from philologic.runtime.term_expansion import _foldings

            for txn, normalize, keep in _foldings(self.txn, word, self.lowercase):
                key = normalize(word).encode("utf-8")
                forms = txn.get(key) if key else None
                if forms is not None and (keep is None or any(map(keep, bytes(forms).decode("utf-8").split("\x00")))):
                    return True
            return False
        word = word.lower() if self.lowercase else word
        if self.flatten_ligatures:  # as the index has it
            word = ligatures_as_letters(word)
        # with a long s, as an s too, as loads index it (and as it is, as they did before)
        return any(self.txn.get(form.encode("utf-8")) is not None for form in {word, word.replace("ſ", "s")})

    def __exit__(self, *exception):
        self.context.close()


# The search methods: those of the search form, and those they resolve to (which links of the client use too)
SEARCH_METHODS = {
    "proxy", "exact_cooc", "sentence", "single_term", "phrase_ordered", "phrase_unordered", "proxy_ordered",
    "proxy_unordered", "exact_cooc_ordered", "exact_cooc_unordered", "sentence_ordered", "sentence_unordered",
}

# More words than any sentence has: a longer distance is no limit, and would overflow the kernels' integers
MAX_DISTANCE = 1_000_000


def resolve_method(q, method, method_arg, cooc_order, query_patterns=None):
    """Resolve user-facing search parameters into internal method name and arg.

    Takes the raw query string, method name, method_arg, and cooc_order from
    the request and returns the (method, arg) pair used by the search engine.
    query_patterns are the database's, if it has its own (see parse_query).
    """
    # Query groups, as the search sees them: '"républicain""vertu"' has two, 'a | b' one
    groups = split_terms(group_terms(parse_query(q, query_patterns=query_patterns)))
    method = method or "proxy"
    try:
        arg = int(method_arg)
    except (ValueError, TypeError):
        arg = 0
    arg = min(arg, MAX_DISTANCE)
    if len(groups) == 1:
        method = "single_term"
    elif arg == 0 and method in ("proxy", "exact_cooc"):
        if cooc_order == "yes":
            method = "phrase_ordered"
        else:
            method = "phrase_unordered"
    if method == "proxy":
        if cooc_order == "yes" and arg > 0:
            method = "proxy_ordered"
        else:
            method = "proxy_unordered"
    elif method == "exact_cooc":
        if cooc_order == "yes":
            method = "exact_cooc_ordered"
        else:
            method = "exact_cooc_unordered"
    elif method == "sentence":
        arg = 6
        if cooc_order == "yes":
            method = "sentence_ordered"
        else:
            method = "sentence_unordered"
    return method, str(arg)


if __name__ == "__main__":
    path = sys.argv[1]
    terms = sys.argv[2:]
    parsed = parse_query(" ".join(terms))
    print("PARSED:", parsed, file=sys.stderr)
    grouped = group_terms(parsed)
    print("GROUPED:", grouped, file=sys.stderr)
    split = split_terms(grouped)
    print("parsed %d terms:" % len(split), split, file=sys.stderr)
