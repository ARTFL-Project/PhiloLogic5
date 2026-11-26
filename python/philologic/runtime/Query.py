#!/var/lib/philologic5/philologic_env/bin/python3

import hashlib
import os
import sys
import threading
from bisect import bisect_left, bisect_right
from pathlib import Path

# Set Numba cache directory BEFORE importing numba — otherwise Numba resolves
# its cache locator using the default (write next to source file), which fails
# when the source is in a read-only site-packages directory.
_cache_dir = os.environ.get("NUMBA_CACHE_DIR", "/var/lib/philologic5/numba_cache")
if not os.access(_cache_dir, os.W_OK):
    _cache_dir = f"/tmp/philologic_numba_cache_{os.getuid()}"
    os.makedirs(_cache_dir, mode=0o755, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = _cache_dir

import numba
import numpy as np
import regex as re

numba.config.CACHE_DIR = _cache_dir

from philologic.runtime import HitList
from philologic.runtime.exceptions import BadRequest
from philologic.runtime.lmdb_env import lmdb_env
from philologic.runtime.QuerySyntax import group_terms, parse_query, quoted_text
from philologic.runtime.word_properties import hits_with_properties
from philologic.utils.ligatures import ligatures_as_letters


@numba.jit(nopython=True, cache=True, nogil=True)
def _merge_two_sorted_arrays(arr1, arr2):
    """Merge two sorted hit arrays using two-way merge (O(n)).

    Arrays must be sorted by (doc_id, byte_offset) where doc_id is column 0
    and byte_offset is column 8.
    """
    n1, n2 = len(arr1), len(arr2)
    result = np.empty((n1 + n2, 9), dtype=np.uint32)

    i, j, k = 0, 0, 0
    while i < n1 and j < n2:
        # Compare (doc_id, byte_offset)
        doc1, byte1 = arr1[i, 0], arr1[i, 8]
        doc2, byte2 = arr2[j, 0], arr2[j, 8]

        if doc1 < doc2 or (doc1 == doc2 and byte1 <= byte2):
            result[k] = arr1[i]
            i += 1
        else:
            result[k] = arr2[j]
            j += 1
        k += 1

    # Copy remaining elements
    while i < n1:
        result[k] = arr1[i]
        i += 1
        k += 1
    while j < n2:
        result[k] = arr2[j]
        j += 1
        k += 1

    return result


def _kway_merge_sorted_arrays(arrays):
    """K-way merge of sorted hit arrays using repeated two-way merges.

    Sorts arrays by size so small arrays merge first, ensuring the largest
    array is only touched once in the final merge step.
    """
    if len(arrays) == 0:
        return np.empty((0, 9), dtype=np.uint32)
    if len(arrays) == 1:
        return np.ascontiguousarray(arrays[0])
    if len(arrays) == 2:
        return _merge_two_sorted_arrays(
            np.ascontiguousarray(arrays[0]),
            np.ascontiguousarray(arrays[1])
        )

    # Sort by size so small arrays merge first. The largest array
    # is only touched once in the final merge.
    arrays = sorted(arrays, key=len)

    while len(arrays) > 1:
        merged = []
        for i in range(0, len(arrays), 2):
            if i + 1 < len(arrays):
                merged.append(_merge_two_sorted_arrays(
                    np.ascontiguousarray(arrays[i]),
                    np.ascontiguousarray(arrays[i + 1])
                ))
            else:
                merged.append(arrays[i])
        arrays = merged

    return arrays[0]


def _load_word_group_hits(db_path, txn, words, overflow_words):
    """Load and merge hits for a word group (handles OR within group).

    Uses np.frombuffer to create views into LMDB buffers without copying.
    IMPORTANT: The returned array is only valid while the transaction is open.

    Args:
        db_path: Path to the database
        txn: LMDB transaction (must remain open while using returned array)
        words: List of words in the group
        overflow_words: Set of overflow words

    Returns:
        Numpy array view of hits, sorted by (doc_id, byte_offset)
    """
    arrays = _load_word_arrays(db_path, txn, words, overflow_words)

    if not arrays:
        return np.empty((0, 9), dtype=np.uint32)

    if len(arrays) == 1:
        return arrays[0]

    # Use k-way merge instead of concatenate+sort
    # This is O(n log k) instead of O(n log n) where k is number of word variants
    # and n is total hits. Since k is typically small (2-10), this is much faster.
    return _kway_merge_sorted_arrays(arrays)


def _load_word_arrays(db_path, txn, words, overflow_words):
    """Load per-word hit arrays without merging.

    Same loading logic as _load_word_group_hits but returns the raw list of
    arrays so callers can do a partial merge before the full merge.
    """
    arrays = []
    for word in words:
        arr = _word_hits(db_path, txn, word, overflow_words)
        if arr is not None and len(arr) > 0:
            arrays.append(arr)
    return arrays


def _stored_hits(db_path, txn, word, overflow_words):
    """The hits the index has under a key, None if none: a zero-copy view of its LMDB value, or of its overflow file"""
    if word not in overflow_words:
        buffer = txn.get(word.encode("utf8"))
        if not buffer:
            return None
        return np.frombuffer(buffer, dtype=np.uint32).reshape(-1, 9)
    file_path = os.path.join(db_path, "overflow_words", f"{hashlib.sha256(word.encode('utf8')).hexdigest()}.bin")
    # as a plain array: slicing a memmap is slow
    return np.memmap(file_path, dtype=np.uint32, mode="r").view(np.ndarray).reshape(-1, 9)


def _word_hits(db_path, txn, word, overflow_words):
    """The hits of a key of the .terms file: those the index has under it, or those of a word with several properties
    (see word_properties). None if none."""
    hits = hits_with_properties(db_path, word, lambda key: _stored_hits(db_path, txn, key, overflow_words))
    if hits is None:
        return _stored_hits(db_path, txn, word, overflow_words)
    return hits if len(hits) > 0 else None


def _partial_merge_first_n(arrays, n):
    """Extract the first n globally-sorted hits from k sorted arrays.

    Uses numpy sampling: the first n globally-sorted hits from k sorted arrays
    must come from the first n elements of each individual array.

    Returns (first_n_array, remaining_slices) where remaining_slices[i] is the
    unconsumed tail of arrays[i].
    """
    non_empty = [(i, arr) for i, arr in enumerate(arrays) if len(arr) > 0]
    if not non_empty:
        return np.empty((0, 9), dtype=np.uint32), [arr[0:0] for arr in arrays]

    samples, source_ids = [], []
    for i, arr in non_empty:
        take = min(n, len(arr))
        samples.append(np.ascontiguousarray(arr[:take]))
        source_ids.append(np.full(take, i, dtype=np.int64))

    combined = np.concatenate(samples, axis=0)
    sources = np.concatenate(source_ids)

    # Sort by (doc_id, byte_offset) — same key as _merge_two_sorted_arrays
    sort_idx = np.lexsort((combined[:, 8], combined[:, 0]))
    actual_n = min(n, len(combined))
    first_n = np.ascontiguousarray(combined[sort_idx[:actual_n]])

    # Count how many elements from each original array were consumed
    consumed = np.bincount(sources[sort_idx[:actual_n]], minlength=len(arrays)).astype(int)
    remaining = [arrays[i][consumed[i]:] for i in range(len(arrays))]

    return first_n, remaining


def _find_doc_boundaries(hits):
    """Find start indices for each document in sorted hits array.

    Returns: (unique_doc_ids, start_indices) where start_indices[i] is the
    start index for unique_doc_ids[i], with an implicit end at len(hits).
    """
    if len(hits) == 0:
        return np.array([], dtype=np.uint32), np.array([0], dtype=np.int64)

    doc_ids = hits[:, 0]
    # Find where doc_id changes
    changes = np.where(doc_ids[1:] != doc_ids[:-1])[0] + 1
    starts = np.concatenate([[0], changes])
    unique_docs = doc_ids[starts]
    # Add end index
    starts = np.concatenate([starts, [len(hits)]])
    return unique_docs, starts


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
_EARLY_FLUSH_BYTES = EARLY_FLUSH_HITS * 9 * 4


def _write_with_early_flush(output_file, data):
    """Write data with an early flush so the HitList reader can see the first page immediately."""
    mv = memoryview(data)
    output_file.write(mv[:_EARLY_FLUSH_BYTES])
    output_file.flush()
    if len(mv) > _EARLY_FLUSH_BYTES:
        output_file.write(mv[_EARLY_FLUSH_BYTES:])


def _stream_file_with_early_flush(source_path, output_file):
    """Stream from a file with an early flush after the first chunk."""
    with open(source_path, "rb") as src:
        first_chunk = src.read(_EARLY_FLUSH_BYTES)
        if first_chunk:
            output_file.write(first_chunk)
            output_file.flush()
        while True:
            chunk = src.read(8 * 1024 * 1024)
            if not chunk:
                break
            output_file.write(chunk)


def search_word(db_path, hitlist_filename, overflow_words, corpus=None):
    """Search for a single word in the database."""
    with open(f"{hitlist_filename}.terms", "r", encoding="utf8") as terms_file:
        words = terms_file.read().split()
    with lmdb_env(f"{db_path}/words.lmdb") as env:
        if len(words) == 1:
            with env.begin(buffers=True) as txn, open(hitlist_filename, "wb") as output_file:
                word = words[0]
                with_properties = hits_with_properties(
                    db_path, word, lambda key: _stored_hits(db_path, txn, key, overflow_words)
                )
                if with_properties is not None:
                    if corpus is not None:
                        with_properties = filter_philo_ids(corpus, with_properties)
                    _write_with_early_flush(output_file, with_properties.tobytes())
                elif corpus is None:
                    if word not in overflow_words:
                        buffer = txn.get(word.encode("utf8"))
                        if buffer is not None:
                            _write_with_early_flush(output_file, buffer)
                    else:
                        file_path = os.path.join(db_path, "overflow_words", f"{hashlib.sha256(word.encode('utf8')).hexdigest()}.bin")
                        _stream_file_with_early_flush(file_path, output_file)
                else:
                    word_array = get_word_array(txn, word, overflow_words, db_path)
                    filtered_philo_ids = filter_philo_ids(
                        corpus,
                        word_array,
                    )
                    _write_with_early_flush(output_file, filtered_philo_ids.tobytes())
        else:
            with env.begin(buffers=True) as txn, open(hitlist_filename, "wb") as output_file:
                arrays = _load_word_arrays(db_path, txn, words, overflow_words)
                if not arrays:
                    pass
                elif corpus is None:
                    # Phase 1: flush first 100 hits immediately via partial merge
                    early_hits, remaining = _partial_merge_first_n(arrays, 100)
                    output_file.write(early_hits.tobytes())
                    output_file.flush()
                    # Phase 2: full merge of remaining hits
                    remaining = [r for r in remaining if len(r) > 0]
                    if remaining:
                        rest = _kway_merge_sorted_arrays(remaining)
                        output_file.write(rest.tobytes())
                else:
                    merged = _kway_merge_sorted_arrays(arrays) if len(arrays) > 1 else arrays[0]
                    merged = filter_philo_ids(corpus, merged)
                    _write_with_early_flush(output_file, merged.tobytes())


def get_word_array(txn, word, overflow_words, db_path):
    """Returns numpy array either from LMDB buffer or memmap, or of the hits of a word with several properties"""
    hits = _word_hits(db_path, txn, word, overflow_words)
    return np.array([], dtype="u4").reshape(-1, 9) if hits is None else hits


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


def write_terms_file(filename, split, frequency_file, ascii_conversion, lowercase_index, flatten_ligatures=False):
    """Write the expanded search terms of a query to filename.terms.

    Readers (e.g. collocation) wait for .terms to exist, so it has to appear complete: write it under a
    temporary name and rename it, even if expansion fails, so that no reader waits forever.
    """
    # Lazy import to avoid circular dependency
    from philologic.runtime.term_expansion import expand_query_not

    terms_tmp = f"{filename}.terms.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(terms_tmp, "w", encoding="utf8") as terms_file:
            expand_query_not(split, frequency_file, terms_file, ascii_conversion, lowercase_index, flatten_ligatures)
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


def _run_search(db_path, filename, split, frequency_file, ascii_conversion, lowercase_index, flatten_ligatures,
                method, method_arg, overflow_words, object_level, corpus, lock, phrases=None):
    """Run search in a background thread. Always finishes the hitlist: as failed if the search raises. phrases are
    the number of groups of split each term of the query is (see phrase_lengths)."""
    # Lazy imports to avoid circular dependency with multi_word_search
    from philologic.runtime.multi_word_search import (
        search_phrase, search_within_word_span, search_within_text_object,
    )

    try:
        write_terms_file(filename, split, frequency_file, ascii_conversion, lowercase_index, flatten_ligatures)

        if phrases is not None and len(phrases) == 1 and method not in ("single_term", "phrase_ordered"):
            # The query is one phrase, a unit for the other searches: whatever they ask of it, it is the phrase
            method = "phrase_ordered"
        # The span of a match, from its first term to its last: no distance means side by side, which for n terms
        # is n - 1 (check_method refuses distances below that). A phrase is one term.
        n_terms = len(phrases) if phrases is not None else len(split)
        span = int(method_arg) if method_arg and int(method_arg) > 0 else max(n_terms - 1, 1)
        if method == "single_term":
            search_word(db_path, filename, overflow_words, corpus=corpus)
        elif method == "phrase_ordered":
            search_phrase(db_path, filename, overflow_words, corpus=corpus)
        elif method == "phrase_unordered":
            search_within_word_span(
                db_path, filename, overflow_words, span, False, False, corpus=corpus, phrases=phrases
            )
        elif method == "proxy_ordered":
            search_within_word_span(
                db_path, filename, overflow_words, span, True, False, corpus=corpus, phrases=phrases
            )
        elif method == "proxy_unordered":
            search_within_word_span(
                db_path, filename, overflow_words, span, False, False, corpus=corpus, phrases=phrases
            )
        elif method == "exact_cooc_ordered":
            search_within_word_span(
                db_path, filename, overflow_words, span, True, True, corpus=corpus, phrases=phrases
            )
        elif method == "exact_cooc_unordered":
            search_within_word_span(
                db_path, filename, overflow_words, span, False, True, corpus=corpus, phrases=phrases
            )
        elif method == "sentence_ordered":
            search_within_text_object(
                db_path, filename, overflow_words, object_level, True, corpus=corpus, phrases=phrases
            )
        elif method == "sentence_unordered":
            search_within_text_object(
                db_path, filename, overflow_words, object_level, False, corpus=corpus, phrases=phrases
            )
    except BaseException:
        # What it holds is not the result: don't let it pass for one, and have the next request search again
        HitList.fail_hitlist(filename, lock)
        raise
    HitList.finish_hitlist(filename, lock, f"{method} search complete\n")


def start_search(db, terms, filename, lock=None, corpus=None, method=None, method_arg=None, object_level="sent"):
    """Start the search for terms into filename in a background thread, which releases lock (see
    HitList.claim_hitlist) once done. Returns the number of words per hit."""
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
):
    """Runs concordance queries"""
    sys.stdout.flush()
    if not filename:
        filename = os.path.join(db.hitlist_dir, str(os.getpid()) + ".hitlist")
    if not os.path.exists(filename):
        Path(filename).touch()

    words_per_hit = start_search(db, terms, filename, lock, corpus, method, method_arg, object_level)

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
    opened the first time it's asked"""

    def __init__(self, config):
        db_path = getattr(config, "db_path", None)
        self.path = None
        if db_path:
            self.ascii_conversion = config.db_locals["ascii_conversion"] is True
            self.lowercase = config.db_locals["lowercase_index"] is not False
            self.flatten_ligatures = config.db_locals["flatten_ligatures"] is True
            index = "frequencies/normalized_word_frequencies.lmdb" if self.ascii_conversion else "words.lmdb"
            self.path = os.path.join(db_path, "data", index)
        self.env = self.txn = None
        self.context = None

    def __enter__(self):
        return self

    def __call__(self, word):
        if self.path is None or not word:
            return False
        if self.txn is None:
            if not os.path.exists(self.path):
                self.path = None
                return False
            self.context = lmdb_env(self.path)
            self.env = self.context.__enter__()
            self.txn = self.env.begin(buffers=True)
        if self.ascii_conversion:
            from philologic.runtime.term_expansion import _norm_key  # lazy, as in write_terms_file

            key = _norm_key(word, self.lowercase)
            return bool(key) and self.txn.get(key) is not None
        word = word.lower() if self.lowercase else word
        if self.flatten_ligatures:  # as the index has it
            word = ligatures_as_letters(word)
        # with a long s, as an s too, as loads index it (and as it is, as they did before)
        return any(self.txn.get(form.encode("utf-8")) is not None for form in {word, word.replace("ſ", "s")})

    def __exit__(self, *exception):
        if self.txn is not None:
            self.txn.abort()
            self.context.__exit__(None, None, None)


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
