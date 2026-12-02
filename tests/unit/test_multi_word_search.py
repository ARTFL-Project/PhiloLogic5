"""Unit tests for the co-occurrence kernels of multi_word_search: each hit once, against a brute-force reference, and
in reasonable time for sentences with hundreds of hits of each group (a few such made searches time out)."""

import io
import itertools
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import pytest
from numba.typed import List

REPO_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from philologic.runtime import multi_word_search  # noqa: E402
from philologic.runtime.hits import Hits, compact, division_tables, doc_starts, gather, hits_of, keys_of  # noqa: E402
from philologic.runtime.hits import layouts, rows as hit_rows  # noqa: E402
from philologic.runtime.Query import _partial_merge_first_n  # noqa: E402
from philologic.runtime.multi_word_search import (  # noqa: E402
    _corpus_arrays,
    _Forms,
    _common_sentence_hits,
    _cooc_match_doc_two_groups,
    _groups_overlap,
    _kept,
    _n_groups_docs,
    _no_hits,
    _no_sentences,
    _one_group_docs,
    _phrase_docs,
    _process_n_groups_numba,
    _process_n_groups_within,
    _search_docs,
    _text_order,
    _two_groups_docs,
)


class Tables:
    """The tables of hits given as hitlist rows (arrays of them): the sentence table of their sentences, where each
    document's start in it, the division table, and the division of each sentence (see hits.division_tables)"""

    def __init__(self, row_arrays):
        ids = np.concatenate([rows[:, :6] for rows in row_arrays] + [np.ones((1, 6), np.uint32)])
        self.sentences = np.ascontiguousarray(np.unique(ids, axis=0), dtype=np.uint32)
        self.starts = doc_starts(self.sentences)
        self.division_ids, _, self.division_of_row = division_tables(self.sentences)
        self.small = (self.starts, self.division_ids)  # (as hits.tables gives them)


def as_hits(rows, tables):
    """The Hits of hits given as hitlist rows (in the order of their keys, as the index has them)"""
    keys, fields, in_order, bad = compact(
        np.ascontiguousarray(rows, dtype=np.uint32), tables.sentences, tables.division_of_row
    )
    assert in_order and bad < 0
    return hits_of(keys, fields)


def compacted(row_arrays):
    """The Hits of arrays of hitlist rows, and their tables"""
    tables = Tables(row_arrays)
    return [as_hits(rows, tables) for rows in row_arrays], tables


def layout_of(hits):
    """The layouts of Hits, as the kernels take them"""
    return layouts(np.array([h.data.ctypes.data for h in hits], dtype=np.int64))


def doc_hits(hits):
    """Hits as a document's hits of each group (keys, no references, the form, its first hit)"""
    return [(keys_of(h), np.empty(0, np.uint64), f, h.start) for f, h in enumerate(hits)]


def ref_rows(lay, refs, tables):
    """The hitlist rows of the hits of references"""
    return hit_rows(Hits(gather(lay, refs), len(refs)), tables.division_ids)


def common_sentences(hits, tables):
    """_common_sentence_hits of Hits"""
    return _common_sentence_hits(List(doc_hits(hits)), 6, layout_of(hits), tables.division_ids)


def match_two_groups(hits, ordered, max_distance, exact, dedup):
    """The hits of a search of two groups (hitlist rows of each) in one document"""
    hits, tables = compacted(hits)
    lay = layout_of(hits)
    first, second = doc_hits(hits)
    return _cooc_match_doc_two_groups(
        lay, tables.division_ids, *first, *second, 6, ordered, max_distance, exact, dedup, 0, ALL
    )[0]


def match_n_groups(hits, ordered, max_distance, exact, dedup):
    """The hits of a search of N groups in one document, as _n_groups_docs finds them (before putting them in text
    order)."""
    hits, tables = compacted(hits)
    common, offsets, sizes, n_sentences = common_sentences(hits, tables)
    kernel = _process_n_groups_within if max_distance else _process_n_groups_numba
    return kernel(common, sizes, offsets, len(hits), n_sentences, ordered, max_distance, exact, None, 0, dedup, 0,
                  ALL)[0]


ALL = 1 << 62  # room for all the hits of a document


def make_hits(sentences, words):
    """The hits, sorted by byte, of words in sentences: lists of words, one sentence each, of document 1."""
    rows = []
    for sent, tokens in enumerate(sentences, 1):
        for pos, token in enumerate(tokens, 1):
            if token in words:
                rows.append([1, 1, 1, 1, 1, sent, 0, pos, sent * 100000 + pos * 10])
    return np.array(rows, dtype=np.uint32).reshape(-1, 9)


def positions(rows, n_groups):
    """Each hit as (sentence, positions of its words in text order)."""
    return [(int(r[5]), tuple(int(r[7 + 2 * g]) for g in range(n_groups))) for r in rows]


def reference(sentences, groups, ordered, max_distance=0, exact=False):
    """Every hit, once: the positions of one word of each group in a sentence, in query order if ordered, all
    different, within max_distance (or at exactly it)."""
    hits = set()
    for sent, tokens in enumerate(sentences, 1):
        choices = [[p for p, t in enumerate(tokens, 1) if t in group] for group in groups]
        for combo in itertools.product(*choices):
            if len(set(combo)) < len(combo) or (ordered and list(combo) != sorted(combo)):
                continue
            span = max(combo) - min(combo)
            if max_distance and (span != max_distance if exact else span > max_distance):
                continue
            hits.add((sent, tuple(sorted(combo))))
    return hits


def search_rows(sentences, groups, ordered, max_distance=0, exact=False):
    """The hits of a search, as the search writes them for one document."""
    dedup = not ordered and _groups_overlap(groups)
    hits = [make_hits(sentences, set(g)) for g in groups]
    if len(groups) == 2:
        rows = match_two_groups(hits, ordered, max_distance, exact, dedup)
    else:
        rows = match_n_groups(hits, ordered, max_distance, exact, dedup)
    return _text_order(rows, 6)


def search(sentences, groups, ordered, max_distance=0, exact=False):
    dedup = not ordered and _groups_overlap(groups)
    hits = [make_hits(sentences, set(g)) for g in groups]
    if len(groups) == 2:
        rows = match_two_groups(hits, ordered, max_distance, exact, dedup)
    else:
        rows = match_n_groups(hits, ordered, max_distance, exact, dedup)
    return positions(rows, len(groups))


SENTENCES = [
    "de la de le la de et la de".split(),
    "la de de de la et le de".split(),
    "et le la".split(),
    "de de".split(),
]
GROUPS = [
    (["de"], ["la"]),
    (["de"], ["de"]),
    (["de", "la"], ["la", "le"]),
    (["de"], ["la"], ["et"]),
    (["de"], ["de"], ["la"]),
    (["de"], ["de"], ["de"]),
    (["de", "la"], ["la", "et"], ["et", "de"]),  # each group overlapping the next, in a cycle
    (["la"], ["de"], ["le"], ["et"]),
]


@pytest.mark.unit
class TestCooccurrences:
    @pytest.mark.parametrize("groups", GROUPS, ids=["+".join("|".join(g) for g in gs) for gs in GROUPS])
    @pytest.mark.parametrize("ordered", [True, False], ids=["ordered", "unordered"])
    @pytest.mark.parametrize("max_distance, exact", [(0, False), (3, False), (2, True)], ids=["sentence", "within 3", "exactly 2"])
    def test_each_hit_once(self, groups, ordered, max_distance, exact):
        found = search(SENTENCES, groups, ordered, max_distance, exact)
        assert len(found) == len(set(found))
        assert set(found) == reference(SENTENCES, groups, ordered, max_distance, exact)

    def test_groups_overlap(self):
        assert _groups_overlap([["de"], ["la", "de"]])
        assert not _groups_overlap([["de"], ["la"], ["le", "les"]])

    @pytest.mark.parametrize(
        "groups, ordered, expected",
        [
            ((["a"], ["b"], ["c"]), True, comb(100 + 2, 3)),  # the a, b and c of indices ia <= ib <= ic
            ((["a"], ["b"], ["c"]), False, 100**3),
            ((["a"], ["a"], ["b"]), False, comb(100, 2) * 100),
            ((["a"], ["a"]), False, comb(100, 2)),
        ],
    )
    def test_long_sentence(self, groups, ordered, expected):
        """One sentence of 100 times "a b c": up to a million hits, which each used to be compared with all earlier
        ones of the sentence (hours)."""
        start = time.time()
        found = search([["a", "b", "c"] * 100], groups, ordered)
        assert time.time() - start < 30
        assert len(found) == len(set(found)) == expected



@pytest.mark.unit
class TestTextOrder:
    """Hits come out in the order of the text: by the byte offset of their first word, then of the next ones."""

    @staticmethod
    def byte_keys(rows):
        return [tuple(int(r[c]) for c in range(8, len(r), 2)) for r in rows]

    @pytest.mark.parametrize("groups", GROUPS, ids=["+".join("|".join(g) for g in gs) for gs in GROUPS])
    @pytest.mark.parametrize("ordered", [True, False], ids=["ordered", "unordered"])
    def test_in_text_order(self, groups, ordered):
        keys = self.byte_keys(search_rows(SENTENCES, groups, ordered))
        assert keys == sorted(keys)

    def test_sentences_past_255(self):
        """Their ids were sorted by their bytes, little-endian: 256 (00 01 00 00) came before 255 (ff 00 00 00)."""
        sentences = [["a", "b"]] * 300
        hits, tables = compacted([make_hits(sentences, {w}) for w in "ab"] + [make_hits(sentences, {"a", "b"})])
        common, common_offsets, common_sizes, n_sentences = common_sentences(hits, tables)
        sentence_ids = [int(s) for s in common[: common_sizes[0].sum(), 5]]
        assert n_sentences == 300
        assert sentence_ids == sorted(sentence_ids) == list(range(1, 301))

    def test_sorts_only_when_needed(self):
        rows = np.array([[1, 1, 1, 1, 1, 1, 0, 2, 20, 3, 25], [1, 1, 1, 1, 1, 1, 0, 1, 10, 3, 30],
                         [1, 1, 1, 1, 1, 1, 0, 1, 10, 2, 20], [1, 1, 1, 1, 1, 2, 0, 1, 50, 2, 60]], dtype=np.uint32)
        assert self.byte_keys(_text_order(rows, 6)) == [(10, 20), (10, 30), (20, 25), (50, 60)]
        in_order = _text_order(rows, 6)
        assert np.shares_memory(_text_order(in_order, 6), in_order)

    @pytest.mark.parametrize("n_words", [2, 3, 4])
    def test_as_a_sort_of_the_document(self, n_words):
        """Sorted text object by text object (as the kernels make hits, object after object), hits come out as a
        stable sort of the whole document's put them: short runs and long ones, ties included."""
        rng = np.random.default_rng(n_words)
        for _ in range(200):
            blocks = []
            for sent in range(1, int(rng.integers(1, 6)) + 1):
                n = int(rng.choice([1, 2, 5, 16, 17, 60]))
                rows = np.zeros((n, 9 + 2 * (n_words - 1)), dtype=np.uint32)
                rows[:, :6] = [1, 1, 1, 1, 1, sent]
                rows[:, 8::2] = sent * 1000 + rng.integers(0, 12, (n, n_words))  # ties likely
                rows[:, 7] = np.arange(n)  # tells the rows of equal byte offsets apart
                blocks.append(rows)
            rows = np.concatenate(blocks)
            expected = rows[np.lexsort([rows[:, c] for c in range(rows.shape[1] - 1, 7, -2)])]
            assert np.array_equal(_text_order(rows, 6), expected)


def random_groups(rng, n_groups, n_sentences, length, vocabulary):
    """The hits of n_groups groups in random sentences: groups of random words (sharing some), each word's hits in
    position order but some at the byte offset of the word before (a contraction split in two), some twice in a group
    (a word under two of its keys)"""
    words = rng.integers(0, vocabulary, (n_sentences, length))
    shared_byte = rng.random((n_sentences, length)) < 0.15
    groups = [set(rng.choice(vocabulary, int(rng.integers(1, 3)), replace=False).tolist()) for _ in range(n_groups)]
    hits = []
    for group in groups:
        rows = []
        for sent in range(n_sentences):
            run = []
            for pos in range(length):
                if words[sent, pos] in group:
                    byte = sent * 100000 + 10 * (pos - 1 if shared_byte[sent, pos] and pos else pos)
                    run.append([1, 1, 1, 1, 1, sent + 1, 0, pos + 1, byte])
                    if rng.random() < 0.05:
                        run.append(run[-1])
            run.sort(key=lambda r: r[8])  # by byte offset, as the index: the words of a contraction in either order
            rows += run
        hits.append(np.array(rows, dtype=np.uint32).reshape(-1, 9))
    return hits, groups


@pytest.mark.unit
class TestWithinDistance:
    """Searches of N groups within a distance try only the combinations within reach: the same hits as trying all, in
    the same order, and long sentences no longer have too many combinations to make room for."""

    @pytest.mark.parametrize("n_groups", [3, 4])
    def test_as_trying_all(self, n_groups):
        rng = np.random.default_rng(n_groups)
        for trial in range(150):
            hits, groups = random_groups(rng, n_groups, int(rng.integers(1, 4)), int(rng.integers(3, 25)), 6)
            if any(len(h) == 0 for h in hits):
                continue
            hits, tables = compacted(hits)
            common, offsets, sizes, n_sentences = common_sentences(hits, tables)
            ordered = bool(rng.integers(0, 2))
            dedup = not ordered and _groups_overlap([list(g) for g in groups])
            distance = int(rng.integers(n_groups - 1, n_groups + 6))
            exact = bool(rng.integers(0, 2))
            phrase_next = None
            phrase_words = 0
            if rng.random() < 0.3:  # the first two groups a phrase
                phrase_next = np.zeros(n_groups, dtype=np.bool_)
                phrase_next[0] = True
                phrase_words = 1
            args = (common, sizes, offsets, n_groups, n_sentences, ordered, distance, exact, phrase_next, phrase_words,
                    dedup, 0, ALL)
            assert np.array_equal(_process_n_groups_within(*args)[0], _process_n_groups_numba(*args)[0]), trial

    def test_long_sentence(self):
        """One sentence of 300 times "a b c d": 300^4 = 8.1e9 combinations of all (the room for them was 486 GB), and
        one hit within 3 words for each 4 words in a row."""
        sentences = [["a", "b", "c", "d"] * 300]
        found = search(sentences, (["a"], ["b"], ["c"], ["d"]), False, 3)
        assert len(found) == len(set(found)) == 1200 - 3
        assert set(found) == {(1, tuple(range(start, start + 4))) for start in range(1, 1200 - 2)}


@pytest.mark.unit
def test_forms_of_a_word_in_order():
    """The hits of the forms of a word (several in a document, at the same byte offset too), document after document:
    as a stable sort of all of them by document and byte offset, form after form; in a corpus of documents, only those
    in them."""
    rng = np.random.default_rng(5)
    for _ in range(300):
        arrays = []
        for form in range(int(rng.integers(1, 30))):
            n = int(rng.integers(1, 60))
            hits = np.zeros((n, 9), np.uint32)
            hits[:, :6] = 1
            hits[:, 0] = rng.integers(1, 12, n)
            hits[:, 8] = rng.integers(0, 80, n)
            hits[:, 7] = form
            arrays.append(hits[np.lexsort((hits[:, 8], hits[:, 0]))])
        docs = sorted(set(rng.integers(1, 12, 4).tolist()))
        for corpus in (None, np.array([[d, 0, 0, 0, 0, 0, 0] for d in docs], np.uint32)):
            out = io.BytesIO()
            hits, tables = compacted(arrays)
            _search_docs(out, _one_group_docs, _Forms([hits], tables.small), corpus, 9)
            found = np.frombuffer(out.getvalue(), np.uint32).reshape(-1, 9)
            every = np.concatenate(arrays)
            expected = every[np.lexsort((every[:, 8], every[:, 0]))]
            if corpus is not None:
                expected = expected[np.isin(expected[:, 0], docs)]
            assert np.array_equal(found, expected)


@pytest.mark.unit
def test_forms_of_a_word_in_a_corpus_of_divisions():
    """The hits of the forms of a word within the divisions of a corpus (some documents whole, others in part): those
    of all, sorted stably by document and byte offset, then kept to those within them"""
    rng = np.random.default_rng(8)
    for _ in range(200):
        arrays = []
        for form in range(int(rng.integers(1, 12))):
            n = int(rng.integers(1, 60))
            hits = np.zeros((n, 9), np.uint32)
            hits[:, 0] = rng.integers(1, 8, n)
            hits[:, 8] = rng.integers(0, 80, n)
            hits[:, 1] = hits[:, 8] // 20 + 1  # (divisions in text order)
            hits[:, 2] = hits[:, 8] % 20 // 5 + 1
            hits[:, 3:6] = 1
            hits[:, 7] = form
            arrays.append(hits[np.lexsort((hits[:, 8], hits[:, 0]))])
        objects = np.zeros((int(rng.integers(1, 15)), 7), np.uint32)
        objects[:, 0] = rng.integers(1, 8, len(objects))
        for row in objects:
            depth = int(rng.integers(1, 4))
            row[1:depth] = rng.integers(1, 5, depth - 1)
        corpus = np.unique(objects, axis=0)
        depths = np.argmax(np.pad(corpus, ((0, 0), (0, 1))) == 0, axis=1)
        out = io.BytesIO()
        hits, tables = compacted(arrays)
        _search_docs(out, _one_group_docs, _Forms([hits], tables.small), corpus, 9)
        found = np.frombuffer(out.getvalue(), np.uint32).reshape(-1, 9)
        every = np.concatenate(arrays)
        every = every[np.lexsort((every[:, 8], every[:, 0]))]
        within = [any((hit[:d] == row[:d]).all() for row, d in zip(corpus, depths)) for hit in every]
        assert np.array_equal(found, every[np.array(within, dtype=bool)])


@pytest.mark.unit
def test_hits_in_a_corpus():
    """The hits of a document within the objects of a corpus (of any depth, nested, of other documents too): those with
    the first d ids of an object of depth d, in order"""
    rng = np.random.default_rng(7)
    for _ in range(500):
        n = int(rng.integers(0, 60))
        hits = np.zeros((n, 9), np.uint32)
        hits[:, 0] = 2
        hits[:, 1:7] = rng.integers(0, 4, (n, 6))  # (ids, then the page)
        hits[:, 8] = rng.integers(0, 1000, n)
        hits = hits[np.lexsort(hits[:, ::-1].T)]  # in text order
        objects = np.zeros((int(rng.integers(1, 30)), 7), np.uint32)
        objects[:, 0] = rng.integers(1, 4, len(objects))
        for row in objects:
            depth = int(rng.integers(1, 8))
            row[1:depth] = rng.integers(1, 4, depth - 1)
        corpus = np.unique(objects, axis=0)  # (as a metadata corpus has them: in order)
        depths = np.argmax(np.pad(corpus, ((0, 0), (0, 1))) == 0, axis=1)
        within = [any(d > 1 and (hit[:d] == row[:d]).all() for row, d in zip(corpus, depths)) for hit in hits]
        _, _, rows, depth_starts = _corpus_arrays(corpus)
        tables = Tables([hits])
        compact_hits = as_hits(hits, tables)
        lay = layout_of([compact_hits])
        _, refs = _kept(lay, keys_of(compact_hits), 0, 0, tables.division_ids, rows, depth_starts, 2, True)
        assert np.array_equal(ref_rows(lay, refs, tables), hits[np.array(within, dtype=bool)])


@pytest.mark.unit
def test_first_hits_of_the_forms_of_a_word():
    """The first n hits of the forms of a word, those of the hits of all sorted stably by document and byte offset
    (those at the same place in the order of the forms), and what is left of each form's"""
    rng = np.random.default_rng(6)
    for _ in range(300):
        arrays = []
        for form in range(int(rng.integers(1, 40))):
            count = int(rng.integers(0, 30))
            hits = np.zeros((count, 9), np.uint32)
            hits[:, 0] = rng.integers(1, 5, count)
            hits[:, 8] = rng.integers(0, 12, count)  # (many at the same place)
            hits[:, 7] = form
            arrays.append(hits[np.lexsort((hits[:, 8], hits[:, 0]))])
        n = int(rng.integers(1, 120))
        hits, tables = compacted(arrays)
        first, rest = _partial_merge_first_n(hits, n, tables.starts)
        first, rest = hit_rows(first, tables.division_ids), [hit_rows(r, tables.division_ids) for r in rest]
        every = np.concatenate(arrays)
        expected = every[np.lexsort((every[:, 8], every[:, 0]), axis=0)][:n]
        assert np.array_equal(first, expected)
        taken = [len(a) - len(r) for a, r in zip(arrays, rest)]
        assert sum(taken) == len(first)
        assert all(np.array_equal(r, a[t:]) for a, r, t in zip(arrays, rest, taken))
        assert all(np.array_equal(first[first[:, 7] == form], a[:t]) for form, (a, t) in enumerate(zip(arrays, taken)))


def derived(rows, drop, tables):
    """The Hits of the hits of rows but those of drop (a boolean array over them) as the index has those of a word's
    most common value of an attribute: the word's (all of rows), but those to skip (see hits.index_hits)"""
    whole = as_hits(rows, tables)
    return Hits(whole.data, whole.n, 0, np.flatnonzero(drop).astype(np.uint32))


def random_text(rng, n_forms):
    """The hitlist rows of each of n_forms forms in a few documents of a few sentences (each word one form's at most),
    in divisions of a few sentences each"""
    arrays = [[] for _ in range(n_forms)]
    for doc in range(1, int(rng.integers(2, 7))):
        byte = 0
        for sent in range(1, int(rng.integers(2, 9))):
            for pos in range(1, int(rng.integers(2, 12))):
                byte += int(rng.integers(1, 20))
                form = int(rng.integers(0, n_forms + 2))
                if form < n_forms:
                    arrays[form].append([doc, sent // 3 + 1, 1, 1, 1, sent, doc, pos, byte])
    return [np.array(a, dtype=np.uint32).reshape(-1, 9) for a in arrays]


@pytest.mark.unit
@pytest.mark.parametrize("n_groups", [1, 2, 3])
def test_searches_of_forms_with_hits_to_skip(n_groups):
    """Searches of words some of whose forms have hits to skip (a word's hits of its most common value of an attribute:
    the word's but some, see hits.index_hits) find what they find in those hits stored as they are, with a corpus
    (of documents and divisions) or not, and so do the first hits of a word's forms"""
    rng = np.random.default_rng(11 + n_groups)
    for _ in range(150):
        forms_per_group = [int(rng.integers(1, 4)) for _ in range(n_groups)]
        arrays = random_text(rng, sum(forms_per_group))
        drops = [rng.random(len(a)) < (0.4 if rng.random() < 0.6 else 0) for a in arrays]
        if any(not (~d).any() for d in drops):  # (a form without hits left isn't searched)
            continue
        tables = Tables(arrays)
        with_skips = [derived(a, d, tables) for a, d in zip(arrays, drops)]
        stored = [as_hits(a[~d], tables) for a, d in zip(arrays, drops)]
        bounds = np.cumsum([0] + forms_per_group)
        groups = [lambda forms, g=g: [forms[f] for f in range(bounds[g], bounds[g + 1])] for g in range(n_groups)]
        docs = sorted(set(rng.integers(1, 6, 3).tolist()))
        whole = [[d, 0, 0, 0, 0, 0, 0] for d in docs[:1]]
        parts = [[d, int(rng.integers(1, 4)), 0, 0, 0, 0, 0] for d in docs[1:]]
        n_first = int(rng.integers(1, 40))
        for corpus in (None, np.unique(np.array(whole + parts, np.uint32), axis=0)):
            found = []
            for forms in (with_skips, stored):
                grouped = [group(forms) for group in groups]
                out = io.BytesIO()
                if n_groups == 1:
                    _search_docs(out, _one_group_docs, _Forms(grouped, tables.small), corpus, 9)
                    first, rest = _partial_merge_first_n(grouped[0], n_first, tables.starts)
                    out.write(hit_rows(first, tables.division_ids).tobytes())
                    for hits in rest:
                        out.write(np.uint32(len(hits)).tobytes() + hit_rows(hits, tables.division_ids).tobytes())
                elif n_groups == 2:
                    for order, distance, exact in ((False, 3, False), (True, 0, False), (False, 2, True)):
                        _search_docs(out, _two_groups_docs, _Forms(grouped, tables.small), corpus, 11, 6, order,
                                     distance, exact, False, pending=_no_hits(2))
                    _search_docs(out, _phrase_docs, _Forms(grouped, tables.small), corpus, 11)
                else:
                    for order, distance in ((False, 0), (True, 4), (False, 3)):
                        _search_docs(out, _n_groups_docs, _Forms(grouped, tables.small), corpus, 13, 6, order,
                                     distance, False, None, 0, False, pending=_no_sentences(3))
                    _search_docs(out, _phrase_docs, _Forms(grouped, tables.small), corpus, 13)
                found.append(out.getvalue())
            assert found[0] == found[1]


def in_parts(kernel, room, *args):
    """The hits kernel (a matcher of a document's hits) makes a part at a time, each of about room hits"""
    parts, start = [], 0
    while start >= 0:
        hits, start = kernel(*args, start, room)
        parts.append(hits)
    return np.concatenate(parts)


@pytest.mark.unit
@pytest.mark.parametrize("n_groups", [2, 3, 4])
def test_a_document_in_parts(n_groups):
    """The hits of a document made a part at a time (text objects that fill the room left in a batch, see
    _two_groups_docs) are those made at once"""
    rng = np.random.default_rng(10 + n_groups)
    for trial in range(100):
        hits, groups = random_groups(rng, n_groups, int(rng.integers(1, 4)), int(rng.integers(3, 25)), 8)
        if any(len(h) == 0 for h in hits):
            continue
        ordered = bool(rng.integers(0, 2))
        dedup = not ordered and _groups_overlap([list(g) for g in groups])
        distance = int(rng.integers(0, 2)) * int(rng.integers(n_groups - 1, n_groups + 6))
        exact = bool(distance and rng.integers(0, 2))
        hits, tables = compacted(hits)
        if n_groups == 2:
            lay = layout_of(hits)
            first, second = doc_hits(hits)
            args = (_cooc_match_doc_two_groups, lay, tables.division_ids, *first, *second, 6, ordered, distance,
                    exact, dedup)
        else:
            common, offsets, sizes, n_sentences = common_sentences(hits, tables)
            kernel = _process_n_groups_within if distance else _process_n_groups_numba
            args = (kernel, common, sizes, offsets, n_groups, n_sentences, ordered, distance, exact, None, 0, dedup)
        whole = args[0](*args[1:], 0, ALL)[0]
        for room in (0, 1, 2, 7, 50):
            assert np.array_equal(in_parts(args[0], room, *args[1:]), whole), (trial, room)


@pytest.mark.unit
@pytest.mark.parametrize("n_groups", [2, 3])
def test_searches_in_small_batches(n_groups, monkeypatch):
    """Searches write the same hits whatever the size of their batches, documents made a part at a time included"""
    rng = np.random.default_rng(20 + n_groups)
    searched = 0
    for trial in range(40):
        group_arrays = [[] for _ in range(n_groups)]
        for doc in range(1, int(rng.integers(2, 6))):
            hits, _ = random_groups(rng, n_groups, int(rng.integers(1, 5)), int(rng.integers(3, 20)), 6)
            for g in range(n_groups):
                hits[g][:, 0] = doc
                group_arrays[g].append(hits[g])
        group_arrays = [[np.concatenate(arrays)] for arrays in group_arrays]
        if any(len(arrays[0]) == 0 for arrays in group_arrays):
            continue
        hits, tables = compacted([arrays[0] for arrays in group_arrays])
        group_arrays = [[h] for h in hits]
        out_cols = 9 + 2 * (n_groups - 1)
        found = []
        for call_bytes in (8 << 20, 4 * out_cols, 3 * 4 * out_cols):
            monkeypatch.setattr(multi_word_search, "_CALL_BYTES", call_bytes)
            out = io.BytesIO()
            if n_groups == 2:
                _search_docs(out, _two_groups_docs, _Forms(group_arrays, tables.small), None, out_cols, 6, False, 0,
                             False, True, pending=_no_hits(2))
            else:
                _search_docs(out, _n_groups_docs, _Forms(group_arrays, tables.small), None, out_cols, 6, False, 0,
                             False, None, 0, True, pending=_no_sentences(n_groups))
            found.append(out.getvalue())
        assert found[1] == found[0] and found[2] == found[0], trial
        searched += bool(found[0])
    assert searched > 10


def rank_sorted(found, out_cols, docs):
    """The hits found (bytes) stably sorted by the rank of their document in docs, those of others after, by id"""
    hits = np.frombuffer(found, np.uint32).reshape(-1, out_cols)
    rank = {int(d): r for r, d in enumerate(docs)}
    keys = [rank.get(int(d), len(docs) + int(d)) for d in hits[:, 0]]
    return hits[np.argsort(keys, kind="stable")].tobytes()


@pytest.mark.unit
@pytest.mark.parametrize("n_groups", [1, 2, 3])
def test_searches_in_an_order_of_documents(n_groups, monkeypatch):
    """Searches in an order of documents (_search_docs_in_order) write the hits of each document as without it, the
    documents in that order, those not in it last: whatever the size of the batches, the words of the documents
    (none, some 0), and the documents left out of the order"""
    rng = np.random.default_rng(30 + n_groups)
    searched = 0
    for trial in range(40):
        n_docs = int(rng.integers(2, 12))
        group_arrays = [[] for _ in range(n_groups)]
        for doc in range(1, n_docs + 1):
            hits, _ = random_groups(rng, n_groups, int(rng.integers(1, 4)), int(rng.integers(3, 16)), 5)
            for g in range(n_groups):
                hits[g][:, 0] = doc
                group_arrays[g].append(hits[g])
        group_arrays = [[np.concatenate(arrays)] for arrays in group_arrays]
        if any(len(arrays[0]) == 0 for arrays in group_arrays):
            continue
        hits, tables = compacted([arrays[0] for arrays in group_arrays])
        group_arrays = [[h] for h in hits]
        out_cols = 9 + 2 * (n_groups - 1)
        if n_groups == 1:
            kernel, args, pending = _one_group_docs, (), ()
        elif n_groups == 2:
            kernel, args, pending = _two_groups_docs, (6, False, 0, False, True), _no_hits(2)
        else:
            kernel, args, pending = _n_groups_docs, (6, False, 0, False, None, 0, True), _no_sentences(n_groups)
        out = io.BytesIO()
        _search_docs(out, kernel, _Forms(group_arrays, tables.small), None, out_cols, *args, pending=pending)
        unsorted = out.getvalue()
        docs = rng.permutation(np.arange(1, n_docs + 1)).astype(np.uint32)[: int(rng.integers(1, n_docs + 1))]
        counts = [None, rng.integers(0, 3, len(docs)).astype(np.int64), np.zeros(len(docs), np.int64)]
        for word_counts in counts:
            for call_bytes in (8 << 20, 4 * out_cols, 5 * 4 * out_cols):
                monkeypatch.setattr(multi_word_search, "_CALL_BYTES", call_bytes)
                out = io.BytesIO()
                _search_docs(out, kernel, _Forms(group_arrays, tables.small), None, out_cols, *args, pending=pending,
                             doc_order=(docs, word_counts))
                assert out.getvalue() == rank_sorted(unsorted, out_cols, docs), (trial, call_bytes)
        searched += bool(unsorted)
    assert searched > 10
