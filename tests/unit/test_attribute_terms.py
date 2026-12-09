"""Terms of word properties alone (runtime/attribute_terms.py, multi_word_search.AttributeForms): what searches find
with them is what they find with the hits of the words with those properties, as the index has them; and the words'
byte offsets and pages they are made with (loadtime/word_index.write_token_tables)."""

import hashlib
import io
import os
import struct
import sys
from pathlib import Path

import lmdb
import numba
import numpy as np
import pytest

REPO_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from philologic.runtime import multi_word_search  # noqa: E402
from philologic.runtime.attribute_terms import (  # noqa: E402
    PAGE_IDS,
    PAGE_STARTS,
    TOKEN_BYTES,
    Term,
    TermMatcher,
    TermScan,
    attribute_term,
    hit_rows,
    intersect,
    no_term_hit,
)
from philologic.runtime.hits import Hits, compact, division_tables, doc_starts, hits_of, rows, value_bytes  # noqa: E402
from philologic.runtime.multi_word_search import (  # noqa: E402
    AttributeForms,
    _Forms,
    _n_groups_docs,
    _no_hits,
    _no_sentences,
    _one_group_docs,
    _phrase_docs,
    _search_docs,
    _two_groups_docs,
)
from philologic.runtime.reports.collocation import (  # noqa: E402
    _nb_fused_count,
    _nb_fused_count_terms,
    _nb_gather_grouped,
    _nb_unmark_term_hits,
)
from philologic.runtime.term_expansion import _expand_exclude_token, _expand_positive_token  # noqa: E402
from philologic.runtime.word_properties import hits_with_properties, keys_with_properties, value_counts  # noqa: E402
from philologic.loadtime.word_index import WordIndexError, write_token_tables  # noqa: E402

POS = ["N", "V", "A"]
TAG = ["NN", "NNS", "VB", "JJ"]
# What a term's group may exclude (NOT): a form, a lemma (that of forms w2k and w2k+1), forms with properties, a term
EXCLUDED = ["w1", "lemma:l1", "w2:pos:N", "lemma:l0:tag:JJ", "tag:NN", "w9"]


def vocabulary_hash(word):
    """A word's hash in the vocabularies of the collocation arrays (vocab_hashes.npy)"""
    return struct.unpack("<Q", hashlib.md5(word.encode("utf-8")).digest()[:8])[0]


class Text:
    """A database of a few documents of a few sentences of random words (forms w0, w1...), each with a pos and a tag,
    in a directory: its collocation arrays, and its index of the hits of each form (hits.lmdb)"""

    def __init__(self, rng, path, n_forms=6):
        rows, forms, pos, tag, sentences = [], [], [], [], []
        page = 1
        for doc in range(1, int(rng.integers(2, 7))):
            byte = 0
            for sent in range(1, int(rng.integers(2, 9))):
                sentences.append([doc, sent // 3 + 1, 1, 1, 1, sent])
                for position in range(1, int(rng.integers(1, 12))):
                    byte += int(rng.integers(1, 20))
                    page += int(rng.random() < 0.1)
                    rows.append([doc, sent // 3 + 1, 1, 1, 1, sent, page, position, byte])
                    forms.append(int(rng.integers(0, n_forms)))
                    pos.append(int(rng.integers(0, len(POS))))
                    tag.append(int(rng.integers(0, len(TAG))))
        self.rows = np.array(rows, dtype=np.uint32).reshape(-1, 9)
        self.forms, self.pos, self.tag = np.array(forms), np.array(pos), np.array(tag)
        self.sentences = np.array(sentences, dtype=np.uint32).reshape(-1, 6)
        self.starts = doc_starts(self.sentences)
        self.division_ids, _, self.division_of_row = division_tables(self.sentences)
        self.small = (self.starts, self.division_ids)
        self.path = str(path)
        colloc = os.path.join(self.path, "collocations")
        os.makedirs(colloc)
        lengths = [int(((self.rows[:, :6] == s).all(axis=1)).sum()) for s in self.sentences]
        self.offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.uint64)
        names = [f"w{f}" for f in range(n_forms)]
        strings = "".join(names).encode("utf8")
        arrays = {
            "sent_keys_native": self.sentences,
            "doc_sentences": self.starts,
            "division_ids": self.division_ids,
            "sent_offsets": self.offsets,
            "token_ids": self.forms.astype(np.uint32),
            "attr_pos_ids": self.pos.astype(np.uint32),
            "attr_pos_vocab": np.array(POS, dtype=object),
            "attr_tag_ids": self.tag.astype(np.uint32),
            "attr_tag_vocab": np.array(TAG, dtype=object),
            "vocab_offsets": np.concatenate([[0], np.cumsum([len(n) for n in names])]).astype(np.int64),
            "vocab_hashes": np.array([vocabulary_hash(n) for n in names], dtype=np.uint64),
            "attr_lemma_ids": (self.forms // 2).astype(np.uint32),
            "attr_lemma_vocab_hashes": np.array(
                [vocabulary_hash(f"lemma:l{k}") for k in range(n_forms // 2 + 1)], dtype=np.uint64
            ),
        }
        for name, array in arrays.items():
            np.save(os.path.join(colloc, f"{name}.npy"), array)
        with open(os.path.join(colloc, "vocab_strings.bin"), "wb") as f:
            f.write(strings)
        os.mkdir(os.path.join(self.path, "overflow_hits"))
        env = lmdb.open(os.path.join(self.path, "hits.lmdb"), map_size=1 << 26)
        with env.begin(write=True) as txn:
            for f, name in enumerate(names):
                if (self.forms == f).any():
                    txn.put(name.encode("utf8"), value_bytes(self.hits(self.forms == f)))
        env.close()

    def hits(self, which):
        """The Hits of the words which (a boolean array over them), as the index has them"""
        keys, fields, in_order, bad = compact(
            np.ascontiguousarray(self.rows[which]), self.sentences, self.division_of_row
        )
        assert in_order and bad < 0
        return hits_of(keys, fields)

    def of(self, term):
        """The words of a term (Term, or its (name, value) pairs), but those it excludes (a boolean array over them)"""
        term = term if isinstance(term, Term) else Term(term)
        which = np.ones(len(self.rows), bool)
        for key in term.excluded:
            parts = key.split(":")
            if parts[0] in ("pos", "tag"):
                which &= ~self.of(list(zip(parts[0::2], parts[1::2])))
                continue
            lemma = parts[0] == "lemma"
            word = int(parts[1 if lemma else 0][1:])
            rest = parts[2 if lemma else 1 :]
            which &= ~(
                ((self.forms // 2 if lemma else self.forms) == word) & self.of(list(zip(rest[0::2], rest[1::2])))
            )
        for name, value in term.pairs:
            ids = self.pos if name == "pos" else self.tag
            vocab = POS if name == "pos" else TAG
            if value == "[AN]":
                which &= np.isin(ids, [vocab.index("A"), vocab.index("N")])
            else:
                which &= ids == (vocab.index(value) if value in vocab else -1)
        return which

    def as_index_has_them(self, item):
        """The Hits of the forms of a group's item (a term: the words of each form with its properties, as the index
        has them under word:name:value; a form's otherwise)"""
        if isinstance(item, Hits):
            return [item]
        which = self.of(item)
        return [
            self.hits(which & (self.forms == f))
            for f in range(self.forms.max() + 1)
            if (which & (self.forms == f)).any()
        ]


def random_term(rng):
    """The (name, value) pairs of a term"""
    choice = rng.random()
    if choice < 0.5:
        return [("pos", POS[int(rng.integers(0, len(POS)))])]
    if choice < 0.7:
        return [("pos", POS[int(rng.integers(0, len(POS)))]), ("tag", TAG[int(rng.integers(0, len(TAG)))])]
    if choice < 0.85:
        return [("pos", "[AN]")]
    return [("tag", TAG[int(rng.integers(0, len(TAG)))])]


def random_excluded(rng, pairs):
    """A term of pairs, with what its group excludes, some of the time"""
    if rng.random() < 0.5:
        return pairs
    return Term(pairs, frozenset(e for e in EXCLUDED if rng.random() < 0.4))


@pytest.mark.unit
def test_attribute_term():
    names = {"pos", "tag", "type"}
    assert attribute_term("pos:ADJ", names) == [("pos", "ADJ")]
    assert attribute_term("pos:ADJ:tag:JJS", names) == [("pos", "ADJ"), ("tag", "JJS")]
    assert attribute_term("pos:A.*", names) == [("pos", "A.*")]
    for key in ("type:pos:NOUN", "lemma:aimer:pos:VERB", "pos", "pos:", "word:ADJ", "pos:ADJ:lemma:x", "pos:ADJ"):
        assert attribute_term(key, names - ({"pos"} if key == "pos:ADJ" else set())) is None, key
    assert attribute_term("pos:ADJ", frozenset()) is None
    # written to the .terms file as they are, not looked up among the words' keys
    for kind, token in (("ATTR", "pos:A.*"), ("ATTR", "pos:ADJ"), ("QUOTE", '"pos:ADJ"')):
        assert _expand_positive_token(kind, token, None, False, True, None, names) == [token.strip('"')]
        assert _expand_exclude_token(kind, token, None, False, True, None, names) == {token.strip('"')}


@pytest.mark.unit
def test_rows_and_ranges():
    keys = [
        np.array([(r << 24) | p for r, p in rows], dtype=np.uint64)
        for rows in ([(0, 1), (0, 3), (2, 1), (5, 2)], [(1, 4), (2, 2), (9, 1)])
    ]
    hits = [hits_of(k, np.zeros((len(k), 5), np.uint32)) for k in keys]
    starts = np.array([0, 0, 3, 6, 10], dtype=np.int64)  # (documents 1 to 3: rows 0-2, 3-5, 6-9)
    assert hit_rows(hits, starts, False).tolist() == [[0, 3], [5, 6], [9, 10]]
    assert hit_rows(hits[:1], starts, False).tolist() == [[0, 1], [2, 3], [5, 6]]
    assert hit_rows(hits, starts, True).tolist() == [[0, 3], [3, 6], [6, 10]]
    a = np.array([[0, 3], [5, 9]], dtype=np.int64)
    assert intersect(a, np.array([[2, 6], [8, 20]], dtype=np.int64)).tolist() == [[2, 3], [5, 6], [8, 9]]
    assert intersect(a, np.zeros((0, 2), np.int64)).tolist() == []


@pytest.mark.unit
def test_token_tables(tmp_path):
    """Each word's byte offset and page, from the hits of its form, the pages as runs; none of a database without word
    properties; an error if the index hasn't some word"""
    text = Text(np.random.default_rng(5), tmp_path / "db")
    assert write_token_tables(text.path, set())
    assert np.array_equal(np.load(os.path.join(text.path, TOKEN_BYTES)), text.rows[:, 8])
    starts, ids = np.load(os.path.join(text.path, PAGE_STARTS)), np.load(os.path.join(text.path, PAGE_IDS))
    pages = ids[np.searchsorted(starts, np.arange(len(text.rows)), "right") - 1]
    assert np.array_equal(pages, text.rows[:, 6]) and (np.diff(ids) != 0).all()
    env = lmdb.open(os.path.join(text.path, "hits.lmdb"), map_size=1 << 26)
    with env.begin(write=True) as txn:
        txn.delete(b"w0")
    env.close()
    with pytest.raises(WordIndexError):
        write_token_tables(text.path, set())
    for name in ("attr_pos_ids", "attr_tag_ids"):
        os.remove(os.path.join(text.path, "collocations", f"{name}.npy"))
    os.utime(os.path.join(text.path, "collocations"))
    assert write_token_tables(text.path, set()) is None


@pytest.mark.unit
@pytest.mark.parametrize("n_groups", [1, 2, 3])
def test_searches_with_terms_of_properties(n_groups, tmp_path, monkeypatch):
    """Searches of groups some of which are terms of word properties alone (or have some) find what they find in the
    hits of the words with those properties as the index has them, with a corpus (of documents and divisions) or not,
    in an order of documents or not, in parts of the documents of any size; and one term's hits as they are made are
    those of its words"""
    rng = np.random.default_rng(40 + n_groups)
    compared = 0
    for trial in range(60):
        text = Text(rng, tmp_path / f"db{trial}")
        if not len(text.rows):
            continue
        write_token_tables(text.path, set())
        groups = []
        for g in range(n_groups):
            choice = rng.random()
            if choice < 0.5 or (g == 0 and n_groups == 1):
                group = [random_excluded(rng, random_term(rng))]
            elif choice < 0.8:
                group = [text.hits(text.forms == int(rng.integers(0, 3)))]
            else:
                group = [random_excluded(rng, random_term(rng)), text.hits(text.forms == int(rng.integers(0, 3)))]
            groups.append([item for item in group if not isinstance(item, Hits) or len(item)])
        if all(isinstance(item, Hits) for group in groups for item in group):
            groups[0] = [random_term(rng)]
        stored = [[hits for item in group for hits in text.as_index_has_them(item)] for group in groups]
        if not all(stored):
            continue
        docs = sorted(set(rng.integers(1, 6, 3).tolist()))
        corpora = [
            None,
            np.unique(
                np.array([[docs[0], 0, 0, 0, 0, 0, 0]] + [[d, 1, 0, 0, 0, 0, 0] for d in docs[1:]], np.uint32), axis=0
            ),
        ]
        doc_order = (rng.permutation(np.arange(1, 6)).astype(np.uint32)[: int(rng.integers(1, 6))], None)
        out_cols = 9 + 2 * (n_groups - 1)
        if n_groups == 1:
            searches = [(_one_group_docs, (), ())]
        elif n_groups == 2:
            searches = [
                (_two_groups_docs, (6, order, distance, exact, False), _no_hits(2))
                for order, distance, exact in ((False, 3, False), (True, 0, False), (False, 2, True))
            ]
            searches.append((_phrase_docs, (), ()))
        else:
            searches = [
                (_n_groups_docs, (6, order, distance, False, None, 0, False), _no_sentences(3))
                for order, distance in ((False, 0), (True, 4), (False, 3))
            ]
            searches.append((_phrase_docs, (), ()))
        for call_bytes in (8 << 20, 4 * 9 * int(rng.integers(1, 4))):
            monkeypatch.setattr(multi_word_search, "_CALL_BYTES", call_bytes)
            for corpus in corpora:
                for order in (None, doc_order):
                    for kernel, args, pending in searches:
                        found = []
                        for forms in (
                            AttributeForms(text.path, groups, text.small, corpus=corpus),
                            _Forms(stored, text.small),
                        ):
                            out = io.BytesIO()
                            _search_docs(out, kernel, forms, corpus, out_cols, *args, pending=pending, doc_order=order)
                            found.append(out.getvalue())
                        assert found[0] == found[1], (
                            trial,
                            kernel.__name__,
                            args,
                            corpus is not None,
                            order is not None,
                        )
                        compared += bool(found[1])
        if n_groups == 1 and len(groups[0]) == 1:  # (as search_terms writes them)
            scan = TermScan(text.path, groups[0], 1, 4)
            made = []
            while (parts := scan.next()) is not None:
                made.append(scan.rows(*parts[0]))
            out = io.BytesIO()
            _search_docs(out, _one_group_docs, _Forms(stored, text.small), None, 9)
            assert np.concatenate(made).tobytes() == out.getvalue()
    assert compared > 100


@numba.njit
def _no_term_hits(n, terms):
    out = np.empty(n, dtype=np.bool_)
    for word in range(n):
        out[word] = no_term_hit(word, terms)
    return out


@pytest.mark.unit
def test_terms_with_words_excluded(tmp_path):
    """A term's hits are its words but those its group excludes (forms, lemmas, forms with properties, terms), as a
    scan makes them, counts them, and tells a word apart (in Python, and compiled: see no_term_hit)"""
    rng = np.random.default_rng(7)
    checked = 0
    for trial in range(40):
        text = Text(rng, tmp_path / f"db{trial}")
        if not len(text.rows):
            continue
        write_token_tables(text.path, set())
        terms = [Term(random_term(rng), frozenset(e for e in EXCLUDED if rng.random() < 0.4)) for _ in range(2)]
        expected = [text.of(term) for term in terms]
        scan = TermScan(text.path, terms[:1], 1, 4)
        assert scan.count() == expected[0].sum()
        made = []
        while (parts := scan.next()) is not None:
            made.append(scan.rows(*parts[0]))
        assert np.concatenate(made).tobytes() == text.rows[expected[0]].tobytes()
        matcher = TermMatcher(text.path, terms, {"pos", "tag"})
        assert [matcher.matches(w) for w in range(len(text.rows))] == (expected[0] | expected[1]).tolist()
        assert np.array_equal(_no_term_hits(len(text.rows), matcher.address), ~(expected[0] | expected[1]))
        assert _no_term_hits(len(text.rows), None).all()
        checked += int(expected[0].sum())
    assert checked > 100


@pytest.mark.unit
def test_collocates_but_the_hits_of_the_query_terms(tmp_path):
    """The collocation counts leave out the hits of the query's terms (as the address of their table), whatever else
    is filtered; none without any (None)"""
    rng = np.random.default_rng(11)
    for trial in range(20):
        text = Text(rng, tmp_path / f"db{trial}")
        if not len(text.rows):
            continue
        term = Term(random_term(rng), frozenset(e for e in EXCLUDED if rng.random() < 0.4))
        matcher = TermMatcher(text.path, [term], {"pos", "tag"})
        n_sentences = len(text.offsets) - 1
        sent_indices = np.arange(n_sentences, dtype=np.int64)
        q_pos = np.ones(n_sentences, dtype=np.uint32)  # (each sentence's first word the hit, not counted)
        token_ids = text.forms.astype(np.uint32)
        vocab_size = int(text.forms.max()) + 1
        is_filtered = np.zeros(vocab_size, dtype=np.bool_)
        first_words = text.offsets[:-1].astype(np.int64)
        not_hit = np.ones(len(text.rows), bool)
        not_hit[first_words[first_words < len(text.rows)]] = False
        no_attr = (np.empty(1, dtype=np.uint32), np.uint32(0), np.bool_(False))
        counts = _nb_fused_count(sent_indices, q_pos, text.offsets, token_ids, is_filtered, vocab_size).sum(axis=0)
        assert counts.tolist() == np.bincount(text.forms[not_hit], minlength=vocab_size).tolist()
        for terms, kept in ((None, not_hit), (matcher.address, not_hit & ~text.of(term))):
            counts = _nb_fused_count_terms(
                sent_indices, q_pos, q_pos, text.offsets, token_ids, is_filtered, *no_attr, vocab_size, np.int32(-1),
                terms
            ).sum(axis=0)
            assert counts.tolist() == np.bincount(text.forms[kept], minlength=vocab_size).tolist()
            lengths = np.diff(text.offsets).astype(np.int64)
            word_offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
            out_tokens = np.empty(len(text.rows), dtype=np.uint32)
            out_gids = np.empty(len(text.rows), dtype=np.int32)
            out_valid = np.empty(len(text.rows), dtype=np.bool_)
            _nb_gather_grouped(
                sent_indices, q_pos, q_pos, np.zeros(n_sentences, dtype=np.int32), text.offsets, token_ids,
                is_filtered, *no_attr, np.int32(-1), word_offsets, out_tokens, out_gids, out_valid
            )
            if terms is not None:
                _nb_unmark_term_hits(sent_indices, text.offsets, word_offsets, out_valid, terms)
            assert out_valid.tolist() == kept.tolist()


@pytest.mark.unit
def test_words_with_several_properties_at_once(tmp_path):
    """The hits of words with several properties found together are those found one by one, and those of the words
    with them"""
    rng = np.random.default_rng(3)
    text = Text(rng, tmp_path / "db")
    stored = {}
    for f in range(text.forms.max() + 1):
        for name, vocab in (("pos", POS), ("tag", TAG)):
            for value in vocab:
                which = (text.forms == f) & text.of([(name, value)])
                if which.any():
                    stored[f"w{f}:{name}:{value}"] = text.hits(which)
    keys = [f"w{f}:pos:{p}:tag:{t}" for f in range(text.forms.max() + 1) for p in POS for t in TAG] + ["w0", "w1:pos:N"]
    together = keys_with_properties(text.path, keys, stored.get)
    for key, hits in zip(keys, together):
        alone = hits_with_properties(text.path, key, stored.get)
        if key.count(":") < 4:
            assert hits is None and alone is None
            continue
        f, (p, t) = int(key.split(":")[0][1:]), key.split(":")[2::2]
        expected = rows(text.hits((text.forms == f) & text.of([("pos", p), ("tag", t)])), text.division_ids)
        assert np.array_equal(rows(hits, text.division_ids), expected), key
        assert np.array_equal(rows(alone, text.division_ids), expected), key


@pytest.mark.unit
def test_values_as_they_are_before_regexes(tmp_path):
    """A term's value with regex characters (P+D) is that value if the property has it, else a regex"""
    text = Text(np.random.default_rng(5), tmp_path / "db")
    tags = np.array(["NN", "N+", "VB", "JJ"], dtype=object)
    np.save(os.path.join(text.path, "collocations", "attr_tag_vocab.npy"), tags)
    for value, ids in (("N+", [1]), ("N.*", [0, 1]), ("N+N", [0])):
        matcher = TermMatcher(text.path, [[("tag", value)]], {"pos", "tag"})
        assert [matcher.matches(w) for w in range(len(text.rows))] == np.isin(text.tag, ids).tolist(), value


@pytest.mark.unit
def test_values_counted_from_hits(tmp_path):
    """The hits of hitlist rows counted by the value of a property their words have, in text order or not"""
    rng = np.random.default_rng(11)
    for trial in range(20):
        text = Text(rng, tmp_path / f"db{trial}")
        which = rng.random(len(text.rows)) < 0.5
        expected = np.bincount(text.tag[which], minlength=len(TAG)).tolist()
        rows = text.rows[which]
        assert value_counts(text.path, rows, "tag").tolist() == expected
        assert value_counts(text.path, rows[rng.permutation(len(rows))], "tag").tolist() == expected


@pytest.mark.unit
def test_words_and_their_properties_in_index_keys():
    """A key's word (a lemma with its prefix) and the properties it ends with: the word "lemma" too"""
    from philologic.runtime.word_properties import split_properties

    names = {"pos", "tag"}
    for key, expected in (
        ("aimer:pos:VERB:tag:VINF", ("aimer", [("pos", "VERB"), ("tag", "VINF")])),
        ("lemma:aimer:pos:VERB", ("lemma:aimer", [("pos", "VERB")])),
        ("lemma:tag:pos:NOUN", ("lemma:tag", [("pos", "NOUN")])),  # (the lemma "tag")
        ("lemma:pos:NOUN:tag:NC", ("lemma", [("pos", "NOUN"), ("tag", "NC")])),  # (the word "lemma")
        ("lemma:pos", ("lemma:pos", [])),
        ("3:16:tag:CD", ("3:16", [("tag", "CD")])),
        ("pos:NOUN", ("pos:NOUN", [])),
    ):
        assert split_properties(key, names) == expected, key
