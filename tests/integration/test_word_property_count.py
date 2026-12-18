"""Integration tests for the word property counts (get_word_property_count.py) of queries whose words have properties
already: counted from their hits, each value's count is the number of hits of its own query."""

import os
import re
import sys
import urllib.parse
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "www"))

from philologic.runtime import WebConfig, WSGIHandler  # noqa: E402
from philologic.runtime.QuerySyntax import parse_query  # noqa: E402
from scripts.get_word_property_count import get_word_property_count, with_lemma  # noqa: E402

pytestmark = pytest.mark.integration

AUTHOR = "Trollope, Anthony (1815-1882)"


def call(fn, db, **params):
    root = os.path.dirname(os.path.normpath(db.path))
    config = WebConfig(root)
    return fn(WSGIHandler({"QUERY_STRING": urllib.parse.urlencode(params), "PHILOLOGIC_DBPATH": root}, config), config)


def total(db, q, **metadata):
    """The number of hits of a query, once its search is done (it goes on once a term's total is known)"""
    hits = db.query(q, "proxy", "", **metadata)
    hits.finish()
    return len(hits)


def has_lemma(lemma, q):
    """Whether the first term of q has lemma, as a regex matching it alone if it has to (lemma:i[.]e:pos:ADV for i.e)"""
    return re.fullmatch(re.search(r'lemma:([^:\s"]+)', q)[1], lemma) is not None


def counts(db, q, word_property, **metadata):
    return call(get_word_property_count, db, q=q, word_property=word_property, **metadata)["results"]


@pytest.mark.parametrize(
    "q, word_property",
    [
        ("join:left", "pos"),
        ("pos:PART", "join"),
        ("pos:A.*", "pos"),
        ("pos:VERB NOT said", "join"),
        ("man:pos:NOUN", "pos"),
        ("lemma:man:pos:NOUN | pos:ADJ", "pos"),
    ],
)
def test_each_count_is_that_of_its_query(eltec_db, q, word_property):
    results = counts(eltec_db, q, word_property)
    assert results
    assert sum(r["count"] for r in results) <= total(eltec_db, q)
    for result in results:
        assert total(eltec_db, result["q"]) == result["count"], result


def test_counts_of_a_term_are_those_of_its_words(eltec_db):
    column = os.path.join(eltec_db.path, "collocations", "attr_{}_{}.npy")
    pos, join = (np.load(column.format(name, "ids")) for name in ("pos", "join"))
    pos_vocab, join_vocab = (list(np.load(column.format(name, "vocab"), allow_pickle=True)) for name in ("pos", "join"))
    expected = np.bincount(pos[join == join_vocab.index("left")], minlength=len(pos_vocab))
    configured = WebConfig(os.path.dirname(os.path.normpath(eltec_db.path))).word_attributes["pos"]
    found = {r["label"]: r["count"] for r in counts(eltec_db, "join:left", "pos")}
    assert found == {
        value: int(expected[i]) for i, value in enumerate(pos_vocab) if expected[i] and value in configured
    }
    regex = counts(eltec_db, "pos:A.*", "pos")  # (the value it has instead of the regex)
    assert regex and [r["q"] for r in regex] == [f"pos:{r['label']}" for r in regex]


def test_counts_in_a_metadata_corpus(eltec_db):
    author = {"author": f'"{AUTHOR}"'}
    results = counts(eltec_db, "pos:VERB NOT said", "join", **author)
    assert results
    whole = {r["label"]: r["count"] for r in counts(eltec_db, "pos:VERB NOT said", "join")}
    for result in results:
        assert total(eltec_db, result["q"], **author) == result["count"], result
        assert result["count"] < whole[result["label"]]


@pytest.mark.parametrize("q", ["pos:VERB", "pos:A.*", "pos:ADJ | pos:ADV"])
def test_each_lemma_of_terms_of_properties_alone_has_the_query_of_its_hits(eltec_db, q):
    """lemma:say:pos:VERB for the lemma say of pos:VERB: its count is that of the query, which the clients link to"""
    results = counts(eltec_db, q, "lemma")
    assert results and all("q" in r for r in results)
    for result in results[:10] + results[-10:]:
        assert has_lemma(result["label"], result["q"]) and result["q"].endswith(f":{q.split()[-1]}"), result
        assert total(eltec_db, result["q"]) == result["count"], result


def test_lemma_queries_in_a_metadata_corpus(eltec_db):
    author = {"author": f'"{AUTHOR}"'}
    results = [r for r in counts(eltec_db, "pos:VERB", "lemma", **author) if "q" in r]
    assert results
    for result in results[:10]:
        assert total(eltec_db, result["q"], **author) == result["count"], result


@pytest.mark.parametrize("q", ["lemma:man", "lemma:m.n", "lemma:m.n:pos:N.*", "lemma:man | pos:ADV"])
def test_each_lemma_of_a_search_of_lemmas_has_the_query_of_its_hits(eltec_db, q):
    """lemma:men for the lemma men of lemma:m.n, lemma:man | lemma:man:pos:ADV for the lemma man of lemma:man | pos:ADV
    (and lemma:so:pos:ADV for so)"""
    results = counts(eltec_db, q, "lemma")
    assert results and all("q" in r for r in results)
    for result in results[:10] + results[-10:]:
        assert has_lemma(result["label"], result["q"]), result
        assert total(eltec_db, result["q"]) == result["count"], result


def test_lemmas_the_query_syntax_would_read_otherwise(eltec_db):
    """lemma:i[.]e:pos:ADV for the lemma i.e, which lemma:i.e:pos:ADV would read as a regex, and
    lemma:further/far[\\x7c][*][*]further/far:pos:ADV for further/far|**further/far, split at its |"""
    results = counts(eltec_db, "pos:ADV", "lemma")
    escaped = [r for r in results if "[" in r.get("q", "")]
    assert len(escaped) > 10 and all("q" in r for r in results)
    assert {"lemma:i[.]e:pos:ADV", r"lemma:further/far[\x7c][*][*]further/far:pos:ADV"} <= {r["q"] for r in escaped}
    for result in escaped:
        assert total(eltec_db, result["q"]) == result["count"], result


@pytest.mark.parametrize(
    "q",
    ["man", "m.n", "feel.*", '"man"', "man:pos:NOUN", "said | says", "pos:VERB NOT said", "m.n NOT men"]
    + ["said:lemma:sa.*", "pos:VERB:lemma:s.*", "s.*:lemma:say NOT said"],
)
def test_each_lemma_of_a_search_of_words_has_the_query_of_its_hits(eltec_db, q):
    """m.n:lemma:man for the lemma man of m.n, the word with that lemma, and lemma:say:pos:VERB NOT said for the lemma
    say of pos:VERB NOT said"""
    results = counts(eltec_db, q, "lemma")
    assert results and all("q" in r for r in results)
    for result in results[:10] + results[-10:]:
        assert has_lemma(result["label"], result["q"]), result
        assert total(eltec_db, result["q"]) == result["count"], result


@pytest.mark.parametrize("q", ["said:lemma:say", "pos:VERB:lemma:say NOT said", "lemma:say NOT said"])
def test_counts_of_a_search_with_a_lemma(eltec_db, q):
    """said:lemma:say:pos:VERB for the VERBs of said:lemma:say, and lemma:say:pos:VERB NOT said for those of
    lemma:say NOT said, whose NOT leaves out said, which the index has under lemma:say:pos:VERB: counted from hits"""
    results = counts(eltec_db, q, "pos")
    assert results
    for result in results:
        assert total(eltec_db, result["q"]) == result["count"], result


def test_the_query_of_a_lemma_with_a_space():
    """Its space as a regex class, which the query syntax keeps in the term (no database of the tests has such a
    lemma, as νῦν δή in Greek ones)"""
    terms = ([(None, "lemma:", ":pos:ADV")], "")
    q = with_lemma(terms, "lemma:νῦν δή")
    assert parse_query(q) == [("LEMMA_ATTR", q)]
    assert has_lemma("νῦν δή", q) and not has_lemma("νῦν", q)
    assert with_lemma(terms, "lemma:νῦν") == "lemma:νῦν:pos:ADV"


@pytest.mark.parametrize("q", ["m.n", "lemma:m.n", "feel.* | said", "lemma:.*ness", "m.n NOT men"])
def test_counts_of_a_regex_are_those_of_its_search(eltec_db, q, monkeypatch):
    """Counted from the hits of the search, not from the index keys of the regex with each value, which take a scan
    of the index each: more than a thousand for the pos tagset of a Greek database"""
    module = sys.modules[get_word_property_count.__module__]
    monkeypatch.setattr(module, "index_keys", lambda *args: pytest.fail("an expansion of the regex for each value"))
    results = counts(eltec_db, q, "pos")
    assert results
    assert sum(r["count"] for r in results) == total(eltec_db, q)
    for result in results:
        assert total(eltec_db, result["q"]) == result["count"], result


@pytest.mark.parametrize("q", ["pos:PART", "m.n"])
def test_no_count_of_words_without_the_property(eltec_db, q):
    """Most words have no join: their value is empty, which no query finds (m.n:join:), so it has no count even in a
    database that lists it among the values"""

    def with_empty_value(request, config):
        config.word_attributes["join"] = ["", *config.word_attributes["join"]]
        return get_word_property_count(request, config)

    results = call(with_empty_value, eltec_db, q=q, word_property="join")["results"]
    assert "" not in [r["label"] for r in results]
    for result in results:
        assert total(eltec_db, result["q"]) == result["count"], result
