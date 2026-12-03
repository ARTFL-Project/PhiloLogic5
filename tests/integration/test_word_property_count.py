"""Integration tests for the word property counts (get_word_property_count.py) of queries whose words have properties
already: counted from their hits, each value's count is the number of hits of its own query."""

import os
import sys
import urllib.parse
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "www"))

from philologic.runtime import WebConfig, WSGIHandler  # noqa: E402
from scripts.get_word_property_count import get_word_property_count  # noqa: E402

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
