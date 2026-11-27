"""Searches sorted by fields of documents (HitList.sorts_documents) write their hits sorted as they find them: the
hits sorting them once all are found gives (HitList.sort_hits). And a single word's total is known before the end."""

import numpy as np
import pytest

from philologic.runtime.DB import DB
from philologic.runtime.HitList import sort_hits
from philologic.runtime.Query import resolve_method

QUERIES = [
    ("the", "proxy", "", "no"),  # one form, kept on its own (an overflow word)
    ("lov.*", "proxy", "", "no"),  # several forms
    ("love | death", "proxy", "", "no"),
    ("of the", "proxy", "0", "yes"),  # a phrase
    ("love death", "sentence", "", "no"),  # two words in a sentence
    ("the king", "proxy", "5", "no"),  # within 5 words
    ("my dear sir", "sentence", "", "no"),  # three words
    ("my dear sir", "proxy", "6", "yes"),
]
SORTS = [["author", "title"], ["year", "author"], ["title"]]
METADATA = [{}, {"year": "1850-1880"}]


@pytest.fixture
def fresh_hitlists(monkeypatch, tmp_path):
    """Each search searched again, in a hitlist directory of its own"""
    directories = iter(range(1 << 30))

    def hitlist_dir(self):
        path = tmp_path / str(next(directories))
        path.mkdir()
        return str(path)

    monkeypatch.setattr(DB, "hitlist_dir", property(hitlist_dir))


def hits_of(db, q, method, arg, sort_order=None, **metadata):
    hits = db.query(q, method, arg, sort_order=sort_order or ["rowid"], **metadata)
    hits.finish()
    return hits, np.frombuffer(hits.read_data(), dtype=np.uint32).reshape(-1, hits.length)


@pytest.mark.integration
@pytest.mark.parametrize("sort_order", SORTS, ids=",".join)
@pytest.mark.parametrize("metadata", METADATA, ids=["all", "1850-1880"])
def test_sorted_as_sorting_the_hits(eltec_db, fresh_hitlists, sort_order, metadata):
    found_some = 0
    for q, method, arg, order in QUERIES:
        method, arg = resolve_method(q, method, arg, order, eltec_db.locals.query_patterns)
        _, hits = hits_of(eltec_db, q, method, arg, **metadata)
        expected = hits[sort_hits(hits, eltec_db, sort_order, eltec_db.locals.ascii_conversion)]
        sorted_hits, found = hits_of(eltec_db, q, method, arg, sort_order, **metadata)
        assert ".sorted." not in sorted_hits.data_file  # written sorted by the search
        assert np.array_equal(found, expected), q
        found_some += len(found) > 0
    assert found_some >= len(QUERIES) - 1


@pytest.mark.integration
def test_other_sorts_once_found(eltec_db, fresh_hitlists):
    """Sorted by a field of divs, the hits are sorted once found, and only once one is read"""
    hits = eltec_db.query("love", "single_term", "0", sort_order=["head"])
    assert hits.total() == len(eltec_db.query("love", "single_term", "0").read_array())
    assert hits.fh is hits.hitlist_fh  # not sorted for its total
    first = hits[0]
    assert ".sorted.head" in hits.data_file and first.philo_id


@pytest.mark.integration
@pytest.mark.parametrize("q", ["the", "lov.*", "love | death", "zzzzz"])
def test_total_known_at_once(eltec_db, fresh_hitlists, q):
    hits = eltec_db.query(q, "single_term", "0")
    total = hits.total()
    hits.finish()
    assert total == len(hits)
    with open(hits.filename + ".total", encoding="utf8") as said:
        assert int(said.read()) == total
