"""Integration tests for a lemma among the properties of a word (said:lemma:say, said:pos:VERB:lemma:say) and of a term
of word properties alone (pos:VERB:lemma:say, the lemma's term lemma:say:pos:VERB), and for lemmas in a group with NOT
(lemma:say NOT said), on ELTeC: their hits are those of the words of the texts (words_and_philo_ids) with that lemma."""

import glob
import multiprocessing
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import pytest

REPO_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

pytestmark = pytest.mark.integration

# The words the tests need of the texts: their forms, and their lemmas
FORMS = ("said", "man", "men", "woman", "she")
LEMMAS = ("say", "say|said", "old", "man", "i.e", "feeling|feel")
LEMMA_STARTS = ("sa",)  # (lemma:sa.*)
HEAD = b'{"token":"'


class Word(NamedTuple):
    """A word of the texts: its hit, as hitlist rows have it, but the page (doc, div1, div2, div3, para, sent, word,
    byte), its form as the index has it (lowercased), and unquoted (ascii), its pos and lemma"""

    hit: tuple
    form: str
    ascii: str
    pos: str
    lemma: str


def text_words(path):
    """The words of a text (its words_and_philo_ids file) of FORMS, or with a lemma of LEMMAS"""
    from unidecode import unidecode
    import lz4.frame
    import orjson

    forms = {form.encode() for form in FORMS}
    lemmas = tuple(f'"lemma":"{lemma}"'.encode() for lemma in LEMMAS) + tuple(
        f'"lemma":"{start}'.encode() for start in LEMMA_STARTS
    )
    words = []
    with lz4.frame.open(path, "rb") as f:
        lines = f.read().split(b"\n")
    for line in lines:
        if not line.startswith(HEAD):
            continue
        token = line[len(HEAD) : line.find(b'"', len(HEAD))]
        if token.isascii():
            wanted = token.lower() in forms
        else:
            wanted = unidecode(token.decode("utf-8", errors="replace").lower()) in FORMS
        if not wanted and not any(lemma in line for lemma in lemmas):
            continue
        word = orjson.loads(line)
        if word.get("philo_type") != "word":
            continue
        position = [int(p) for p in word["position"].split()]
        form = word["token"].lower()
        words.append(Word(tuple(position[:8]), form, unidecode(form), word.get("pos"), word.get("lemma")))
    return words


@pytest.fixture(scope="module")
def words(eltec_db):
    paths = sorted(glob.glob(os.path.join(eltec_db.path, "words_and_philo_ids", "*.lz4")))
    assert paths
    spawn = multiprocessing.get_context("spawn")  # (the tests' threads: no fork)
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1), mp_context=spawn) as pool:
        return [word for text in pool.map(text_words, paths) for word in text]


def rows(db, q, method="single_term", method_arg=""):
    hits = db.query(q, method, method_arg)
    hits.finish()
    return hits.read_array()


def found(db, q, method="single_term", method_arg=""):
    """The hits of a query, as Word.hit has them, and those of the next words of a phrase (their word and byte)"""
    hits = [tuple(int(v) for v in row[[0, 1, 2, 3, 4, 5, 7, 8]]) + tuple(int(v) for v in row[9:]) for row in
            rows(db, q, method, method_arg)]
    assert len(set(hits)) == len(hits), q  # (no hit twice)
    return set(hits)


def expected(words, test):
    return {word.hit for word in words if test(word)}


def test_a_word_with_its_lemma(eltec_db, words):
    # (the forms of the texts as the index has them: those said finds, and quoted, "said")
    assert found(eltec_db, "said") == expected(words, lambda w: w.ascii == "said")
    assert found(eltec_db, '"said"') == expected(words, lambda w: w.form == "said")
    with_lemma = expected(words, lambda w: w.ascii == "said" and w.lemma == "say")
    assert 0 < len(with_lemma) < len(found(eltec_db, "said"))
    assert found(eltec_db, "said:lemma:say") == with_lemma
    assert found(eltec_db, '"said:lemma:say"') == expected(words, lambda w: w.form == "said" and w.lemma == "say")


@pytest.mark.parametrize(
    "q, test",
    [
        ("Said:lemma:say", lambda w: w.ascii == "said" and w.lemma == "say"),  # (the word as a word alone is)
        ("s.*d:lemma:say", lambda w: re.fullmatch("s.*d", w.ascii) and w.lemma == "say"),
        ("said:pos:VERB:lemma:say", lambda w: w.ascii == "said" and w.pos == "VERB" and w.lemma == "say"),
        ("said:lemma:say:pos:VERB", lambda w: w.ascii == "said" and w.pos == "VERB" and w.lemma == "say"),
        ("said:lemma:say[\\x7c]said", lambda w: w.ascii == "said" and w.lemma == "say|said"),  # (a regex of lemmas)
        ("said:lemma:sa.*", lambda w: w.ascii == "said" and re.fullmatch("sa.*", w.lemma or "")),  # (of several)
        ("s.*:lemma:say NOT said", lambda w: w.ascii.startswith("s") and w.ascii != "said" and w.lemma == "say"),
        ("woman | men:lemma:man", lambda w: w.ascii == "woman" or (w.ascii == "men" and w.lemma == "man")),
        ("pos:VERB:lemma:say", lambda w: w.pos == "VERB" and w.lemma == "say"),
        ("pos:VERB:lemma:say NOT said", lambda w: w.pos == "VERB" and w.lemma == "say" and w.ascii != "said"),
        ("pos:VERB:lemma:say NOT said:lemma:say", lambda w: w.pos == "VERB" and w.lemma == "say" and w.ascii != "said"),
        ("pos:ADV:lemma:i[.]e", lambda w: w.pos == "ADV" and w.lemma == "i.e"),  # (escaped, as facets write them)
        ("pos:NOUN:lemma:feeling[\\x7c]feel", lambda w: w.pos == "NOUN" and w.lemma == "feeling|feel"),
        # (NOT of lemmas: the words of the forms it excludes are no hits of them)
        ("lemma:say NOT said", lambda w: w.lemma == "say" and w.ascii != "said"),
        ("lemma:say:pos:VERB NOT said", lambda w: w.pos == "VERB" and w.lemma == "say" and w.ascii != "said"),
        ("lemma:sa.* NOT said", lambda w: re.fullmatch("sa.*", w.lemma or "") and w.ascii != "said"),
        ("lemma:say NOT pos:VERB", lambda w: w.lemma == "say" and w.pos != "VERB"),
    ],
)
def test_hits_are_those_of_the_words_with_the_lemma(eltec_db, words, q, test):
    hits = expected(words, test)
    assert hits
    assert found(eltec_db, q) == hits


def test_a_term_of_properties_alone_with_a_lemma_has_the_hits_of_the_lemma_with_them(eltec_db):
    expected_rows = sorted(map(tuple, rows(eltec_db, "lemma:say:pos:VERB").tolist()))
    assert expected_rows
    assert sorted(map(tuple, rows(eltec_db, "pos:VERB:lemma:say").tolist())) == expected_rows
    assert sorted(map(tuple, rows(eltec_db, '"pos:VERB:lemma:say"').tolist())) == expected_rows


def test_the_forms_of_a_word_with_a_lemma_are_those_of_the_lemma(eltec_db, words):
    hits = eltec_db.query("s.*:lemma:say", "single_term", "")
    hits.finish()
    with open(f"{hits.filename}.terms", encoding="utf8") as terms:
        forms = terms.read().split()
    expected_forms = {f"{w.form}:lemma:say" for w in words if w.lemma == "say" and w.ascii.startswith("s")}
    assert len(expected_forms) > 1
    assert sorted(forms) == sorted(expected_forms)


def phrases(first, second):
    """The hits of phrases of a word of first then one of second (Word.hit of each), as found has them"""
    at = {(hit[:6], hit[6]): hit for hit in second}
    return {a + at[(a[:6], a[6] + 1)][6:] for a in first if (a[:6], a[6] + 1) in at}


def test_in_phrases(eltec_db, words):
    old = expected(words, lambda w: w.pos == "ADJ" and w.lemma == "old")
    man = expected(words, lambda w: w.ascii == "man")
    hits = phrases(old, man)
    assert hits
    assert found(eltec_db, "pos:ADJ:lemma:old man", "phrase_ordered") == hits
    she = expected(words, lambda w: w.ascii == "she")
    said = expected(words, lambda w: w.ascii == "said" and w.lemma == "say")
    hits = phrases(she, said)
    assert hits
    assert found(eltec_db, "she said:lemma:say", "phrase_ordered") == hits
    not_said = expected(words, lambda w: w.lemma == "say" and w.ascii != "said")
    hits = phrases(she, not_said)
    assert hits
    assert found(eltec_db, "she lemma:say NOT said", "phrase_ordered") == hits


@pytest.mark.parametrize(
    "q, same",
    [
        ("pos:VERB:lemma:say man", "lemma:say:pos:VERB man"),
        ("lemma:say NOT said man", "s.*:lemma:say NOT said man"),  # (all the forms of say start with s)
    ],
)
@pytest.mark.parametrize("method, method_arg", [("proxy_unordered", "5"), ("sentence_ordered", "6")])
def test_in_cooccurrences(eltec_db, q, same, method, method_arg):
    expected_rows = sorted(map(tuple, rows(eltec_db, same, method, method_arg).tolist()))
    assert expected_rows
    assert sorted(map(tuple, rows(eltec_db, q, method, method_arg).tolist())) == expected_rows
