"""Unit tests for the words of other scripts than Latin looked up by their letters without diacritics (unaccented_words.lmdb):
with ascii_conversion, a search typed in Greek letters finds the words of its letters with any diacritics, but not those
that unidecode makes the same Latin letters (ηστο found ἔστω, both esto), which a search in Latin letters still finds."""

import io
import os
import shutil
import sys
from pathlib import Path

import lmdb
import pytest
from unidecode import unidecode

REPO_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from philologic.runtime import term_expansion
from philologic.runtime.Query import split_terms
from philologic.runtime.QuerySyntax import group_terms, parse_query
from philologic.runtime.term_expansion import (
    UNACCENTED_WORDS,
    build_unaccented_words,
    cut_terms,
    excluded_forms,
    expand_autocomplete,
    expand_query_not,
    unaccented,
)
from philologic.utils import unaccented_words

from .test_plain_text_parser import new_load  # noqa: F401

WORDS = ["ἧστο", "ἦστο", "ἧστό", "Ἧστο", "ᾖστο", "ἔστω", "ἕστο", "esto", "ὁδός", "ὁδοῦ", "été", "ete"]
ETA = ["ἧστο", "ἦστο", "ἧστό", "Ἧστο", "ᾖστο"]
ESTO = ["ἧστο", "ἦστο", "ἧστό", "Ἧστο", "ᾖστο", "ἔστω", "ἕστο", "esto"]


def norm_word_lmdb(db_path, lowercase=True):
    """The norm_word.lmdb of WORDS in db_path/frequencies, as loads make it with ascii_conversion (some keep the case
    of the words: lowercase False): its frequency file"""
    words = {}
    for word in WORDS:
        words.setdefault(unidecode(word.lower() if lowercase else word), []).append(word)
    (db_path / "frequencies").mkdir(exist_ok=True)
    env = lmdb.open(str(db_path / "frequencies" / "normalized_word_frequencies.lmdb"), map_size=1 << 20)
    with env.begin(write=True) as txn:
        for key, forms in words.items():
            txn.put(key.encode(), "\x00".join(forms).encode())
    env.close()
    return str(db_path / "frequencies" / "normalized_word_frequencies")


@pytest.fixture
def frequency_file(tmp_path):
    """The frequency file of a database with ascii_conversion and its unaccented words"""
    frequency_file = norm_word_lmdb(tmp_path)
    build_unaccented_words(str(tmp_path))
    return frequency_file


def forms(query, frequency_file, ascii_conversion=True, lowercase=True):
    """The forms the terms of query expand to, a group a line"""
    terms = io.StringIO()
    expand_query_not(split_terms(group_terms(parse_query(query))), frequency_file, terms, ascii_conversion, lowercase)
    return [sorted(group.split()) for group in terms.getvalue().split("\n\n")]


@pytest.mark.unit
@pytest.mark.parametrize(
    "word, letters",
    [
        ("ἧστο", "ηστο"),
        ("ᾖστο", "ηστο"),  # the iota subscript, a diacritic
        ("ΗΣΤΟΣ", "ηστοσ"),  # ς and σ alike, as case folding makes them
        ("ἔστω", "εστω"),
        ("ёлка", "елка"),
        ("שָׁלוֹם", "שלום"),  # Hebrew points
        ("كَتَبَ", "كتب"),  # Arabic vowel marks
        ("कुल", "कुल"),  # a Devanagari vowel sign is a letter: not कल
        ("中国", "中国"),
        ("été", "ete"),
    ],
)
def test_letters_without_diacritics(word, letters):
    assert unaccented(word) == letters


@pytest.mark.unit
@pytest.mark.parametrize("token, other_script", [("ηστο", True), ("λ\\w+", True), ("été", False), ("dʼesto", False)])
def test_letters_of_other_scripts(token, other_script):
    """Letters of other scripts than Latin, not those of all scripts (the apostrophe ʼ)"""
    assert term_expansion._non_latin(token) == other_script


@pytest.mark.unit
def test_case_kept_without_lowercase():
    """Without lowercase_index, words keep their case, but not the forms of lower-case letters (ς as σ)"""
    assert unaccented("Ἧστος", lowercase=False) == "Ηστοσ"


@pytest.mark.unit
class TestSearches:
    """Searches typed in Greek letters find the words of their letters, those typed in Latin letters every word they
    are in Latin letters, as before"""

    @pytest.mark.parametrize(
        "query, expected",
        [
            ("ηστο", ETA),
            ("ἧστο", ETA),
            ("ΗΣΤΟ", ETA),
            ("εστω", ["ἔστω"]),
            ("esto", ESTO),
            ("ηστ.*", ETA),
            ("ἧστ.*", ETA),
            ("ὁδος", ["ὁδός"]),
            ("οδο.*", ["ὁδός", "ὁδοῦ"]),
            ("ete", ["ete", "été"]),
            ('"ἧστο"', ["ἧστο"]),
            ("esto NOT ηστο", ["esto", "ἔστω", "ἕστο"]),
            ("ηστο | εστω", ETA + ["ἔστω"]),
        ],
    )
    def test_forms(self, frequency_file, query, expected):
        assert forms(query, frequency_file) == [sorted(expected)]

    def test_excluded(self, frequency_file):
        split = split_terms(group_terms(parse_query("esto NOT ηστο")))
        assert excluded_forms(split, frequency_file, True, True) == [set(ETA)]

    def test_case_kept_without_lowercase(self, tmp_path):
        frequency_file = norm_word_lmdb(tmp_path, lowercase=False)
        build_unaccented_words(str(tmp_path), lowercase=False)
        assert forms("Ηστο", frequency_file, lowercase=False) == [["Ἧστο"]]
        assert forms("ηστο", frequency_file, lowercase=False) == [sorted(["ἧστο", "ἦστο", "ἧστό", "ᾖστο"])]

    def test_without_ascii_conversion(self, frequency_file):
        """Words are then found as they are"""
        assert forms("ἧστο", frequency_file, ascii_conversion=False) == [["ἧστο"]]

    def test_without_the_index(self, tmp_path):
        """Databases loaded before find them in Latin letters, as they did"""
        assert forms("ηστο", norm_word_lmdb(tmp_path)) == [sorted(ESTO)]

    def test_autocomplete(self, frequency_file, tmp_path):
        lmdb.open(str(tmp_path / "hits.lmdb"), map_size=1 << 20).close()  # (no hits: ordered by their forms)

        def suggest(kind, token):
            return sorted(expand_autocomplete(kind, token, frequency_file, str(tmp_path), True, True))

        assert suggest("TERM", "ἧστ") == sorted(ETA)
        assert suggest("TERM", "ηστ.") == sorted(ETA)
        assert suggest("QUOTE", '"ηστ') == sorted(ETA)
        assert suggest("TERM", "est") == sorted(ESTO)

    def test_cut_terms(self, frequency_file, monkeypatch):
        """A regex with no literal start of letters scans them all, and says when the cap cut it"""
        monkeypatch.setattr(term_expansion, "REGEX_EXPANSION_CAP", 2)
        split = split_terms(group_terms(parse_query("[ηε]στ.*")))
        assert cut_terms(split, frequency_file, True, True) == [("[ηε]στ.*", False)]


@pytest.mark.unit
class TestAutocompleteOrder:
    """Autocomplete suggests the words of a term in Greek letters most frequent first, as it does other words: from a
    table of the prefixes more start with than it suggests, written with the index, ordering the few of any other"""

    HITS = {"ἔστω": 50, "ἧστο": 40, "ἦστο": 30, "ἧστό": 20, "Ἧστο": 10, "ὁδός": 9, "ὁδοῦ": 8, "ᾖστο": 5, "ἕστο": 3}

    @pytest.fixture
    def suggest(self, tmp_path, monkeypatch):
        monkeypatch.setattr(term_expansion, "AUTOCOMPLETE_SUGGESTIONS", 2)
        frequency_file = norm_word_lmdb(tmp_path)
        by_hits = sorted(WORDS, key=lambda word: -self.HITS.get(word, 1))  # (the frequency file's order)
        Path(frequency_file).write_text("".join(f"{unidecode(w.lower())}\t{w}\n" for w in by_hits), "utf-8")
        env = lmdb.open(str(tmp_path / "hits.lmdb"), map_size=1 << 20)
        with env.begin(write=True) as txn:
            for word in WORDS:  # (the index's values: their number of hits first, see runtime/hits.py)
                txn.put(word.encode(), self.HITS.get(word, 1).to_bytes(8, "little"))
        env.close()
        build_unaccented_words(str(tmp_path))
        return lambda token, max_results=10: expand_autocomplete(
            "TERM", token, frequency_file, str(tmp_path), True, True, max_results
        )

    def test_table(self, tmp_path, suggest):
        env = lmdb.open(str(tmp_path / "frequencies" / "autocomplete_unaccented.lmdb"), readonly=True, lock=False)
        with env.begin() as txn:
            table = {bytes(k).decode(): bytes(v).decode().split("\x00") for k, v in txn.cursor()}
        env.close()
        assert table == {prefix: ["ἧστο", "ἦστο"] for prefix in ("η", "ησ", "ηστ", "ηστο")}

    def test_most_frequent_first(self, suggest):
        assert suggest("ἧστ") == ["ἧστο", "ἦστο"]  # from the table
        assert suggest("εσ") == ["ἔστω", "ἕστο"]  # few, ordered
        assert suggest("ηστ.") == ["ἧστο", "ἦστο", "ἧστό", "Ἧστο", "ᾖστο"]
        assert suggest("ηστ.", max_results=1) == ["ἧστο"]

    def test_transliteration(self, tmp_path, suggest):
        """The words in Latin letters a term is and those of the letters it spells, most frequent first"""
        (tmp_path / "db.locals.py").write_text(f"transliteration = {BETA_CODE!r}\n", encoding="utf8")
        assert suggest("est") == ["ἔστω", "ἕστο", "esto"]
        assert suggest("hst", max_results=1) == ["ἧστο"]

    def test_without_the_table(self, tmp_path, suggest):
        """The index written by an earlier version, without its table: suggestions in alphabetical order"""
        shutil.rmtree(tmp_path / "frequencies" / "autocomplete_unaccented.lmdb")
        assert suggest("εσ") == ["ἕστο", "ἔστω"]


@pytest.mark.unit
class TestDatabasesLoadedBefore:
    """philologic.utils.unaccented_words writes the index of databases loaded before"""

    @staticmethod
    def database(tmp_path, db_locals):
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "db.locals.py").write_text(db_locals, encoding="utf8")
        return norm_word_lmdb(tmp_path / "data", lowercase="lowercase_index = False" not in db_locals)

    def test_written(self, tmp_path):
        frequency_file = self.database(tmp_path, "ascii_conversion = True\nlowercase_index = False\n")
        assert unaccented_words.main([str(tmp_path)])
        assert forms("Ηστο", frequency_file, lowercase=False) == [["Ἧστο"]]

    def test_without_ascii_conversion(self, tmp_path):
        self.database(tmp_path, "ascii_conversion = False\n")
        assert unaccented_words.main([str(tmp_path)])
        assert not (tmp_path / "data" / "frequencies" / UNACCENTED_WORDS).exists()

    def test_kept_unless_forced(self, tmp_path):
        frequency_file = self.database(tmp_path, "ascii_conversion = True\n")
        index = tmp_path / "data" / "frequencies" / UNACCENTED_WORDS
        index.mkdir()
        assert unaccented_words.main([str(tmp_path)])
        assert not list(index.iterdir())
        assert unaccented_words.main([str(tmp_path)], force=True)
        assert forms("ηστο", frequency_file) == [sorted(ETA)]


BETA_CODE = {
    "a": "α", "b": "β", "g": "γ", "d": "δ", "e": "ε", "z": "ζ", "h": "η", "q": "θ", "i": "ι", "k": "κ", "l": "λ",
    "m": "μ", "n": "ν", "c": "ξ", "o": "ο", "p": "π", "r": "ρ", "s": "σ", "t": "τ", "u": "υ", "f": "φ", "x": "χ",
    "y": "ψ", "w": "ω",
}  # fmt: skip


@pytest.mark.unit
class TestTransliteration:
    """With the transliteration of db.locals, a search in Latin letters finds the words of another script it spells
    letter for letter (Beta Code: h is η, e ε), with any diacritics, and the words in Latin letters it is"""

    @pytest.fixture
    def frequency_file(self, tmp_path):
        frequency_file = norm_word_lmdb(tmp_path)
        build_unaccented_words(str(tmp_path))
        (tmp_path / "db.locals.py").write_text(f"transliteration = {BETA_CODE!r}\n", encoding="utf8")
        return frequency_file

    @pytest.mark.parametrize(
        "query, expected",
        [
            ("hsto", ETA),
            ("estw", ["ἔστω"]),
            ("esto", ["esto", "ἕστο"]),
            ("ete", ["ete", "été"]),
            ("hst.*", ETA),
            ("odos", ["ὁδός"]),
            ("ηστο", ETA),
            ('"hsto"', ["hsto"]),  # as it is
            ('hsto NOT "ἧστό"', ["ἧστο", "ἦστο", "Ἧστο", "ᾖστο"]),
            ("esto NOT estw", ["esto", "ἕστο"]),
        ],
    )
    def test_forms(self, frequency_file, query, expected):
        assert forms(query, frequency_file) == [sorted(expected)]

    def test_capitals(self, tmp_path):
        frequency_file = norm_word_lmdb(tmp_path, lowercase=False)
        build_unaccented_words(str(tmp_path), lowercase=False)
        (tmp_path / "db.locals.py").write_text(f"transliteration = {BETA_CODE!r}\n", encoding="utf8")
        assert forms("Hsto", frequency_file, lowercase=False) == [["Ἧστο"]]

    def test_autocomplete(self, frequency_file, tmp_path):
        lmdb.open(str(tmp_path / "hits.lmdb"), map_size=1 << 20).close()  # (no hits: ordered by their forms)
        assert sorted(expand_autocomplete("TERM", "hst", frequency_file, str(tmp_path), True, True)) == sorted(ETA)
        assert sorted(expand_autocomplete("TERM", "est", frequency_file, str(tmp_path), True, True)) == sorted(
            ["esto", "ἔστω", "ἕστο"]
        )

    def test_without_the_index(self, tmp_path):
        """Databases loaded before find words as before until they have it"""
        frequency_file = norm_word_lmdb(tmp_path)
        (tmp_path / "db.locals.py").write_text(f"transliteration = {BETA_CODE!r}\n", encoding="utf8")
        assert forms("esto", frequency_file) == [sorted(ESTO)]

    def test_changed(self, frequency_file, tmp_path):
        """Read again once db.locals changes"""
        assert forms("hsto", frequency_file) == [sorted(ETA)]
        (tmp_path / "db.locals.py").write_text("transliteration = {}\n", encoding="utf8")
        os.utime(tmp_path / "db.locals.py", ns=(1, 1))
        assert forms("hsto", frequency_file) == [[]]

    def test_written_by_loads(self, new_load):  # noqa: F811
        from philologic.Config import DB_LOCALS_DEFAULTS, DB_LOCALS_HEADER, Config

        loader = new_load(f"transliteration = {BETA_CODE!r}\n", "xml")
        loader.write_db_config()
        db_locals = Config(str(Path(loader.destination) / "db.locals.py"), DB_LOCALS_DEFAULTS, DB_LOCALS_HEADER)
        assert db_locals["transliteration"] == BETA_CODE
