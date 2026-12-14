"""Unit tests for query term expansion: regex tokens, .terms files, and the width of hits."""

import sys
from pathlib import Path

import pytest

# Add PhiloLogic to path
REPO_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from philologic.runtime.Query import get_word_groups, resolve_method, words_per_hit
from philologic.runtime import term_expansion
from philologic.runtime.QuerySyntax import group_terms, parse_query
from philologic.runtime.Query import split_terms
from philologic.runtime.term_expansion import (
    _expand_exclude,
    _expand_positive,
    _forms_pattern,
    _is_regex_pattern,
    _lmdb_expand_term,
    _normalize_pattern,
    cut_terms,
    expand_autocomplete,
)


@pytest.mark.unit
class TestRegexTokens:
    """Tests for telling regex tokens from words, and how they are scanned for."""

    @pytest.mark.parametrize("token", ["sens.*", "couleu?r", "[aeiou]rt", "lov.*:pos:NOUN", "lemma:constitut.*"])
    def test_regex(self, token):
        assert _is_regex_pattern(token)

    @pytest.mark.parametrize("token", ["hamlet", "Art)", "l'art"])
    def test_word(self, token):
        assert not _is_regex_pattern(token)

    @pytest.mark.parametrize("token", ["(Art", "art[", "*nvit*", "italie\\", "du).*"])
    def test_invalid_regex_is_a_word(self, token):
        """A token that does not compile is looked up as a word, rather than failing the search."""
        assert not _is_regex_pattern(token)

    def test_prefix_and_pattern(self):
        assert _normalize_pattern("Sens.*") == (b"sens", "sens.*")

    def test_quantified_character_is_not_in_prefix(self):
        """A quantifier makes the character before it optional: "couleu?r" also matches "couler"."""
        prefix, pattern = _normalize_pattern("couleu?r")
        assert prefix == b"coule"
        assert pattern == "coule(?:u)?r"
        prefix, pattern = _normalize_pattern("ab+c")
        assert prefix == b"ab"

    def test_quantified_character_is_normalized(self):
        prefix, pattern = _normalize_pattern("CŒ?ur")
        assert prefix == b"c"
        assert pattern == "c(?:oe)?ur"

    def test_literal_is_escaped(self):
        """Characters of the literal part that are not metacharacters here still match only themselves."""
        assert _normalize_pattern("x-y.*") == (b"x-y", r"x\-y.*")

    def test_backslash_ends_literal(self):
        assert _normalize_pattern(r"a\.b.*") == (b"a", r"a\.b.*")

    def test_forms_pattern_is_not_normalized(self):
        assert _forms_pattern("lemma:Être.*") == ("lemma:Être".encode("utf-8"), "lemma:Être.*")


@pytest.mark.unit
class TestRegexNormalization:
    """Plain terms are accent- and case-insensitive, regexes too: all their literal characters are normalized as the
    keys of norm_word.lmdb are, not only those before the first metacharacter."""

    @pytest.mark.parametrize(
        "token, expected",
        [
            (".*té", (b"", ".*te")),
            ("pr.mière", (b"pr", "pr.miere")),
            ("Lib.rTé", (b"lib", "lib.rte")),
            ("a[MN]our", (b"a", "a[mn]our")),
            ("[éè]t.*", (b"et", "et.*")),  # a class of one letter once normalized is that letter, to scan from
            ("libert[éèê]s?", (b"liberte", "liberte(?:s)?")),
            ("[œa]uvre", (b"", "(?:[a]|oe)uvre")),  # œ is two letters, which a class can't hold
            ("cœ?ur", (b"c", "c(?:oe)?ur")),
            ("œuvre.*", (b"oeuvre", "oeuvre.*")),
            ("[^é]tat", (b"", "[^e]tat")),
            ("[A-Z]tat", (b"", "[a-z]tat")),
            (r"\w+ité", (b"", r"\w+ite")),  # escapes stay as they are
            (r"\p{L}+É", (b"", r"\p{L}+e")),
            ("x(?:é|È)s", (b"x", "x(?:e|e)s")),
            ("é{2}", (b"", "(?:e){2}")),
        ],
    )
    def test_normalized(self, token, expected):
        assert _normalize_pattern(token) == expected


@pytest.fixture
def norm_words(tmp_path):
    """A norm_word.lmdb: normalized keys, and the forms of each."""
    import lmdb

    env = lmdb.open(str(tmp_path / "norm_word.lmdb"), map_size=1 << 20)
    forms = {"etat": ["état", "etat", "ètat"], "etats": ["états"], "ete": ["été", "ete"], "etes": ["étés", "êtes"]}
    with env.begin(write=True) as txn:
        for key, values in forms.items():
            txn.put(key.encode(), "\x00".join(values).encode())
    yield env
    env.close()


@pytest.mark.unit
class TestQuotedRegex:
    """Quoted terms are accent-sensitive, regexes too: their forms are matched as they are."""

    @pytest.mark.parametrize(
        "token, forms",
        [
            ('"été.*"', ["été", "étés"]),
            ('"ete.*"', ["ete"]),
            ('"[ée]tat"', ["état", "etat"]),
            ('"[éê]t.s"', ["étés", "êtes"]),
        ],
    )
    def test_quoted(self, norm_words, token, forms):
        with norm_words.begin(buffers=True) as txn:
            assert sorted(_expand_positive("QUOTE", token, txn, True, True)) == sorted(forms)

    def test_empty_term(self, norm_words):
        """A term normalized to nothing (an emoji) matches nothing: LMDB fails on an empty key."""
        with norm_words.begin(buffers=True) as txn:
            assert _expand_positive("TERM", "\U0001F600", txn, True, True) == []
            assert _expand_positive("QUOTE", '""', txn, True, True) == []

    def test_unclosed_quote(self, norm_words):
        with norm_words.begin(buffers=True) as txn:
            assert _expand_positive("QUOTE", '"état', txn, True, True) == ["état"]

    def test_plain(self, norm_words):
        with norm_words.begin(buffers=True) as txn:
            assert sorted(_expand_positive("TERM", "ét.s", txn, True, True)) == sorted(["étés", "êtes"])
            assert sorted(_expand_positive("TERM", "ÉT.T.*", txn, True, True)) == sorted(["état", "etat", "ètat", "états"])


# norm_word.lmdb of a database loaded with the long s as an s, and of one loaded before, with it as it is
LOADED_WITH_S = {"son": ["son"], "sont": ["sont"]}
LOADED_BEFORE = {"son": ["son", "ſon"], "sont": ["sont", "ſont"]}


def norm_index(tmp_path, forms):
    """A norm_word.lmdb with the forms of each key, closed: its path without the .lmdb"""
    import lmdb

    env = lmdb.open(str(tmp_path / "norm_word.lmdb"), map_size=1 << 20)
    with env.begin(write=True) as txn:
        for key, values in forms.items():
            txn.put(key.encode(), "\x00".join(values).encode())
    env.close()
    return str(tmp_path / "norm_word")


@pytest.fixture
def long_s_txn(tmp_path, request):
    import lmdb

    env = lmdb.open(norm_index(tmp_path, request.param) + ".lmdb", readonly=True, lock=False)
    with env.begin(buffers=True) as txn:
        yield txn
    env.close()


@pytest.mark.unit
class TestLongS:
    """A word, quoted or not, or a pattern, typed with a long s is looked up with an s, as loads index it, and as it
    is, as databases loaded before have it."""

    def test_quoted(self, norm_words):
        with norm_words.begin(buffers=True) as txn:
            assert _expand_positive("QUOTE", '"ſont"', txn, True, True) == ["ſont", "sont"]
            assert _expand_positive("QUOTE", '"sont"', txn, True, True) == ["sont"]

    def test_without_ascii_conversion(self, norm_words):
        with norm_words.begin(buffers=True) as txn:
            assert _expand_positive("TERM", "chriſtiens", txn, False, True) == ["chriſtiens", "christiens"]

    @pytest.mark.parametrize(
        "long_s_txn, forms",
        [(LOADED_WITH_S, ["son", "sont"]), (LOADED_BEFORE, ["ſon", "ſont", "son", "sont"])],
        indirect=["long_s_txn"],
    )
    def test_quoted_pattern(self, long_s_txn, forms):
        """Quoted patterns are matched against the forms as they are: ſ in the pattern matches the s of loads too"""
        assert _expand_positive("QUOTE", '"ſon.*"', long_s_txn, True, True) == forms

    @pytest.mark.parametrize("long_s_txn", [LOADED_BEFORE], indirect=True)
    def test_excluded(self, long_s_txn):
        assert _expand_exclude("QUOTE", '"ſon.*"', long_s_txn, True, True) == {"ſon", "ſont", "son", "sont"}
        assert _expand_exclude("TERM", "ſont", long_s_txn, False, True) == {"ſont", "sont"}

    @pytest.mark.parametrize("long_s_txn", [LOADED_WITH_S], indirect=True)
    def test_lemmas_as_they_are(self, long_s_txn):
        """The parser leaves attributes, lemmas among them, as the source has them"""
        assert _expand_positive("LEMMA", "lemma:ſont", long_s_txn, True, True) == ["lemma:ſont"]

    def test_autocomplete(self, tmp_path):
        frequency_file = norm_index(tmp_path, LOADED_WITH_S)
        assert expand_autocomplete("TERM", "ſon", frequency_file, str(tmp_path), False, True) == ["son", "sont"]
        assert expand_autocomplete("QUOTE", '"ſon"', frequency_file, str(tmp_path), True, True) == ["son", "sont"]


# norm_word.lmdb of a database loaded with flatten_ligatures: its words have their ligatures as letters
LOADED_FLATTENED = {"caesar": ["caesar"], "coeur": ["coeur"], "coeurs": ["coeurs"], "cour": ["cour"]}


@pytest.mark.unit
class TestLigatures:
    """With the flatten_ligatures of a database loaded so, a word, quoted or not, a pattern, a lemma or a word with its
    properties typed with a ligature is looked up with its letters, as the index has them. Without it (databases
    loaded before), as it is typed."""

    @pytest.mark.parametrize("long_s_txn", [LOADED_FLATTENED], indirect=True)
    def test_quoted(self, long_s_txn):
        assert _expand_positive("QUOTE", '"cœur"', long_s_txn, True, True, flatten_ligatures=True) == ["coeur"]
        assert _expand_positive("QUOTE", '"Cæsar', long_s_txn, True, True, flatten_ligatures=True) == ["Caesar"]
        assert _expand_positive("QUOTE", '"cœur"', long_s_txn, True, True) == ["cœur"]

    @pytest.mark.parametrize("long_s_txn", [LOADED_FLATTENED], indirect=True)
    def test_quoted_pattern(self, long_s_txn):
        """A ligature in a bracket expression, or before a quantifier, stands for its letters together"""
        expanded = _expand_positive("QUOTE", '"c[œo]urs?"', long_s_txn, True, True, flatten_ligatures=True)
        assert expanded == ["coeur", "coeurs", "cour"]
        assert _expand_positive("QUOTE", '"cœ?urs"', long_s_txn, True, True, flatten_ligatures=True) == ["coeurs"]

    def test_without_ascii_conversion(self, norm_words):
        with norm_words.begin(buffers=True) as txn:
            assert _expand_positive("TERM", "cœur", txn, False, True, flatten_ligatures=True) == ["coeur"]
            assert _expand_positive("TERM", "ſœur", txn, False, True, flatten_ligatures=True) == ["ſoeur", "soeur"]
            assert _expand_positive("TERM", "cœur", txn, False, True) == ["cœur"]

    def test_lemmas_and_properties(self, norm_words):
        """Lemmas and the other properties of words have their ligatures as letters too"""
        with norm_words.begin(buffers=True) as txn:
            for kind, token, key in [
                ("LEMMA", "lemma:cœur", "lemma:coeur"),
                ("LEMMA_ATTR", "lemma:cœur:pos:NOUN", "lemma:coeur:pos:NOUN"),
                ("ATTR", "cœurs:lemma:cœur", "coeurs:lemma:coeur"),
            ]:
                assert _expand_positive(kind, token, txn, True, True, flatten_ligatures=True) == [key]
                assert _expand_positive(kind, token, txn, True, True) == [token]

    @pytest.mark.parametrize("long_s_txn", [LOADED_FLATTENED], indirect=True)
    def test_excluded(self, long_s_txn):
        assert _expand_exclude("QUOTE", '"cœur.*"', long_s_txn, True, True, flatten_ligatures=True) == {
            "coeur",
            "coeurs",
        }
        assert _expand_exclude("LEMMA", "lemma:cœur", long_s_txn, True, True, flatten_ligatures=True) == {"lemma:coeur"}

    def test_query(self, tmp_path):
        """The search's terms file has the forms of the terms with their ligatures as letters"""
        import io

        frequency_file = norm_index(tmp_path, LOADED_FLATTENED)
        split = split_terms(group_terms(parse_query('"cœur" NOT "cœurs" lemma:cœur')))
        terms = io.StringIO()
        term_expansion.expand_query_not(split, frequency_file, terms, True, True, flatten_ligatures=True)
        assert terms.getvalue() == "coeur\n\nlemma:coeur\n"

    def test_autocomplete(self, tmp_path):
        import lmdb

        frequency_file = norm_index(tmp_path, LOADED_FLATTENED)
        (tmp_path / "frequencies").mkdir()
        env = lmdb.open(str(tmp_path / "frequencies" / "word_forms.lmdb"), map_size=1 << 20)
        with env.begin(write=True) as txn:
            for key in ("lemma:coeur", "lemma:cour"):
                txn.put(key.encode(), b"")
        env.close()

        def suggest(kind, token, flatten_ligatures=True):
            return expand_autocomplete(
                kind, token, frequency_file, str(tmp_path), False, True, flatten_ligatures=flatten_ligatures
            )

        assert suggest("TERM", "cœ") == ["coeur", "coeurs"]
        assert suggest("QUOTE", '"cœ') == ["coeur", "coeurs"]
        assert suggest("LEMMA", "lemma:cœ") == ["lemma:coeur"]
        assert suggest("LEMMA", "lemma:cœ", flatten_ligatures=False) == []


@pytest.mark.unit
class TestExpansionCap:
    """A regex with no literal start expands to REGEX_EXPANSION_CAP forms at most, and says when it left some out:
    the results summary tells the user (.*ez found 946,874 hits of 1,430,547, silently)."""

    FORMS = 8  # those of "et.*" in norm_words: état etat ètat états été ete étés êtes

    def test_all_forms(self, norm_words):
        with norm_words.begin(buffers=True) as txn:
            forms = _lmdb_expand_term(txn, b"", "et.*", max_results=self.FORMS)
        assert len(forms) == self.FORMS and not forms.cut

    def test_cut(self, norm_words):
        with norm_words.begin(buffers=True) as txn:
            forms = _lmdb_expand_term(txn, b"", "et.*", max_results=self.FORMS - 1)
        assert len(forms) == self.FORMS - 1 and forms.cut

    @pytest.fixture
    def frequency_file(self, tmp_path):
        """A normalized_word_frequencies.lmdb, closed for cut_terms to open it."""
        import lmdb

        env = lmdb.open(str(tmp_path / "normalized_word_frequencies.lmdb"), map_size=1 << 20)
        with env.begin(write=True) as txn:
            for key, forms in {"amour": ["amour"], "etat": ["état", "etat"], "ete": ["été"], "etes": ["étés"]}.items():
                txn.put(key.encode(), "\x00".join(forms).encode())
        env.close()
        return str(tmp_path / "normalized_word_frequencies")

    @pytest.mark.parametrize(
        "query, cut",
        [
            (".*", [(".*", False)]),
            ("amour NOT .*e.*", [(".*e.*", True)]),
            ('".*t.*"', [('".*t.*"', False)]),
            ("et.*", []),  # a literal start: no cap
            (".*s", []),  # under the cap
            ("amour", []),
        ],
    )
    def test_cut_terms(self, frequency_file, monkeypatch, query, cut):
        monkeypatch.setattr(term_expansion, "REGEX_EXPANSION_CAP", 2)
        split = split_terms(group_terms(parse_query(query)))
        assert cut_terms(split, frequency_file, True, True) == cut

    def test_cut_terms_without_ascii_conversion(self, frequency_file, monkeypatch):
        monkeypatch.setattr(term_expansion, "REGEX_EXPANSION_CAP", 2)
        split = split_terms(group_terms(parse_query("amour NOT .*t.*")))
        assert cut_terms(split, frequency_file, False, True) == [(".*t.*", True)]


# norm_word.lmdb of databases loaded without ascii_conversion: core loads lowercase its keys, others keep the forms
LOWERCASED = {"sum": ["sum"], "sunt": ["sunt", "Sunt"], "λόγος": ["λόγος", "Λόγος"], "λόγου": ["λόγου"]}
AS_THEY_ARE = {"Sunt": ["Sunt"], "sum": ["sum"], "sunt": ["sunt"], "Λόγος": ["Λόγος"], "λόγος": ["λόγος"], "λόγου": ["λόγου"]}


@pytest.fixture
def norm_txn(tmp_path, request):
    import lmdb

    env = lmdb.open(norm_index(tmp_path, request.param) + ".lmdb", readonly=True, lock=False)
    with env.begin(buffers=True) as txn:
        yield txn
    env.close()


@pytest.mark.unit
class TestWithoutAsciiConversion:
    """Without ascii_conversion, words are matched as they are, accents and case included, regexes too, quoted or not
    (sun.* found nothing, nor "λόγ.*", whose scan started from log)."""

    @pytest.mark.parametrize("norm_txn", [LOWERCASED, AS_THEY_ARE], indirect=True)
    @pytest.mark.parametrize("lowercase", [True, False])
    @pytest.mark.parametrize(
        "token, forms",
        [
            ("su.*", ["sum", "sunt"]),
            ("Su.*", ["Sunt"]),
            ('"su.*"', ["sum", "sunt"]),
            ("λόγ.*", ["λόγος", "λόγου"]),
            ('"Λόγ.*"', ["Λόγος"]),
            ("sunt", ["sunt"]),
        ],
    )
    def test_forms(self, norm_txn, lowercase, token, forms):
        kind = "QUOTE" if token.startswith('"') else "TERM"
        assert sorted(_expand_positive(kind, token, norm_txn, False, lowercase)) == sorted(forms)
        assert _expand_exclude(kind, token, norm_txn, False, lowercase) == set(forms)


@pytest.mark.unit
class TestWordGroups:
    """Tests for reading the word groups of a .terms file."""

    @pytest.mark.parametrize(
        "content, groups",
        [
            ("a\nb\n", [["a", "b"]]),
            ("a\n\nb\n", [["a"], ["b"]]),
            ("a\n\n\nc\n", [["a"], [], ["c"]]),
            ("\nb\n", [[], ["b"]]),
            ("a\n\n", [["a"], []]),
            ("", [[]]),
        ],
    )
    def test_groups(self, tmp_path, content, groups):
        """Groups that expand to no word are kept, so that the search sees as many as the query has."""
        terms_file = tmp_path / "hitlist.terms"
        terms_file.write_text(content, encoding="utf8")
        assert get_word_groups(str(terms_file)) == groups


@pytest.mark.unit
class TestHitWidth:
    """Tests for the number of words per hit, which readers of a hitlist take its width from."""

    def test_single_term_hits_have_one_word(self):
        split = [(("QUOTE", '"liberté"'),), (("QUOTE", '"amis"'),)]
        assert words_per_hit("single_term", split) == 1
        assert words_per_hit("phrase_ordered", split) == 2

    @pytest.mark.parametrize(
        "q, method",
        [
            ("hamlet", "single_term"),
            ("hamlet | macbeth", "single_term"),
            ("a.* NOT abalone", "single_term"),
            ("my lord", "phrase_unordered"),
            ('"my lord"', "phrase_unordered"),
            ('"républicain""vertu"', "phrase_unordered"),
        ],
    )
    def test_resolve_method_counts_groups(self, q, method):
        """single_term is for queries of one group, whatever their whitespace."""
        assert resolve_method(q, "proxy", "0", "no")[0] == method


@pytest.fixture
def autocomplete_db(tmp_path, monkeypatch):
    """A database's frequency files and hits, the loader's way: words by number of hits, the same number of them from
    the last word ("lit" before "libre"); lemmas the same, from the first lemma ("lemma:libre" before "lemma:lier").
    "la" has its hits in an overflow file. Its tables keep 2 suggestions a prefix, built by build_tables()."""
    import hashlib

    import lmdb

    monkeypatch.setattr(term_expansion, "AUTOCOMPLETE_SUGGESTIONS", 2)
    data = tmp_path / "data"
    frequencies = data / "frequencies"
    frequencies.mkdir(parents=True)
    words = [
        ("le", "le", 50),
        ("la", "la", 40),
        ("le", "lé", 30),
        ("les", "les", 30),
        ("lit", "lit", 5),
        ("libre", "libre", 5),
        ("lac", "lac", 2),
    ]  # (normalized, form, hits)
    lemmas = [("lemma:le", 60), ("lemma:libre", 5), ("lemma:lier", 5), ("lemma:lys", 1)]
    (frequencies / "normalized_word_frequencies").write_text("".join(f"{n}\t{f}\n" for n, f, _ in words), "utf-8")
    (frequencies / "lemmas").write_text("".join(f"{lemma}\n" for lemma, _ in lemmas), "utf-8")

    def write_lmdb(path, items):
        env = lmdb.open(str(path), map_size=1 << 24)
        with env.begin(write=True) as txn:
            for key, value in items:
                txn.put(key.encode("utf-8"), value)
        env.close()

    norm = {}
    for n, f, _ in words:
        norm.setdefault(n, []).append(f)
    write_lmdb(
        frequencies / "normalized_word_frequencies.lmdb", [(n, "\x00".join(f).encode()) for n, f in norm.items()]
    )

    def value(n):  # (the index's: its number of hits first, see runtime/hits.py)
        return n.to_bytes(8, "little") + b"\x00" * 16 * n

    hits = [(f, value(h)) for _, f, h in words if f != "la"] + [(k, value(h)) for k, h in lemmas]
    write_lmdb(data / "hits.lmdb", hits)
    (data / "overflow_hits").mkdir()
    (data / "overflow_hits" / f"{hashlib.sha256(b'la').hexdigest()}.bin").write_bytes(value(40))
    forms = [lemma for lemma, _ in lemmas] + ["lemma:libre:pos:ADJ", "lemma:lier:pos:VERB"]
    write_lmdb(frequencies / "word_forms.lmdb", [(key, b"") for key in forms])

    def suggest(kind, token, max_results=10):
        return term_expansion.expand_autocomplete(
            kind, token, str(frequencies / "normalized_word_frequencies"), str(data), True, True, max_results, {"la"}
        )

    def build_tables():
        return term_expansion.build_autocomplete_tables(str(data))

    def table(name):
        env = lmdb.open(str(frequencies / name), readonly=True, lock=False)
        with env.begin() as txn:
            content = {bytes(k).decode(): bytes(v).decode().split("\x00") for k, v in txn.cursor()}
        env.close()
        return content

    return suggest, build_tables, table, frequencies


@pytest.mark.unit
class TestAutocompleteOrder:
    """Autocomplete suggests the most frequent words and lemmas first, as the frequency files order them: from tables
    built at load time for the prefixes more start with than it suggests, ordering the few of any other prefix."""

    def test_tables(self, autocomplete_db):
        _, build_tables, table, _ = autocomplete_db
        assert build_tables() == 4
        assert table("autocomplete_words.lmdb") == {"l": ["le", "la"], "le": ["le", "lé"]}
        # from "lemma:" on, what a LEMMA term is: "lemma:" alone suggests the most frequent lemmas
        assert table("autocomplete_lemmas.lmdb") == {
            "lemma:": ["lemma:le", "lemma:libre"],
            "lemma:l": ["lemma:le", "lemma:libre"],
        }

    def test_from_the_table(self, autocomplete_db):
        suggest, build_tables, _, _ = autocomplete_db
        build_tables()
        assert suggest("TERM", "l") == ["le", "la"]
        assert suggest("TERM", "Lé") == ["le", "lé"]  # normalized, as the words are
        assert suggest("QUOTE", '"le') == ["le", "lé"]
        assert suggest("TERM", "l", max_results=1) == ["le"]
        assert suggest("LEMMA", "lemma:l") == ["lemma:le", "lemma:libre"]

    def test_few_ordered(self, autocomplete_db):
        """A prefix the table keeps nothing for has few enough words to order them: by hits, overflow ones too, the
        same number of them from the last word, as in the frequency file."""
        suggest, build_tables, _, _ = autocomplete_db
        build_tables()
        assert suggest("TERM", "li") == ["lit", "libre"]
        assert suggest("TERM", "la") == ["la", "lac"]  # "la" in its overflow file
        assert suggest("TERM", "x") == []

    def test_few_lemmas_ordered(self, autocomplete_db):
        """The lemmas only, not their attributes, the same number of hits from the first lemma, as in the lemmas file"""
        suggest, build_tables, _, _ = autocomplete_db
        build_tables()
        assert suggest("LEMMA", "lemma:li") == ["lemma:libre", "lemma:lier"]

    def test_regex(self, autocomplete_db):
        suggest, build_tables, _, _ = autocomplete_db
        build_tables()
        assert suggest("TERM", "l.*", max_results=4) == ["le", "la", "lé", "les"]
        assert suggest("LEMMA", "lemma:li.*") == ["lemma:libre", "lemma:lier"]

    def test_without_tables(self, autocomplete_db):
        """A database loaded before the tables suggests as before: the first words in alphabetical order."""
        suggest, _, _, _ = autocomplete_db
        assert suggest("TERM", "l", max_results=3) == ["la", "lac", "le"]
        assert suggest("LEMMA", "lemma:li") == [
            "lemma:libre",
            "lemma:libre:pos:ADJ",
            "lemma:lier",
            "lemma:lier:pos:VERB",
        ]

    def test_rebuilt(self, autocomplete_db):
        """Built again, as for a database loaded before them, a table is replaced whole."""
        _, build_tables, table, frequencies = autocomplete_db
        build_tables()
        (frequencies / "normalized_word_frequencies").write_text("la\tla\nle\tle\nles\tles\n", "utf-8")
        build_tables()
        assert table("autocomplete_words.lmdb") == {"l": ["la", "le"]}
        assert sorted(p.name for p in frequencies.iterdir() if "autocomplete" in p.name) == [
            "autocomplete_lemmas.lmdb",
            "autocomplete_words.lmdb",
        ]

    def test_prefixes_of_whole_characters(self, tmp_path, monkeypatch):
        """Prefixes are of bytes, but only those of whole characters can be asked for."""
        monkeypatch.setattr(term_expansion, "AUTOCOMPLETE_SUGGESTIONS", 2)
        entries = [(word.encode(), word.encode()) for word in ("étape", "étoile", "été")]
        path = str(tmp_path / "table.lmdb")
        assert term_expansion._write_prefix_table(iter(entries), path, 1) == 2  # "é" and "ét", not half an "é"


@pytest.mark.unit
def test_regex_of_words_with_a_property(tmp_path):
    """A regex of words with a property (.*:pos:NOUN) finds the word "lemma" (lemma:pos:NOUN), not the lemmas' keys
    (lemma:love:pos:NOUN); a word its group excludes leaves out its forms with properties; the forms each group
    excludes are returned, and excluded_forms finds them as well"""
    import io

    import lmdb
    import numpy as np

    data = tmp_path / "data"
    (data / "frequencies").mkdir(parents=True)
    (data / "collocations").mkdir()
    np.save(data / "collocations" / "attr_pos_ids.npy", np.zeros(1, dtype=np.uint32))
    tables = {
        "normalized_word_frequencies.lmdb": {"love": b"love", "hate": b"hate", "lemma": b"lemma"},
        "word_forms.lmdb": {
            key: b""
            for key in ("hate:pos:NOUN", "lemma:love", "lemma:love:pos:NOUN", "lemma:pos:NOUN", "love:pos:NOUN")
        },
    }
    for name, values in tables.items():
        env = lmdb.open(str(data / "frequencies" / name), map_size=1 << 20)
        with env.begin(write=True) as txn:
            for key, value in values.items():
                txn.put(key.encode(), value)
        env.close()
    frequency_file = str(data / "frequencies" / "normalized_word_frequencies")
    for query, terms, excluded in (
        (".*:pos:NOUN", "hate:pos:NOUN\nlemma:pos:NOUN\nlove:pos:NOUN\n", [set()]),
        (".*:pos:NOUN NOT love", "hate:pos:NOUN\nlemma:pos:NOUN\n", [{"love"}]),
        (".*:pos:NOUN NOT love:pos:NOUN", "hate:pos:NOUN\nlemma:pos:NOUN\n", [{"love:pos:NOUN"}]),
        ("love .*:pos:NOUN NOT hate", "love\n\nlemma:pos:NOUN\nlove:pos:NOUN\n", [set(), {"hate"}]),
    ):
        split = split_terms(group_terms(parse_query(query)))
        out = io.StringIO()
        assert term_expansion.expand_query_not(split, frequency_file, out, True, True) == excluded, query
        assert out.getvalue() == terms, query
        assert term_expansion.excluded_forms(split, frequency_file, True, True) == excluded, query


@pytest.mark.unit
def test_words_with_properties_in_each_spelling(tmp_path):
    """A word with properties (maison:pos:NOUN) is each form its word expands to (maiſon, maîson) that the index has
    with them (in its LMDB, or as an overflow file), a regex of it too, besides those word_forms.lmdb has; quoted, an
    exact form; with none, as it is"""
    import io

    import lmdb
    import numpy as np

    from philologic.runtime.hits import OVERFLOW_DIR, overflow_name

    data = tmp_path / "data"
    (data / "frequencies").mkdir(parents=True)
    (data / "collocations").mkdir()
    for name in ("pos", "tag"):
        np.save(data / "collocations" / f"attr_{name}_ids.npy", np.zeros(1, dtype=np.uint32))
    stored = ("maison:pos:NOUN", "maiſon:pos:NOUN", "maîson:pos:VERB", "maison:tag:NC", "chât:pos:NOUN")
    tables = {
        "frequencies/normalized_word_frequencies.lmdb": {
            "maison": "maison\x00maiſon\x00maîson",
            "chat": "chat\x00chât",
        },
        "frequencies/word_forms.lmdb": {key: "" for key in stored + ("chat:pos:NOUN",)},
        "hits.lmdb": {key: "1" for key in stored},
    }
    (data / OVERFLOW_DIR).mkdir()
    (data / OVERFLOW_DIR / overflow_name("chat:pos:NOUN")).write_bytes(b"1")  # (a key of many hits)
    for name, values in tables.items():
        env = lmdb.open(str(data / name), map_size=1 << 20)
        with env.begin(write=True) as txn:
            for key, value in values.items():
                txn.put(key.encode(), value.encode())
        env.close()
    frequency_file = str(data / "frequencies" / "normalized_word_frequencies")
    for query, terms, excluded in (
        ("maison:pos:NOUN", "maison:pos:NOUN\nmaiſon:pos:NOUN\n", [set()]),
        ("Maison:pos:NOUN", "maison:pos:NOUN\nmaiſon:pos:NOUN\n", [set()]),
        ('"maison:pos:NOUN"', "maison:pos:NOUN\n", [set()]),
        ("maison:pos:NOUN:tag:NC", "maison:pos:NOUN:tag:NC\n", [set()]),
        ("mais.*:pos:NOUN", "maison:pos:NOUN\nmaiſon:pos:NOUN\n", [set()]),
        ("chat NOT maison:pos:NOUN", "chat\nchât\n", [{"maison:pos:NOUN", "maiſon:pos:NOUN"}]),
        ("chat:pos:NOUN", "chat:pos:NOUN\nchât:pos:NOUN\n", [set()]),
        ("maison:pos:ADJ", "maison:pos:ADJ\n", [set()]),
    ):
        split = split_terms(group_terms(parse_query(query)))
        out = io.StringIO()
        assert term_expansion.expand_query_not(split, frequency_file, out, True, True) == excluded, query
        assert out.getvalue() == terms, query
        assert term_expansion.excluded_forms(split, frequency_file, True, True) == excluded, query
