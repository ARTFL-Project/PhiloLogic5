"""Unit tests for QuerySyntax parsing."""

import sys
from pathlib import Path

import lmdb
import pytest

# Add PhiloLogic to path
REPO_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from philologic.runtime.exceptions import BadRequest
from philologic.runtime.Query import (
    MAX_DISTANCE,
    check_method,
    check_parentheses,
    check_phrases,
    phrase_lengths,
    query_parse,
    resolve_method,
    split_terms,
)
from philologic.runtime.QuerySyntax import parse_query, group_terms, parse_date_query, quoted_text
from philologic.runtime.term_expansion import build_unaccented_words


@pytest.mark.unit
class TestParseQuery:
    """Tests for parse_query function."""

    def test_single_term(self):
        """Test parsing a single search term."""
        result = parse_query("hamlet")
        assert len(result) == 1
        assert result[0] == ("TERM", "hamlet")

    def test_multiple_terms(self):
        """Test parsing multiple search terms."""
        result = parse_query("to be")
        assert len(result) == 2
        assert result[0] == ("TERM", "to")
        assert result[1] == ("TERM", "be")

    def test_quoted_phrase(self):
        """Test parsing a quoted phrase."""
        result = parse_query('"to be or not to be"')
        assert len(result) == 1
        assert result[0][0] == "QUOTE"
        assert "to be or not to be" in result[0][1]

    def test_or_operator(self):
        """Test parsing OR operator."""
        result = parse_query("hamlet | macbeth")
        assert len(result) == 3
        assert result[0] == ("TERM", "hamlet")
        assert result[1] == ("OR", "|")
        assert result[2] == ("TERM", "macbeth")

    def test_not_operator(self):
        """Test parsing NOT operator."""
        result = parse_query("hamlet NOT ghost")
        assert len(result) == 3
        assert result[0] == ("TERM", "hamlet")
        assert result[1] == ("NOT", "NOT")
        assert result[2] == ("TERM", "ghost")

    def test_range_query(self):
        """Test parsing range query."""
        result = parse_query("1800-1850")
        assert len(result) == 1
        assert result[0][0] == "RANGE"
        assert result[0][1] == "1800-1850"

    def test_lemma_query(self):
        """Test parsing lemma search."""
        result = parse_query("lemma:be")
        assert len(result) == 1
        assert result[0][0] == "LEMMA"
        assert result[0][1] == "lemma:be"

    def test_attr_query(self):
        """Test parsing attribute search."""
        result = parse_query("pos:NOUN")
        assert len(result) == 1
        assert result[0][0] == "ATTR"
        assert result[0][1] == "pos:NOUN"

    def test_lemma_attr_query(self):
        """Test parsing combined lemma and attribute search."""
        result = parse_query("lemma:be:pos")
        assert len(result) == 1
        assert result[0][0] == "LEMMA_ATTR"

    @pytest.mark.parametrize(
        "query, kind",
        [
            ("lemma:peut-être", "LEMMA"),
            ("lemma:aujourd'hui", "LEMMA"),
            ("lemma:peut-être:pos:ADV", "LEMMA_ATTR"),
            ("être:pos:PRON-PER", "ATTR"),
            ("peut-être:pos:ADV", "ATTR"),
        ],
    )
    def test_lemmas_and_attributes_with_hyphens(self, query, kind):
        """Lemmas and attributes, and the words of attributes, are whole with their hyphens and apostrophes, as the
        index has them"""
        assert parse_query(query) == [(kind, query)]

    def test_null_query(self):
        """Test parsing NULL value."""
        result = parse_query("NULL")
        assert len(result) == 1
        assert result[0] == ("NULL", "NULL")

    def test_complex_query(self):
        """Test parsing a complex query with multiple operators."""
        result = parse_query('"my lord" | hamlet NOT ghost')
        assert any(item[0] == "QUOTE" for item in result)
        assert any(item[0] == "OR" for item in result)
        assert any(item[0] == "NOT" for item in result)


@pytest.mark.unit
class TestGroupTerms:
    """Tests for group_terms function."""

    def test_group_single_term(self):
        """Test grouping a single term."""
        parsed = parse_query("hamlet")
        grouped = group_terms(parsed)
        assert len(grouped) == 1
        assert grouped[0] == [("TERM", "hamlet")]

    def test_group_or_terms(self):
        """Test grouping OR terms together."""
        parsed = parse_query("hamlet | macbeth")
        grouped = group_terms(parsed)
        # OR terms should be grouped together
        assert len(grouped) >= 1

    def test_group_not_terms(self):
        """Test grouping NOT terms."""
        parsed = parse_query("hamlet NOT ghost")
        grouped = group_terms(parsed)
        # NOT should be grouped with preceding term
        assert len(grouped) >= 1

    def test_group_multiple_independent_terms(self):
        """Test grouping multiple independent terms."""
        parsed = parse_query("love death")
        grouped = group_terms(parsed)
        # Two independent terms create separate groups
        assert len(grouped) == 2

    def test_group_empty_filtered(self):
        """Test that empty groups are filtered out."""
        parsed = parse_query("hamlet")
        grouped = group_terms(parsed)
        assert all(g != [] for g in grouped)


@pytest.mark.unit
class TestParseDateQuery:
    """Tests for parse_date_query function."""

    def test_year_query(self):
        """Test parsing a single year."""
        result = parse_date_query("1847")
        assert len(result) == 1
        # Year is expanded to a range
        assert result[0][0] == "DATE_RANGE"
        assert "1847-01-01" in result[0][1]
        assert "1847-12-31" in result[0][1]

    def test_year_month_query(self):
        """Test parsing year-month format."""
        result = parse_date_query("1847-06")
        assert len(result) == 1
        assert result[0][0] == "DATE_RANGE"

    def test_date_range_query(self):
        """Test parsing date range."""
        result = parse_date_query("1800<=>1850")
        assert len(result) == 1
        assert result[0][0] == "DATE_RANGE"
        assert "1800" in result[0][1]
        assert "1850" in result[0][1]

    def test_date_or_query(self):
        """Both years: the dates before the last were dropped."""
        assert parse_date_query("1800 | 1850") == [
            ("DATE_RANGE", "1800-01-01<=>1800-12-31"),
            ("OR", "|"),
            ("DATE_RANGE", "1850-01-01<=>1850-12-31"),
        ]


@pytest.mark.unit
class TestQueryEdgeCases:
    """Tests for edge cases in query parsing."""

    def test_empty_query(self):
        """Test parsing empty query."""
        result = parse_query("")
        assert result == []

    def test_whitespace_only(self):
        """Test parsing whitespace-only query."""
        result = parse_query("   ")
        assert result == []

    def test_special_characters(self):
        """Test handling of special characters."""
        # Ampersand should be handled
        result = parse_query("rock & roll")
        assert len(result) >= 2

    def test_unclosed_quote(self):
        """Test handling of unclosed quote."""
        result = parse_query('"to be')
        # Should still parse, treating unclosed quote as partial
        assert len(result) >= 1

    def test_unicode_term(self):
        """Test parsing unicode search term."""
        result = parse_query("café")
        assert len(result) == 1
        assert result[0] == ("TERM", "café")


@pytest.mark.unit
class TestCustomQueryPatterns:
    """Tests for custom query_patterns parameter."""

    def test_default_patterns_when_none(self):
        """Test that None query_patterns uses built-in defaults."""
        result = parse_query("hamlet", query_patterns=None)
        assert result == [("TERM", "hamlet")]

    def test_custom_patterns(self):
        """Test that custom patterns override defaults."""
        # Custom patterns that only recognize TERM (no RANGE, QUOTE, etc.)
        custom_patterns = [
            ("TERM", r'[^\s]+'),
        ]
        result = parse_query("1800-1850", query_patterns=custom_patterns)
        # With default patterns this would be RANGE, but custom treats it as TERM
        assert len(result) == 1
        assert result[0] == ("TERM", "1800-1850")

    def test_custom_patterns_new_token_type(self):
        """Test that custom patterns can introduce new token types."""
        custom_patterns = [
            ("WILDCARD", r'\*'),
            ("TERM", r'[^\s*]+'),
        ]
        result = parse_query("test*word", query_patterns=custom_patterns)
        assert ("WILDCARD", "*") in result
        assert ("TERM", "test") in result
        assert ("TERM", "word") in result


@pytest.mark.unit
class TestPhraseLengths:
    """The number of groups each term of a query is split into: more than one for a quoted phrase."""

    @pytest.mark.parametrize("q, lengths", [
        ("hamlet", [1]),
        ("to be", [1, 1]),
        ('"to be"', [2]),
        ('"to be or not" question', [4, 1]),
        ('"to be" | "not"', [1]),
        ('"to"', [1]),
        ("lemma:be \"or not\"", [1, 2]),
        ('"to  be"', [2]),
        ('"to be', [2]),
    ])
    def test_phrase_lengths(self, q, lengths):
        grouped = group_terms(parse_query(q))
        assert phrase_lengths(grouped) == lengths
        assert sum(lengths) == len(split_terms(grouped))


@pytest.mark.unit
class TestPhrasesAlone:
    """A quoted phrase is searched as the words of several groups, so it can only be a group of its own."""

    @pytest.mark.parametrize(
        "query",
        ['"la liberté" | "le roi"', '"la liberté" | roi de', 'roi NOT "le roi"', 'chine | "Empire du milieu" | pékin',
         '"sangue di drago" | "sangue di dragone"'],
    )
    def test_refused(self, query):
        with pytest.raises(BadRequest, match="quoted phrase"):
            check_phrases(group_terms(parse_query(query)))

    @pytest.mark.parametrize(
        "query", ['"la liberté"', '"la liberté" roi', "roi | reine", '"roi" | "reine"', 'roi NOT "rois"', '"la liberté', "roi"],
    )
    def test_allowed(self, query):
        check_phrases(group_terms(parse_query(query)))


@pytest.mark.unit
class TestCheckParentheses:
    """| splits terms first, so parentheses meant to group became parts of terms that silently matched nothing: such
    queries are refused, while a regex group within a term still searches."""

    @pytest.mark.parametrize(
        "query",
        [
            "(amour|haine)",
            "libert(é|e)s?",
            "([Cc]h[Iiï]ne | Canton) NOT machine",  # a 2025 query
            "( amour | haine )",
            "(Judi. XVI)",  # pasted text, 2025
            "lemma:(être|avoir)",
            "x)y(",
        ],
    )
    def test_refused(self, query):
        with pytest.raises(BadRequest, match="unmatched parenthesis"):
            check_parentheses(group_terms(parse_query(query)))

    @pytest.mark.parametrize(
        "query", ["(re)?faire", "amour (haine)", '"(amour"', "[(]x", r"a\(b", "lord[", "amour | haine"],
    )
    def test_allowed(self, query):
        check_parentheses(group_terms(parse_query(query)))


@pytest.mark.unit
class TestQueryParserRules:
    """The database's query_parser_regex rules (frantext's, in part) rewrite search terms, but not regex bracket
    expressions. (Metadata values have their own grammar, in test_metadata_query.py.)"""

    config = type("Config", (), {"query_parser_regex": [(" OR ", " | "), ("'", " "), (",", ""), ("-", " ")]})()

    @pytest.mark.parametrize(
        "query, rewritten",
        [
            ("peut-être", "peut être"),
            ("aujourd'hui OR demain", "aujourd hui | demain"),
            ('"peut-être"', '"peut être"'),  # quoted words of a search are split as the index splits them
            ("[a-z]tat", "[a-z]tat"),
            ("[a-z]tat-ci", "[a-z]tat ci"),
            ("-".join(["x"] * 41), " ".join(["x"] * 41)),  # every hyphen: re.U was passed as re.sub's count (32)
        ],
    )
    def test_search_terms(self, query, rewritten):
        assert query_parse(query, self.config) == rewritten

    @pytest.mark.parametrize(
        "query, rewritten",
        [
            ("lemma:peut-être", "lemma:peut-être"),
            ("lemma:aujourd'hui OR lemma:demain", "lemma:aujourd'hui | lemma:demain"),
            ('"lemma:peut-être pas"', '"lemma:peut-être pas"'),
            ("lemma:peut-être:pos:ADV", "lemma:peut-être:pos:ADV"),
            ("lemma:être, avoir", "lemma:être avoir"),  # rules that don't split words apply
            ("lemma:[a-z]-ci", "lemma:[a-z]-ci"),
            ("peut-être:pos:ADV", "peut être:pos:ADV"),  # the word of a word's attributes is split, as words are
            ("dit: oui", "dit: oui"),
        ],
    )
    def test_lemmas_and_attributes(self, query, rewritten):
        """Lemmas and the attributes of words are kept whole, as the index has them: lemma:peut-être was lemma:peut"""
        assert query_parse(query, self.config) == rewritten


@pytest.mark.unit
class TestTypographicTwins:
    """With ascii_conversion, typographic apostrophes and hyphens are their ASCII twins (as the index's normalization
    makes them), so the database's rules for ' and - apply to them: aujourd’hui gave 0 in frantext. Without it, the
    index keeps forms as they are, so the query does too."""

    rules = [(" OR ", " | "), ("'", " "), (",", ""), ("-", " ")]

    def config(self, ascii_conversion, rules=None):
        return type("Config", (), {
            "query_parser_regex": self.rules if rules is None else rules,
            "db_locals": {"ascii_conversion": ascii_conversion},
        })()

    @pytest.mark.parametrize(
        "query, rewritten",
        [
            ("aujourd\u2019hui", "aujourd hui"),
            ("c\u2019est", "c est"),
            ("peut\u2010être", "peut être"),
            ("peut\u2013être", "peut être"),
            ("liberté\u2014égalité", "liberté égalité"),
            ('"aujourd\u2019hui"', '"aujourd hui"'),  # quoted words of a search are split as the index splits them
            ("[\u2019']", "[\u2019']"),  # a bracket expression: as typed
        ],
    )
    def test_twins(self, query, rewritten):
        assert query_parse(query, self.config(True)) == rewritten

    def test_rules_of_the_database(self):
        """A database that keeps ' in words keeps ’ as ': the index has made it one."""
        assert query_parse("aujourd\u2019hui", self.config(True, rules=[])) == "aujourd'hui"

    def test_lemmas_as_typed(self):
        """Lemmas keep the apostrophes of the text, as the tagger gives them"""
        query = "aujourd\u2019hui lemma:aujourd\u2019hui"
        assert query_parse(query, self.config(True)) == "aujourd hui lemma:aujourd\u2019hui"

    def test_without_ascii_conversion(self):
        assert query_parse("aujourd\u2019hui peut\u2013être", self.config(False)) == "aujourd\u2019hui peut\u2013être"


@pytest.mark.unit
class TestWordsTheIndexHasWhole:
    """A word the rules would split stays whole when the index has it whole, as an index whose words spaCy's tokenizer
    split has aujourd'hui and peut-être (but l and homme for l'homme)"""

    rules = [(" OR ", " | "), ("'", " "), (",", ""), ("-", " ")]

    def config(self, tmp_path, ascii_conversion, flatten_ligatures=False):
        index = "frequencies/normalized_word_frequencies.lmdb" if ascii_conversion else "hits.lmdb"
        (tmp_path / "data" / "frequencies").mkdir(parents=True)
        env = lmdb.open(str(tmp_path / "data" / index), map_size=1 << 20)
        with env.begin(write=True) as txn:
            for word in (
                "aujourd'hui", "peut-être" if not ascii_conversion else "peut-etre", "peut-estre", "l", "homme",
                "main-d'oeuvre",
            ):
                txn.put(word.encode("utf-8"), word.encode("utf-8"))
        env.close()
        return type("Config", (), {
            "query_parser_regex": self.rules,
            "db_path": str(tmp_path),
            "db_locals": {
                "ascii_conversion": ascii_conversion, "lowercase_index": True, "flatten_ligatures": flatten_ligatures
            },
        })()

    @pytest.mark.parametrize("ascii_conversion", [True, False])
    @pytest.mark.parametrize(
        "query, rewritten",
        [
            ("aujourd'hui", "aujourd'hui"),
            ("Aujourd'hui", "Aujourd'hui"),  # looked up as the index has its words, in lowercase
            ("peut-être", "peut-être"),
            ("peut-eſtre", "peut-eſtre"),  # looked up with an s, as loads index the long s
            ("l'homme", "l homme"),
            ("aujourd'hui OR demain", "aujourd'hui | demain"),
            ('"aujourd\'hui l\'homme"', '"aujourd\'hui l homme"'),
            ("[a-z]ujourd'hui", "[a-z]ujourd hui"),
            ("liberté, égalité", "liberté égalité"),
            ("peut-être:pos:ADV", "peut-être:pos:ADV"),
            ("lemma:peut-être l'homme", "lemma:peut-être l homme"),
        ],
    )
    def test_words_left_whole(self, tmp_path, ascii_conversion, query, rewritten):
        assert query_parse(query, self.config(tmp_path, ascii_conversion)) == rewritten

    def test_typographic_apostrophe(self, tmp_path):
        assert query_parse("aujourd\u2019hui", self.config(tmp_path, True)) == "aujourd'hui"

    def test_ligatures(self, tmp_path):
        """A word typed with a ligature is looked up with its letters, as a database loaded with flatten_ligatures
        has it (ascii_conversion looks it up so already)"""
        assert query_parse("main-d'œuvre", self.config(tmp_path, False, flatten_ligatures=True)) == "main-d'œuvre"
        assert query_parse("main-d'œuvre", self.config(tmp_path / "before", False)) == "main d œuvre"

    def greek_config(self, tmp_path, unaccented_words=True, transliteration=None):
        """A database with ascii_conversion that has ἧστο-δέ (esto-de in Latin letters), its unaccented words, and the
        transliteration of its db.locals"""
        config = self.config(tmp_path, True)
        data = tmp_path / "data"
        env = lmdb.open(str(data / "frequencies" / "normalized_word_frequencies.lmdb"), map_size=1 << 20)
        with env.begin(write=True) as txn:
            txn.put("esto-de".encode("utf-8"), "ἧστο-δέ".encode("utf-8"))
        env.close()
        if unaccented_words:
            build_unaccented_words(str(data))
        if transliteration:
            (data / "db.locals.py").write_text(f"transliteration = {transliteration!r}\n", encoding="utf8")
        return config

    def test_other_scripts(self, tmp_path):
        """A word in Greek letters is looked up by its letters, as searches look it up once the database has its
        unaccented words: εστω-δε is not ἧστο-δέ there, both esto-de in Latin letters"""
        config = self.greek_config(tmp_path / "after")
        assert query_parse("ἧστο-δέ", config) == "ἧστο-δέ"
        assert query_parse("ηστο-δε", config) == "ηστο-δε"
        assert query_parse("εστω-δε", config) == "εστω δε"
        assert query_parse("esto-de", config) == "esto-de"
        assert query_parse("εστω-δε", self.greek_config(tmp_path / "before", unaccented_words=False)) == "εστω-δε"

    def test_transliteration(self, tmp_path):
        """A word in Latin letters is looked up as the letters it spells too, and as the words in Latin letters it is"""
        beta_code = {"h": "η", "e": "ε", "s": "σ", "t": "τ", "o": "ο", "d": "δ", "w": "ω"}
        config = self.greek_config(tmp_path, transliteration=beta_code)
        assert query_parse("hsto-de", config) == "hsto-de"
        assert query_parse("estw-de", config) == "estw de"
        assert query_parse("esto-de", config) == "esto de"  # not a word in Latin letters, nor εστο-δε
        assert query_parse("aujourd'hui", config) == "aujourd'hui"

    def test_without_the_index(self, tmp_path):
        """A database without its index (as the tests' configs) splits words as the rules do"""
        config = type("Config", (), {"query_parser_regex": self.rules, "db_path": str(tmp_path / "none"),
                                     "db_locals": {"ascii_conversion": True, "lowercase_index": True,
                                                   "flatten_ligatures": False}})()
        assert query_parse("aujourd'hui", config) == "aujourd hui"


@pytest.mark.unit
class TestQuotedTerms:
    @pytest.mark.parametrize("token, text", [('"liberté"', "liberté"), ('"liberté', "liberté"), ('""', ""), ('"', "")])
    def test_quoted_text(self, token, text):
        """The closing quote may be missing: its last letter was dropped instead ("liberté searched libert)."""
        assert quoted_text(token) == text

    @pytest.mark.parametrize("query", ['"la liberté"', '"la  liberté"', '"la liberté'])
    def test_phrase_groups(self, query):
        assert split_terms(group_terms(parse_query(query))) == [(("QUOTE", '"la"'),), (("QUOTE", '"liberté"'),)]


@pytest.mark.unit
class TestSearchChecks:
    @pytest.mark.parametrize("query", ["NOT amour", "roi NOT reine", "a.* NOT abalone"])
    def test_not(self, query):
        grouped = group_terms(parse_query(query))
        if query.startswith("NOT"):
            with pytest.raises(BadRequest, match="NOT"):
                check_phrases(grouped)
        else:
            check_phrases(grouped)

    def test_methods(self):
        two_groups = split_terms(group_terms(parse_query("roi reine")))
        one_group = split_terms(group_terms(parse_query("roi")))
        with pytest.raises(BadRequest, match="Unknown search method"):
            check_method(two_groups, "cooc", "")
        with pytest.raises(BadRequest, match="negative"):
            check_method(two_groups, "proxy_unordered", "-3")
        check_method(one_group, "cooc", "-3")  # one group is searched by single_term whatever the method
        check_method(two_groups, "sentence_unordered", "6")
        check_method(two_groups, "", "")

    @pytest.mark.parametrize(
        "query, method, distance",
        [
            ("la liberté de conscience", "proxy_ordered", "1"),  # was quietly taken as 3
            ("la liberté de conscience", "proxy_unordered", "2"),  # found nothing
            ("liberté de conscience", "proxy_unordered", "1"),
            ("la liberté de conscience", "exact_cooc_ordered", "2"),
        ],
    )
    def test_distance_too_small(self, query, method, distance):
        """A distance is the span of a match, from its first word to its last: 4 words side by side span 3."""
        with pytest.raises(BadRequest, match="can't (fit within|span exactly)"):
            check_method(split_terms(group_terms(parse_query(query))), method, distance)

    @pytest.mark.parametrize(
        "query, method, distance",
        [
            ("la liberté de conscience", "proxy_ordered", "3"),
            ("la liberté de conscience", "proxy_unordered", ""),  # no distance: side by side
            ("la liberté de conscience", "phrase_unordered", "0"),
            ("liberté conscience", "proxy_unordered", "1"),
            ("la liberté de conscience", "sentence_unordered", "6"),
        ],
    )
    def test_distance_fits(self, query, method, distance):
        check_method(split_terms(group_terms(parse_query(query))), method, distance)

    @pytest.mark.parametrize(
        "query, method, distance, fits",
        [
            ('"la liberté" de conscience', "proxy_unordered", "2", True),  # a phrase is one term: 3 terms span 2
            ('"la liberté" de conscience', "proxy_unordered", "1", False),
            ('"la liberté de conscience"', "proxy_unordered", "1", True),  # one phrase: searched as the phrase
            ('"la liberté de conscience"', "exact_cooc_ordered", "5", True),
        ],
    )
    def test_distance_of_phrases(self, query, method, distance, fits):
        grouped = group_terms(parse_query(query))
        if fits:
            check_method(split_terms(grouped), method, distance, phrase_lengths(grouped))
        else:
            with pytest.raises(BadRequest, match=r"3 terms \(a quoted phrase is one\) can't fit within 1 word:"):
                check_method(split_terms(grouped), method, distance, phrase_lengths(grouped))

    def test_huge_distance(self):
        assert resolve_method("roi reine", "proxy", "99999999999999999999", "no") == ("proxy_unordered", str(MAX_DISTANCE))
