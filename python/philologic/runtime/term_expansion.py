#!/var/lib/philologic5/philologic_env/bin/python3
"""LMDB-based term expansion and autocomplete for PhiloLogic queries.

Handles all query-term expansion: normalized word lookups, regex pattern
scanning, LEMMA/ATTR expansion, NOT-term exclusion, and autocomplete.
"""

import heapq
import os
import shutil
import unicodedata
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from itertools import groupby

import lmdb
import regex as re
from unidecode import unidecode

from philologic.runtime.attribute_terms import attribute_term
from philologic.runtime.hits import INDEX, OVERFLOW_DIR, overflow_count, overflow_name, stored_count
from philologic.runtime.lmdb_env import lmdb_env
from philologic.runtime.QuerySyntax import quoted_text
from philologic.runtime.word_properties import LEMMA, split_properties, term_names, word_forms
from philologic.utils.ligatures import has_ligature, ligatures_as_letters

try:
    import icu
except ImportError:  # searches then look words up as _norm makes them only (see _norm_txn)
    icu = None


# Flat files (in frequencies/) that feed word_forms.lmdb
_FORMS_FLAT_FILES = ("lemmas", "word_attributes", "lemma_word_attributes")

# A regex with no literal start scans the whole word index: it expands to this many word forms at most
REGEX_EXPANSION_CAP = 10000

# The words of a database with ascii_conversion that have a letter of another script than Latin, by their letters
# without diacritics (see unaccented), in frequencies/
UNACCENTED_WORDS = "unaccented_words.lmdb"


class Forms(list):
    """The word forms a term expands to. cut is True when a cap left some out."""

    cut = False


def _norm(token: str, lowercase: bool = True) -> str:
    if lowercase:
        token = token.lower()
    return "".join(unidecode(token))


def _norm_key(token: str, lowercase: bool = True) -> bytes:
    return _norm(token, lowercase).encode("utf-8")


@lru_cache(maxsize=None)
def _is_diacritic(char: str) -> bool:
    """Whether char is a mark that Unicode's collation ignores when it compares words without their accents (at
    primary strength, that of ICU's root collation): accents, Greek breathings and iota subscript, Hebrew points, Arabic
    vowel marks, but not the vowel signs of Indic scripts or Thai, which are letters there"""
    if not unicodedata.category(char).startswith("M"):
        return False
    elements = _root_collator().createCollationElementIterator(char)
    while (order := elements.next()) != icu.CollationElementIterator.NULLORDER:
        if icu.CollationElementIterator.primaryOrder(order):
            return False
    return True


@lru_cache(maxsize=1)
def _root_collator():
    return icu.Collator.createInstance(icu.Locale.getRoot())


def _without_diacritics(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFD", text) if not _is_diacritic(char))


def unaccented(word: str, lowercase: bool = True) -> str:
    """word without its diacritics (see _is_diacritic), case-folded (ς as σ, ß as ss), or with lowercase False, its
    lower-case letters only, as unaccented_words.lmdb has words. Unlike those of _norm, its letters stay those of its
    script: ἧστο is ηστο, ἔστω εστω, where _norm makes both esto."""
    letters = _without_diacritics(word)
    if lowercase:
        letters = letters.casefold()
    else:
        letters = "".join(char.casefold() if char.islower() else char for char in letters)
    return unicodedata.normalize("NFC", _without_diacritics(letters))


_NON_LATIN_LETTER = re.compile(r"(?=\p{L})[^\p{Latin}\p{Common}\p{Inherited}]")


def _non_latin(token: str) -> bool:
    """Whether token has a letter of another script than Latin (Greek, Cyrillic, Hebrew...): with ascii_conversion,
    such a term is looked up by its letters without diacritics (see unaccented), the others as _norm makes them, in
    Latin letters (esto: ἔστω, ἧστο, and the words of Latin letters esto)."""
    return _NON_LATIN_LETTER.search(token) is not None


class _NormTxn:
    """A transaction of norm_word.lmdb, read as the transaction it is, with that of the database's unaccented words
    (letters: None if it has none, or without ascii_conversion), and the database's transliteration (see
    transliteration)"""

    def __init__(self, txn, letters=None, transliteration=None):
        self.txn, self.letters, self.transliteration = txn, letters, transliteration or {}

    def get(self, key):
        return self.txn.get(key)

    def cursor(self):
        return self.txn.cursor()


@contextmanager
def _norm_txn(freq_file, ascii_conversion):
    """A transaction of norm_word.lmdb (that of freq_file), with ascii_conversion one of the database's unaccented
    words too if it has them, and its transliteration (see _NormTxn)"""
    letters_path = os.path.join(os.path.dirname(freq_file), UNACCENTED_WORDS)
    use_letters = ascii_conversion and icu is not None and os.path.exists(letters_path)
    letters = lmdb_env(letters_path) if use_letters else nullcontext()
    with lmdb_env(freq_file + ".lmdb") as env, letters as letters_env, env.begin(buffers=True) as txn:
        if letters_env is None:
            yield _NormTxn(txn)
        else:
            with letters_env.begin(buffers=True) as letters_txn:
                db_path = os.path.dirname(os.path.dirname(os.path.abspath(freq_file)))
                yield _NormTxn(txn, letters_txn, transliteration(db_path))


def transliteration(db_path):
    """The transliteration of the db.locals of a database (its data directory), as a str.translate table: the letters
    a search in Latin letters spells, one for one, in the words of another script ({"h": "η", "e": "ε"...} for Greek:
    hsto finds ἧστο), their capitals too (H: Η). Read from the file, as searches go on, for the reports of the database
    that expand terms by themselves (custom_functions)."""
    path = os.path.join(db_path, "db.locals.py")
    try:
        mtime = os.stat(path).st_mtime_ns
    except FileNotFoundError:
        return {}
    return _transliteration(path, mtime)


@lru_cache(maxsize=32)
def _transliteration(path, mtime):
    from philologic.Config import MakeDBConfig  # (lazy, as the runtime reads it once a file)

    letters = MakeDBConfig(path)["transliteration"] or {}
    capitals = {latin.upper(): other.upper() for latin, other in letters.items() if len(latin.upper()) == 1}
    return str.maketrans({**capitals, **letters})


def _foldings(txn, token: str, lowercase: bool):
    """The lookups of a term with ascii_conversion, each the transaction it is looked up in, the function normalizing
    it as its keys are, and the one telling the forms it keeps (None: all): the database's unaccented words (see
    unaccented), if it has them, for a term with a letter of another script than Latin; for one in Latin letters with
    the database's transliteration, the words of Latin letters of norm_word.lmdb, and the unaccented words of the
    letters it spells (hsto: ἧστο); else norm_word.lmdb (see _norm)."""
    letters = getattr(txn, "letters", None)
    as_latin = (txn, lambda text: _norm(text, lowercase), None)
    if letters is None:
        return [as_latin]
    if _non_latin(token):
        return [(letters, lambda text: unaccented(text, lowercase), None)]
    table = txn.transliteration
    if not table:
        return [as_latin]
    latin_words = (txn, as_latin[1], lambda form: not _non_latin(form))
    return [latin_words, (letters, lambda text: unaccented(text.translate(table), lowercase), None)]


def _folded(txn, token: str, lowercase: bool) -> list[str]:
    """The forms of a term with ascii_conversion: those of its word, or a regex's, of the words it matches, without
    accents (see _foldings)"""
    forms = Forms()
    for scanned, normalize, keep in _foldings(txn, token, lowercase):
        if _is_regex_pattern(token):
            found = _lmdb_expand_term(scanned, *_pattern_scan_args(token, normalize))
        else:
            found = _lmdb_lookup(scanned, normalize(token).encode("utf-8"))
        forms.cut = forms.cut or getattr(found, "cut", False)
        forms.extend(form for form in found if keep is None or keep(form))
    return forms


def _long_s_variants(kind: str, token: str) -> list[str]:
    """token, and if it is a word or a pattern with a long s, quoted or not, the same with an s: loads index ſ as s,
    those made before as it is. Lemmas and attributes keep theirs, as the source has them."""
    if kind in ("TERM", "RANGE", "QUOTE") and "ſ" in token:
        return [token, token.replace("ſ", "s")]
    return [token]


def _without_ligatures(kind: str, token: str) -> str:
    """token with its ligatures as their letters, as loads with flatten_ligatures index words, their lemmas and other
    properties. A regex has those of its literal characters so (see _normalize_regex): c[œo]ur matches coeur."""
    if not has_ligature(token):
        return token
    if kind == "QUOTE":
        return '"' + _without_ligatures("TERM", quoted_text(token)) + '"'
    if _is_regex_pattern(token):
        flattened = _normalize_regex(token, ligatures_as_letters)
        try:
            re.compile(flattened)
        except re.error:
            return ligatures_as_letters(token)
        return flattened
    return ligatures_as_letters(token)


def _variants(kind: str, token: str, flatten_ligatures: bool) -> list[str]:
    """The tokens a token is looked up as: its long s variants, with their ligatures as letters when the database
    was loaded with flatten_ligatures (see _without_ligatures)"""
    variants = _long_s_variants(kind, token)
    if flatten_ligatures:
        return list(dict.fromkeys(_without_ligatures(kind, variant) for variant in variants))
    return variants


def _lmdb_lookup(txn, key: bytes) -> list[str]:
    """Return list of original forms for a normalized key, or []. A term normalized to nothing, as an emoji, is no
    key: LMDB fails on an empty one."""
    if not key:
        return []
    val = txn.get(key)
    if val is None:
        return []
    return bytes(val).decode("utf-8").split("\x00")


# ── Regex-pattern detection and LMDB cursor expansion ─────────────────────────

_REGEX_METACHARS = frozenset(".*+?[{(\\")
_QUANTIFIERS = frozenset("*+?{")
_OPTIONAL_QUANTIFIERS = frozenset("*?{")  # those that can match zero of what they apply to


def _is_regex_pattern(token: str) -> bool:
    """Return True if token contains unescaped regex metacharacters and compiles as a regex. A token that does not
    compile, such as "(Art" or "*nvit*", is looked up as a word (which, with its punctuation, it is seldom)."""
    i = 0
    while i < len(token):
        if token[i] == "\\" and i + 1 < len(token):
            i += 2  # skip escaped char
            continue
        if token[i] in _REGEX_METACHARS:
            break
        i += 1
    else:
        return False
    try:
        re.compile(token)
    except re.error:
        return False
    return True


def _split_literal_prefix(token: str) -> tuple[str, str]:
    """Split a regex token into (literal_prefix, meta_suffix) at its first metachar or backslash."""
    for i, char in enumerate(token):
        if char in _REGEX_METACHARS:
            return token[:i], token[i:]
    return token, ""


def _regex_scan_args(token: str, normalize) -> tuple[bytes, str]:
    """Normalize a regex token for LMDB cursor scan + compiled-regex filter.

    Returns (cursor_prefix_bytes, full_pattern_str) where:
    - cursor_prefix_bytes: what every match starts with (for set_range + startswith)
    - full_pattern_str: complete regex pattern (normalized, escaped literal + raw meta suffix)
    normalize turns the token's literal characters into those of the keys scanned.
    """
    literal, meta = _split_literal_prefix(token)
    if literal and meta[:1] in _QUANTIFIERS:
        # The quantifier applies to the literal's last character, which may normalize to several
        head, last = normalize(literal[:-1]), normalize(literal[-1])
        pattern = re.escape(head) + "(?:" + re.escape(last) + ")" + meta
        if meta[0] in _OPTIONAL_QUANTIFIERS:  # matches need not have that character: "couleu?r" matches "couler"
            return head.encode("utf-8"), pattern
        return (head + last).encode("utf-8"), pattern
    norm_literal = normalize(literal)
    return norm_literal.encode("utf-8"), re.escape(norm_literal) + meta


_REGEX_SYNTAX = frozenset(".^$*+?{}[]\\|()")


def _literal(char: str, normalize, quantified: bool) -> str:
    """The regex matching char once normalized: if a quantifier follows, several characters (œ: oe) as one group.
    Only regex syntax is escaped, so that the literal start of the regex, which scans start from, stays as long."""
    normalized = "".join("\\" + c if c in _REGEX_SYNTAX else c for c in normalize(char))
    return f"(?:{normalized})" if quantified and len(normalize(char)) != 1 else normalized


def _class_char(char: str) -> str:
    return "\\" + char if char in "\\]-^[" else char


def _normalize_class(pattern: str, start: int, normalize) -> tuple[int, str]:
    """The character class that starts at pattern[start] ("["), normalized, and the index after it. A character that
    normalizes to several (œ: oe) can't be in a class: it becomes an alternative to it. A class of one character once
    normalized ([éè]: e) is that character, so that a scan can start from it."""
    i = start + 1
    negated = pattern.startswith("^", i)
    i += negated
    items, alternatives, chars = [], [], set()
    first = True
    while i < len(pattern) and (pattern[i] != "]" or first):
        first = False
        if pattern[i] == "\\" and i + 1 < len(pattern):
            char, i = pattern[i + 1], i + 2
            if char.isascii() and char.isalnum():  # \d, \w...
                items.append("\\" + char)
                chars.add(None)
                continue
        else:
            char, i = pattern[i], i + 1
        if pattern.startswith("-", i) and i + 1 < len(pattern) and pattern[i + 1] != "]":  # a range
            end, i = pattern[i + 1], i + 2
            low, high = normalize(char), normalize(end)
            if len(low) == 1 and len(high) == 1:
                items.append(_class_char(min(low, high)) + "-" + _class_char(max(low, high)))
            else:
                items.append(_class_char(char) + "-" + _class_char(end))
            chars.add(None)
            continue
        normalized = normalize(char)
        if len(normalized) == 1:
            items.append(_class_char(normalized))
            chars.add(normalized)
        elif normalized:
            alternatives.append(re.escape(normalized))
    if i >= len(pattern):  # not closed: the token is no regex, and was taken for a word
        return len(pattern), pattern[start:]
    if not negated and not alternatives and len(chars) == 1 and None not in chars:
        return i + 1, re.escape(chars.pop())
    regex_class = "[" + "^" * negated + "".join(items) + "]" if items or negated else ""
    if alternatives and not negated:
        return i + 1, "(?:" + "|".join(([regex_class] if regex_class else []) + alternatives) + ")"
    return i + 1, regex_class


def _normalize_regex(pattern: str, normalize) -> str:
    """pattern with each of its literal characters (classes' too) normalized as the keys it is matched against are:
    "[éè]t" matches "et", "a[MN]our" "amour". Escapes (\\w, \\p{L}), quantifiers and group syntax stay as they are."""
    out = []
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if char == "\\" and i + 1 < len(pattern):
            escaped = pattern[i + 1]
            if escaped.isascii() and escaped.isalnum():  # \d, \w, \p{L}, \x{e9}, \1...
                end = i + 2
                if escaped in "pPNx" and pattern.startswith("{", end):
                    end = pattern.find("}", end) + 1 or len(pattern)
                out.append(pattern[i:end])
                i = end
            else:
                out.append(_literal(escaped, normalize, pattern[i + 2:i + 3] in _QUANTIFIERS))
                i += 2
        elif char == "[":
            i, regex_class = _normalize_class(pattern, i, normalize)
            out.append(regex_class)
        elif char == "(" and pattern.startswith("(?", i):  # (?:, (?=, (?<!, (?P<name>...
            end = i + 2
            while end < len(pattern) and pattern[end] not in ":=!)>" and not pattern[end].isspace():
                end += 1
            out.append(pattern[i:end + 1])
            i = end + 1
        elif char == "{" and (quantifier := re.match(r"\{\d*(,\d*)?\}", pattern[i:])):
            out.append(quantifier.group())
            i += quantifier.end()
        elif char in _REGEX_SYNTAX:
            out.append(char)
            i += 1
        else:
            out.append(_literal(char, normalize, pattern[i + 1:i + 2] in _QUANTIFIERS))
            i += 1
    return "".join(out)


def _normalize_pattern(token: str, lowercase: bool = True) -> tuple[bytes, str]:
    """_regex_scan_args for norm_word.lmdb, whose keys are normalized words (see _pattern_scan_args)"""
    return _pattern_scan_args(token, lambda s: _norm(s, lowercase))


def _pattern_scan_args(token: str, normalize) -> tuple[bytes, str]:
    """_regex_scan_args for keys normalized by normalize: all the regex's literal characters are normalized (not only
    those before its first metacharacter), so that "pr.mière" matches "premiere"."""
    normalized = _normalize_regex(token, normalize)
    try:
        re.compile(normalized)
    except re.error:
        return _regex_scan_args(token, normalize)
    return _regex_scan_args(normalized, lambda s: s)


def _forms_pattern(token: str) -> tuple[bytes, str]:
    """_regex_scan_args for word_forms.lmdb or the index (hits.lmdb), whose keys are lemma and attribute strings as
    they are."""
    return _regex_scan_args(token, lambda s: s)


def _matcher(pattern_str: str | None, prefix_match: bool):
    """The function telling the keys pattern_str matches (None for all keys): those it matches whole, as egrep did
    on the word list, or with prefix_match those it matches the start of."""
    if not pattern_str:
        return None
    compiled = re.compile(pattern_str)
    return compiled.match if prefix_match else compiled.fullmatch


def _lmdb_expand_term(txn, norm_prefix: bytes, pattern_str: str | None = None,
                      max_results: int = 0, prefix_match: bool = False, form_pattern: str | None = None) -> list[str]:
    """Cursor-scan norm_word.lmdb from norm_prefix, return original word forms.

    If pattern_str is given, keeps the normalized keys it matches: whole, or with prefix_match (for autocomplete),
    at their start. If form_pattern is given, keeps the original forms it matches whole (for quoted terms, which
    are accent-sensitive).
    When norm_prefix is empty, scans the whole DB filtered by pattern_str;
    max_results defaults to REGEX_EXPANSION_CAP in that case to cap unbounded full-DB scans.
    max_results: stop after collecting that many forms (0 = unlimited). The Forms returned are cut if more matched.
    """
    if not norm_prefix and not pattern_str and not form_pattern:
        return Forms()
    form_match = re.compile(form_pattern).fullmatch if form_pattern else None
    if not norm_prefix and max_results == 0:
        max_results = REGEX_EXPANSION_CAP
    match = _matcher(pattern_str, prefix_match)
    results = Forms()
    cursor = txn.cursor()
    try:
        if norm_prefix:
            if not cursor.set_range(norm_prefix):
                return results
        else:
            if not cursor.first():
                return results
        while True:
            k = bytes(cursor.key())
            if norm_prefix and not k.startswith(norm_prefix):
                break
            if match is None or match(k.decode("utf-8", errors="replace")):
                for form in bytes(cursor.value()).decode("utf-8").split("\x00"):
                    if form_match is not None and not form_match(form):
                        continue
                    if max_results and len(results) >= max_results:  # one more than the cap allows
                        results.cut = True
                        return results
                    results.append(form)
            if not cursor.next():
                break
    finally:
        cursor.close()
    return results


def _forms_as_they_are(txn, text: str, ascii_conversion: bool, lowercase: bool) -> list[str]:
    """The forms of a word as it is, accents and case included, as quoted words are: those of the index a regex
    matches whole (as egrep did on the word list), else the word itself. Scans of norm_word.lmdb start from the
    regex's literal start as its keys have it: normalized with ascii_conversion; else the keys are the forms
    themselves, lowercased by core loads (see PostFilters.normalized_word_frequencies) but not by all, so as it is and
    lowercased."""
    if not _is_regex_pattern(text):
        return [text] if text else []
    if ascii_conversion:
        prefixes = [_normalize_pattern(text, lowercase)[0]]
    else:
        prefixes = dict.fromkeys(_regex_scan_args(text, normalize)[0] for normalize in (str, str.lower))
    forms = Forms()
    for prefix in prefixes:
        found = _lmdb_expand_term(txn, prefix, form_pattern=text)
        forms.cut = forms.cut or found.cut
        seen = set(forms)
        forms.extend(form for form in found if form not in seen)
    return forms


def _lmdb_scan_keys(txn, prefix: bytes, pattern_str: str | None = None,
                    max_results: int = 0, prefix_match: bool = False) -> list[str]:
    """Cursor-scan LMDB from prefix, return matching key strings.

    Used for LEMMA/ATTR/LEMMA_ATTR expansion against the index (hits.lmdb).
    Values (binary hit data) are ignored; only key strings are returned.
    If pattern_str is given, keeps the keys it matches: whole, or with prefix_match (for autocomplete), at their start.
    When prefix is empty, scans whole DB bounded by max_results.
    max_results: stop after collecting that many keys (0 = unlimited).
    """
    if not prefix and not pattern_str:
        return []
    match = _matcher(pattern_str, prefix_match)
    results: list[str] = []
    cursor = txn.cursor()
    try:
        if prefix:
            if not cursor.set_range(prefix):
                return results
        else:
            cursor.first()
        while True:
            k = bytes(cursor.key())
            if prefix and not k.startswith(prefix):
                break
            key_str = k.decode("utf-8", errors="replace")
            if match is None or match(key_str):
                results.append(key_str)
                if max_results and len(results) >= max_results:
                    break
            if not cursor.next():
                break
    finally:
        cursor.close()
    return results


def _lemma_boundary_filter(kind: str, keys: list[str]) -> list[str]:
    """Keep LEMMA regex matches within the lemma form, not its attribute variants.

    A bare lemma key is 'lemma:<form>' (exactly one colon); attribute-qualified
    keys like 'lemma:<form>:pos:NOUN' have more. Filtering to a single colon makes
    'lemma:sentiment.*' match only lemma forms and stop at the attribute boundary.
    (Lemma forms never contain ':', so the colon count is an exact discriminator.)
    """
    if kind != "LEMMA":
        return keys
    return [k for k in keys if k.count(":") == 1]


def _expand_positive(
    kind: str,
    token: str,
    txn,
    ascii_conversion: bool,
    lowercase: bool,
    forms_env: lmdb.Environment | None = None,
    names=frozenset(),
    flatten_ligatures: bool = False,
    has_key=None,
) -> list[str]:
    """Expand one positive token to the list of index lookup keys: the forms of each of its variants (see
    _variants), and with the index (has_key, see _index_keys), those of each spelling of a word with properties (see
    _with_spellings)."""

    def expand(variant):
        expanded = _expand_positive_token(kind, variant, txn, ascii_conversion, lowercase, forms_env, names)
        return _with_spellings(kind, variant, expanded, txn, ascii_conversion, lowercase, forms_env, names, has_key)

    variants = _variants(kind, token, flatten_ligatures)
    if len(variants) == 1:
        return expand(variants[0])
    forms = Forms()
    seen: set[str] = set()
    for variant in variants:
        expanded = expand(variant)
        forms.cut = forms.cut or getattr(expanded, "cut", False)
        for form in expanded:
            if form not in seen:
                seen.add(form)
                forms.append(form)
    return forms


def _word_and_properties(kind: str, token: str, names):
    """The word of a word with properties (aimer:pos:VERB, a regex of a word too; quoted, "aimer:pos:VERB", an exact
    form), as a token of the kind it is (quoted, or not), the properties that follow it, and their (name, value) pairs;
    None for other tokens, those of lemmas among them, which are as the source has them, and terms of properties
    alone"""
    text = quoted_text(token) if kind == "QUOTE" else token
    if kind not in ("ATTR", "QUOTE") or attribute_term(text, names):
        return None
    word, pairs = split_properties(text, names)
    if not pairs or not word:
        return None
    return (f'"{word}"' if kind == "QUOTE" else word), text[len(word) :], pairs


def _with_spellings(kind, token, expanded, txn, ascii_conversion, lowercase, forms_env, names, has_key):
    """The keys of a word with properties (see _word_and_properties): those of each form its word expands to as a word
    alone does (maison: maiſon, maîson), which the index has with each of them (has_key, see _index_keys), and with its
    lemma if any (said:lemma:say), a form of the lemma's hits, with each lemma a regex of lemmas is (said:lemma:sa.*:
    said:lemma:say...); with a regex, besides those of word_forms.lmdb (expanded, see _forms_keys). expanded otherwise,
    or without the index, or if none has them, or if the regex expands to more words than a search does (see
    REGEX_EXPANSION_CAP)."""
    parts = None if has_key is None else _word_and_properties(kind, token, names)
    if parts is None:
        return expanded
    word, properties, pairs = parts
    word_kind = "QUOTE" if kind == "QUOTE" else "TERM"
    spellings = _expand_positive(word_kind, word, txn, ascii_conversion, lowercase)
    if getattr(spellings, "cut", False):
        return expanded
    spellings = [form for form in spellings if all(has_key(f"{form}:{n}:{v}") for n, v in pairs if n != LEMMA)]
    lemma = next((value for name, value in pairs if name == LEMMA), None)
    if lemma is None:
        keys = [f"{form}{properties}" for form in spellings]
    else:
        keys = []
        lemma_keys = _expand_positive_token("LEMMA", f"{LEMMA}:{lemma}", txn, False, False, forms_env, names)
        for lemma_key, forms in zip(lemma_keys, word_forms(has_key.db_path, lemma_keys)):
            its = "".join(f":{n}:{lemma_key[len(LEMMA) + 1 :] if n == LEMMA else v}" for n, v in pairs)
            keys += [f"{form}{its}" for form in spellings if form in forms]
    if not keys:
        return expanded
    if kind == "ATTR" and _is_regex_pattern(word) and forms_env is not None and lemma is None:
        return list(dict.fromkeys(list(expanded) + keys))
    return keys


def _expand_positive_token(
    kind: str,
    token: str,
    txn,
    ascii_conversion: bool,
    lowercase: bool,
    forms_env: lmdb.Environment | None = None,
    names=frozenset(),
) -> list[str]:
    """Expand one positive token, as it is, to the list of index lookup keys.

    TERM with ascii_conversion expands via norm_word.lmdb (txn) to the forms of its normalized words, or with a letter of
    another script than Latin, via the database's unaccented words (see _foldings); without it, and QUOTE, to the forms
    as they are (see _forms_as_they_are). Supports regex patterns (e.g. sens.*) via LMDB cursor
    scan. For LEMMA/ATTR/LEMMA_ATTR regex, scans word_forms.lmdb (forms_env), see _forms_keys.
    """
    if kind in ("TERM", "RANGE"):
        if not ascii_conversion:
            return _forms_as_they_are(txn, token, ascii_conversion, lowercase)
        return _folded(txn, token, lowercase)
    elif kind == "QUOTE":
        inner = quoted_text(token)
        if attribute_term(inner, names):  # (as it is: see attribute_terms)
            return [inner]
        return _forms_as_they_are(txn, inner, ascii_conversion, lowercase)
    elif kind in ("LEMMA", "LEMMA_ATTR", "ATTR"):
        if kind == "ATTR" and attribute_term(token, names):  # (as it is: see attribute_terms)
            return [token]
        if _is_regex_pattern(token) and forms_env is not None:
            return _forms_keys(kind, token, forms_env, names)
        return [token]
    return []


def _forms_keys(kind: str, token: str, forms_env: lmdb.Environment, names) -> list[str]:
    """The word_forms.lmdb keys a LEMMA, ATTR or LEMMA_ATTR regex matches. Those keys have one property of the word:
    with several properties (names: those of the database, see word_properties), the regex is matched with its first,
    and the others are added to each key."""
    word, pairs = split_properties(token, names)
    others = "".join(f":{name}:{value}" for name, value in pairs[1:])
    if others:
        token = f"{word}:{pairs[0][0]}:{pairs[0][1]}"
    prefix_bytes, pattern_str = _forms_pattern(token)
    with forms_env.begin(buffers=True) as f_txn:
        keys = _lmdb_scan_keys(f_txn, prefix_bytes, pattern_str)
    if kind == "ATTR":  # a word's: not the lemmas' keys the pattern matches too (l.*:pos:VERB, lemma:love:pos:VERB)
        keys = [key for key in keys if not key.rsplit(":", 2)[0].startswith("lemma:")]  # (lemma:pos:NOUN: the word)
    return [key + others for key in _lemma_boundary_filter(kind, keys)]


def _expand_exclude(
    kind: str,
    token: str,
    txn,
    ascii_conversion: bool,
    lowercase: bool,
    forms_env: lmdb.Environment | None = None,
    names=frozenset(),
    flatten_ligatures: bool = False,
    has_key=None,
) -> set[str]:
    """Expand one NOT token to the set of forms to exclude: those of each of its variants (see _variants), and with
    the index (has_key, see _index_keys), those of each spelling of a word with properties (see _with_spellings)."""
    return set().union(
        *(
            _with_spellings(
                kind,
                variant,
                _expand_exclude_token(kind, variant, txn, ascii_conversion, lowercase, forms_env, names),
                txn,
                ascii_conversion,
                lowercase,
                forms_env,
                names,
                has_key,
            )
            for variant in _variants(kind, token, flatten_ligatures)
        )
    )


def _expand_exclude_token(
    kind: str,
    token: str,
    txn,
    ascii_conversion: bool,
    lowercase: bool,
    forms_env: lmdb.Environment | None = None,
    names=frozenset(),
) -> set[str]:
    """Expand one NOT token, as it is, to the set of forms to exclude.

    Mirrors _expand_positive_token but returns a set for O(1) exclusion checks.
    """
    if kind in ("TERM", "RANGE"):
        if not ascii_conversion:
            return set(_forms_as_they_are(txn, token, ascii_conversion, lowercase))
        return set(_folded(txn, token, lowercase))
    elif kind == "QUOTE":
        inner = quoted_text(token)
        if attribute_term(inner, names):
            return {inner}
        return set(_forms_as_they_are(txn, inner, ascii_conversion, lowercase)) if inner else {inner}
    elif kind in ("LEMMA", "LEMMA_ATTR", "ATTR"):
        if kind == "ATTR" and attribute_term(token, names):
            return {token}
        if _is_regex_pattern(token) and forms_env is not None:
            return set(_forms_keys(kind, token, forms_env, names))
        return {token}
    return set()


def _cap_applies(kind: str, token: str, lowercase: bool) -> bool:
    """Whether REGEX_EXPANSION_CAP can cut the expansion of a token: a regex with no literal start."""
    if kind in ("TERM", "RANGE"):
        pattern = token
    elif kind == "QUOTE":
        pattern = quoted_text(token)
    else:
        return False
    if not _is_regex_pattern(pattern):
        return False
    starts = [_normalize_pattern(pattern, lowercase)[0]]
    if kind != "QUOTE" and _non_latin(pattern) and icu is not None:  # looked up by its letters (see _foldings)
        starts.append(_pattern_scan_args(pattern, lambda s: unaccented(s, lowercase))[0])
    return not all(starts)


def cut_terms(split, freq_file, ascii_conversion, lowercase=True, flatten_ligatures=False) -> list[tuple[str, bool]]:
    """The terms of the query groups split whose expansion REGEX_EXPANSION_CAP cut, as expand_query_not expands them,
    each with whether it follows a NOT. A cut term misses some of its forms; a cut NOT excludes too few."""
    tokens = []
    for group in split:
        negated = False
        for kind, token in group:
            if kind == "NOT":
                negated = True
            elif _cap_applies(kind, token, lowercase):
                tokens.append((kind, token, negated))
    if not tokens:  # no scan: the usual case
        return []
    cut = []
    with _norm_txn(freq_file, ascii_conversion) as txn:
        for kind, token, negated in tokens:
            expanded = _expand_positive(
                kind, token, txn, ascii_conversion, lowercase, flatten_ligatures=flatten_ligatures
            )
            if getattr(expanded, "cut", False):
                cut.append((token, negated))
    return cut


def _lemma_first(kind, token, names):
    """A term of word properties alone with a lemma (pos:VERB:lemma:say, quoted too) as the lemma's term with the other
    properties (lemma:say:pos:VERB), whose hits the index has: (kind, token)"""
    text = quoted_text(token) if kind == "QUOTE" else token
    pairs = attribute_term(text, names) if kind in ("ATTR", "QUOTE") else None
    lemma = next((value for name, value in pairs or () if name == LEMMA), None)
    if lemma is None:
        return kind, token
    return "LEMMA_ATTR", f"{LEMMA}:{lemma}" + "".join(f":{n}:{v}" for n, v in pairs if (n, v) != (LEMMA, lemma))


def _group_parts(group, names):
    """The tokens of a query group before its NOT, and those after it, which it excludes, terms of word properties
    alone with a lemma as the lemma's (see _lemma_first)"""
    group = [_lemma_first(kind, token, names) for kind, token in group]
    for i, (kind, _) in enumerate(group):
        if kind == "NOT":
            return list(group[:i]), list(group[i + 1 :])
    return list(group), []


def _excluded(exclude_specs, txn, ascii_conversion, lowercase, forms_env, names, flatten_ligatures, has_key=None):
    """The set of forms the NOT tokens exclude_specs of a group exclude (see _expand_exclude)"""
    excl: set[str] = set()
    for kind, token in exclude_specs:
        excl |= _expand_exclude(
            kind, token, txn, ascii_conversion, lowercase, forms_env, names, flatten_ligatures, has_key
        )
    return excl


class _HasKey:
    """Whether the index of a database (db_path, its data directory) has a key, called with it: in its LMDB (txn), or
    as an overflow file (see _with_spellings)"""

    def __init__(self, db_path, txn):
        self.db_path, self.txn = db_path, txn

    def __call__(self, key):
        overflow = os.path.join(self.db_path, OVERFLOW_DIR, overflow_name(key))
        return self.txn.get(key.encode("utf-8")) is not None or os.path.exists(overflow)


@contextmanager
def _index_keys(db_path):
    """Whether the index of a database (its data directory) has a key (see _HasKey); None if it has no index"""
    index = os.path.join(db_path, INDEX)
    if not os.path.exists(index):
        yield None
        return
    with lmdb_env(index) as env, env.begin(buffers=True) as txn:
        yield _HasKey(db_path, txn)


def excluded_forms(split, freq_file, ascii_conversion, lowercase=True, flatten_ligatures=False):
    """The forms each query group of split excludes, as expand_query_not returns them, without expanding the rest"""
    db_path = os.path.normpath(os.path.join(os.path.dirname(freq_file), ".."))
    forms_lmdb_path = os.path.join(db_path, "frequencies", "word_forms.lmdb")
    forms = lmdb_env(forms_lmdb_path) if os.path.exists(forms_lmdb_path) else nullcontext()
    names = term_names(db_path)
    with _norm_txn(freq_file, ascii_conversion) as txn, forms as forms_env, _index_keys(db_path) as has_key:
        return [
            _excluded(
                _group_parts(group, names)[1], txn, ascii_conversion, lowercase, forms_env, names, flatten_ligatures,
                has_key,
            )
            for group in split
        ]


def expand_query_not(split, freq_file, dest_fh, ascii_conversion, lowercase=True, flatten_ligatures=False):
    """Expand search terms using LMDB index (replaces subprocess/rg pipeline).

    For each query group, expands positive tokens to all matching original word
    forms (including regex patterns like sens.*), subtracts any NOT-excluded
    forms (and the forms with properties of an excluded word: aimer:pos:VERB with aimer), and writes the result to
    dest_fh.
    Groups are separated by blank lines (consumed by get_word_groups()).
    flatten_ligatures is that of the database's db.locals: tokens are then looked up with their ligatures as letters.
    Returns the set of forms each group excludes, for its terms of word properties alone (see attribute_terms), whose
    words they leave out when searched.
    """
    db_path = os.path.normpath(os.path.join(os.path.dirname(freq_file), ".."))
    forms_lmdb_path = os.path.join(db_path, "frequencies", "word_forms.lmdb")
    forms = lmdb_env(forms_lmdb_path) if os.path.exists(forms_lmdb_path) else nullcontext()
    names = term_names(db_path)
    first = True
    exclusions = []

    with _norm_txn(freq_file, ascii_conversion) as txn, forms as forms_env, _index_keys(db_path) as has_key:
        for group in split:
            if not first:
                try:
                    dest_fh.write("\n")
                except TypeError:
                    dest_fh.write(b"\n")
                dest_fh.flush()
            first = False

            # Separate positive tokens from NOT-excluded tokens
            pos_group, exclude_specs = _group_parts(group, names)

            # Union of all positive-term expansions (order-preserving, deduped)
            seen: set[str] = set()
            pos_forms: list[str] = []
            for kind, token in pos_group:
                for form in _expand_positive(
                    kind, token, txn, ascii_conversion, lowercase, forms_env, names, flatten_ligatures, has_key
                ):
                    if form not in seen:
                        seen.add(form)
                        pos_forms.append(form)

            # Set of forms to exclude
            excl = _excluded(
                exclude_specs, txn, ascii_conversion, lowercase, forms_env, names, flatten_ligatures, has_key
            )
            exclusions.append(excl)
            # Write filtered forms, one per line
            for form in pos_forms:
                if form not in excl and (not excl or split_properties(form, names)[0] not in excl):
                    try:
                        dest_fh.write(form + "\n")
                    except TypeError:
                        dest_fh.write((form + "\n").encode("utf-8"))
    return exclusions


# ── Unaccented words ──────────────────────────────────────────────────────────


def build_unaccented_words(db_path: str, lowercase: bool = True) -> int:
    """Write the index of the words of a database (db_path: its data directory) that have a letter of another script
    than Latin by their letters without diacritics (frequencies/unaccented_words.lmdb, see unaccented; lowercase is
    the database's lowercase_index), from its norm_word.lmdb. Searches with ascii_conversion look up their terms with
    such a letter in it (see _foldings). With normalized_word_frequencies, writes their autocomplete table too
    (frequencies/autocomplete_unaccented.lmdb). Returns the number of keys written."""
    freq_dir = os.path.join(db_path, "frequencies")
    lmdb_path = os.path.join(freq_dir, UNACCENTED_WORDS)
    words = defaultdict(dict)
    env = lmdb.open(os.path.join(freq_dir, "normalized_word_frequencies.lmdb"), readonly=True, lock=False)
    try:
        max_key_size = env.max_key_size()
        with env.begin() as txn:
            for value in txn.cursor().iternext(keys=False):
                for form in bytes(value).decode("utf-8").split("\x00"):
                    if _non_latin(form):
                        key = unaccented(form, lowercase).encode("utf-8")
                        if 0 < len(key) <= max_key_size:
                            words[key][form] = None
    finally:
        env.close()
    for path in (lmdb_path + ".tmp", lmdb_path + ".new", lmdb_path + ".old"):
        shutil.rmtree(path, ignore_errors=True)
    tmp_env = lmdb.open(lmdb_path + ".tmp", map_size=2 * 1024 * 1024 * 1024, writemap=True, sync=False, metasync=False)
    with tmp_env.begin(write=True) as txn:
        for key, forms in words.items():
            txn.put(key, "\x00".join(forms).encode("utf-8"))
    tmp_env.sync(True)
    os.makedirs(lmdb_path + ".new")
    tmp_env.copy(lmdb_path + ".new", compact=True)
    tmp_env.close()
    shutil.rmtree(lmdb_path + ".tmp")
    if os.path.exists(lmdb_path):  # replaced as searches go on: they read the old one, or none (see _norm_txn)
        os.rename(lmdb_path, lmdb_path + ".old")
    os.rename(lmdb_path + ".new", lmdb_path)
    shutil.rmtree(lmdb_path + ".old", ignore_errors=True)
    words_file = os.path.join(freq_dir, "normalized_word_frequencies")
    if os.path.exists(words_file):  # most frequent first in autocomplete, as other words (build_autocomplete_tables)
        keys = {form.encode("utf-8"): key for key, forms in words.items() for form in forms}
        entries = ((keys[form], form) for _, form in _word_entries(words_file) if form in keys)
        _write_prefix_table(entries, os.path.join(freq_dir, _AUTOCOMPLETE_UNACCENTED), 1)
    return len(words)


# ── Metadata inverted word index ──────────────────────────────────────────────

_META_LMDB_NAME = "metadata_word_index.lmdb"


def build_metadata_word_index(db_path: str) -> int:
    """Build inverted word index LMDB from all normalized_{field}_frequencies files.

    Key: {field}\\x00{word}  Value: NUL-joined original metadata values.
    Cap at 10000 values per word to bound stopword entries.
    Returns the number of keys written.
    """
    from collections import defaultdict

    freq_dir = os.path.join(db_path, "frequencies")
    lmdb_path = os.path.join(freq_dir, _META_LMDB_NAME)
    tmp_path = lmdb_path + ".tmp"

    index: dict[tuple[str, str], set[str]] = defaultdict(set)

    for fname in sorted(os.listdir(freq_dir)):
        if not fname.startswith("normalized_") or not fname.endswith("_frequencies"):
            continue
        if fname.endswith(".lmdb"):
            continue
        field = fname[len("normalized_"):-len("_frequencies")]
        if field == "word":
            continue

        fpath = os.path.join(freq_dir, fname)
        with open(fpath, encoding="utf-8") as f:
            for line in f:
                tab = line.find("\t")
                if tab < 0:
                    continue
                norm_val = line[:tab]
                orig_val = line[tab + 1:].rstrip("\n")
                if not norm_val:
                    continue
                for w in re.findall(r"\w+", norm_val):
                    key = (field, w)
                    if len(index[key]) < 10000:
                        index[key].add(orig_val)

    tmp_env = lmdb.open(tmp_path, map_size=2 * 1024 * 1024 * 1024 * 1024,  # 2TB limit: sparse with writemap
                        writemap=True, sync=False, metasync=False)
    with tmp_env.begin(write=True) as txn:
        for (field, word), originals in index.items():
            key = f"{field}\x00{word}".encode("utf-8")
            val = "\x00".join(originals).encode("utf-8")
            txn.put(key, val)
    tmp_env.sync(True)
    os.makedirs(lmdb_path, exist_ok=True)
    tmp_env.copy(lmdb_path, compact=True)
    tmp_env.close()
    os.system(f"rm -rf {tmp_path}")
    return len(index)



def metadata_word_lookup(db_path: str, field: str, term: str) -> list[str]:
    """Look up metadata values containing term as a whole word.

    Returns list of original metadata values from the inverted word index.
    """
    with lmdb_env(os.path.join(db_path, "frequencies", _META_LMDB_NAME)) as env:
        key = f"{field}\x00{term}".encode("utf-8")
        with env.begin(buffers=True) as txn:
            val = txn.get(key)
            if val is None:
                return []
            return bytes(val).decode("utf-8").split("\x00")


def metadata_word_regex_scan(db_path: str, field: str, pattern: str) -> list[str]:
    """Scan metadata word index for words matching a regex pattern.

    Scans all keys for the given field and applies the regex against each
    indexed word.  Returns deduplicated list of original metadata values
    from all matching words.
    """
    with lmdb_env(os.path.join(db_path, "frequencies", _META_LMDB_NAME)) as env:
        field_prefix = f"{field}\x00".encode("utf-8")
        compiled = re.compile(pattern)
        seen: set[str] = set()
        results: list[str] = []
        with env.begin(buffers=True) as txn:
            cursor = txn.cursor()
            try:
                if not cursor.set_range(field_prefix):
                    return results
                while True:
                    k = bytes(cursor.key())
                    if not k.startswith(field_prefix):
                        break
                    word = k[len(field_prefix):].decode("utf-8", errors="replace")
                    if compiled.fullmatch(word):  # whole words, as in word search: e.* was any word with an e
                        for val in bytes(cursor.value()).decode("utf-8").split("\x00"):
                            if val not in seen:
                                seen.add(val)
                                results.append(val)
                    if not cursor.next():
                        break
            finally:
                cursor.close()
        return results


def metadata_word_prefix_scan(db_path: str, field: str, prefix: str,
                              max_results: int = 100) -> list[str]:
    """Scan metadata word index for words starting with prefix.

    Returns deduplicated list of original metadata values from all matching words.
    Used for metadata autocomplete.
    """
    with lmdb_env(os.path.join(db_path, "frequencies", _META_LMDB_NAME)) as env:
        key_prefix = f"{field}\x00{prefix}".encode("utf-8")
        seen: set[str] = set()
        results: list[str] = []
        with env.begin(buffers=True) as txn:
            cursor = txn.cursor()
            try:
                if not cursor.set_range(key_prefix):
                    return results
                while True:
                    k = bytes(cursor.key())
                    if not k.startswith(key_prefix):
                        break
                    for val in bytes(cursor.value()).decode("utf-8").split("\x00"):
                        if val not in seen:
                            seen.add(val)
                            results.append(val)
                            if len(results) >= max_results:
                                return results
                    if not cursor.next():
                        break
            finally:
                cursor.close()
        return results


# ── Autocomplete, most frequent first ─────────────────────────────────────────

# The suggestions an autocomplete gives at most, and those its tables keep for each prefix (build_autocomplete_tables)
AUTOCOMPLETE_SUGGESTIONS = 100
_AUTOCOMPLETE_WORDS = "autocomplete_words.lmdb"
_AUTOCOMPLETE_LEMMAS = "autocomplete_lemmas.lmdb"
_AUTOCOMPLETE_UNACCENTED = "autocomplete_unaccented.lmdb"  # (see build_unaccented_words)
_LEMMA_PREFIX = b"lemma:"


def build_autocomplete_tables(db_path: str) -> int:
    """Build the tables of the suggestions for the prefixes most words or lemmas start with: for each that more than
    AUTOCOMPLETE_SUGGESTIONS start with, that many of them, most frequent first, as the frequency files order them.
    Those of any other prefix are few enough to be ordered when asked for (_by_frequency).

    Words, by the normalized prefix of normalized_word_frequencies: key the prefix, value NUL-joined forms. Lemmas, by
    the prefix of the lemma: keys of the lemmas file, from "lemma:" on. Returns the number of prefixes kept.
    """
    freq_dir = os.path.join(db_path, "frequencies")
    count = 0
    words_file = os.path.join(freq_dir, "normalized_word_frequencies")
    if os.path.exists(words_file):
        count += _write_prefix_table(_word_entries(words_file), os.path.join(freq_dir, _AUTOCOMPLETE_WORDS), 1)
    lemmas_file = os.path.join(freq_dir, "lemmas")
    if os.path.exists(lemmas_file):
        lemma_entries = ((line, line) for line in _lines(lemmas_file))
        count += _write_prefix_table(lemma_entries, os.path.join(freq_dir, _AUTOCOMPLETE_LEMMAS), len(_LEMMA_PREFIX))
    return count


def _lines(path):
    with open(path, "rb") as file:
        for line in file:
            line = line.rstrip(b"\n")
            if line:
                yield line


def _word_entries(path):
    """(normalized word, form) of each line of normalized_word_frequencies, as build_norm_word_lmdb reads them"""
    for line in _lines(path):
        tab = line.find(b"\t")
        if tab > 0:
            yield line[:tab], line[tab + 1 :]


def _write_prefix_table(entries, lmdb_path, min_length):
    """Write to lmdb_path the first AUTOCOMPLETE_SUGGESTIONS values of each prefix of min_length bytes or more of the
    keys that more values have, entries being (key, value) in frequency order. Returns the number of prefixes."""
    keys, values = [], []
    for key, value in entries:
        keys.append(key)
        values.append(value)
    # The ranks (line numbers) of the entries in the order of their keys: those of a key stay in frequency order
    ranks = sorted(range(len(keys)), key=keys.__getitem__)
    table = {}
    length = min_length
    while ranks:
        longer = []  # the ranks of the prefixes kept: only theirs can have a longer prefix that many values have too
        for prefix, prefix_ranks in groupby(ranks, key=lambda rank: keys[rank][:length]):
            prefix_ranks = list(prefix_ranks)
            if len(prefix) == length and len(prefix_ranks) > AUTOCOMPLETE_SUGGESTIONS:
                if _whole_characters(prefix):  # what is typed: no prefix ending in the middle of a character
                    most_frequent = heapq.nsmallest(AUTOCOMPLETE_SUGGESTIONS, prefix_ranks)
                    table[prefix] = b"\x00".join(values[rank] for rank in most_frequent)
                longer.extend(prefix_ranks)
        ranks = longer
        length += 1

    # Replaced whole, for a database loaded already: written apart, then moved to lmdb_path
    tmp_path, new_path = lmdb_path + ".tmp", lmdb_path + ".new"
    for path in (tmp_path, new_path):
        shutil.rmtree(path, ignore_errors=True)
    tmp_env = lmdb.open(  # 2TB limit: sparse with writemap
        tmp_path, map_size=2 * 1024 * 1024 * 1024 * 1024, writemap=True, sync=False, metasync=False
    )
    with tmp_env.begin(write=True) as txn:
        for prefix in sorted(table):
            txn.put(prefix, table[prefix], append=True)
    tmp_env.sync(True)
    os.makedirs(new_path)
    tmp_env.copy(new_path, compact=True)
    tmp_env.close()
    shutil.rmtree(tmp_path)
    shutil.rmtree(lmdb_path, ignore_errors=True)
    os.rename(new_path, lmdb_path)
    return len(table)


def _whole_characters(prefix: bytes) -> bool:
    try:
        prefix.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _table_suggestions(db_path: str, table: str, prefix: bytes) -> list[str] | None:
    """The suggestions table keeps for prefix: [] when it keeps none (few enough start with prefix to be ordered),
    None when the database has no such table (loaded before them)."""
    table_path = os.path.join(db_path, "frequencies", table)
    if not os.path.exists(table_path):
        return None
    with lmdb_env(table_path) as env:
        with env.begin(buffers=True) as txn:
            suggestions = txn.get(prefix)
            return bytes(suggestions).decode("utf-8").split("\x00") if suggestions is not None else []


def _by_frequency(keys: list[str], db_path: str, overflow_words, lemmas: bool = False) -> list[str]:
    """Keys of the index (word forms, or lemmas), most frequent first, as the frequency files order them: by their
    hits, the same number of them by key, from the last for words (PostFilters.write_word_frequency_table_from_runs),
    from the first for lemmas (PostFilters.write_lemma_counts)."""
    counted = []
    with lmdb_env(os.path.join(db_path, INDEX)) as env:
        with env.begin(buffers=True) as txn:
            for key in keys:
                key_bytes = key.encode("utf-8")
                if key in overflow_words:  # their hits are in a file of their own
                    size = overflow_count(os.path.join(db_path, OVERFLOW_DIR, overflow_name(key)))
                else:
                    hits = txn.get(key_bytes)
                    size = stored_count(hits) if hits is not None else 0
                counted.append((size, key_bytes, key))
    if lemmas:
        counted.sort(key=lambda entry: (-entry[0], entry[1]))
    else:
        counted.sort(key=lambda entry: entry[:2], reverse=True)
    return [key for _, _, key in counted]


def _suggestions(txn, raw_token, normalize, keep, db_path, max_results, overflow_words, unaccented_keys=False):
    """The forms of txn (norm_word.lmdb, or with unaccented_keys the unaccented words) whose keys start with raw_token
    as normalize makes it, or that a regex matches the start of, most frequent first: from the database's table of
    them, else ordered here (see expand_autocomplete). keep tells the forms kept (None: all)."""
    kept = (lambda forms: forms) if keep is None else (lambda forms: [form for form in forms if keep(form)])
    if _is_regex_pattern(raw_token):
        prefix, pattern_str = _pattern_scan_args(raw_token, normalize)
        forms = kept(_lmdb_expand_term(txn, prefix, pattern_str, REGEX_EXPANSION_CAP, prefix_match=True))
        return _by_frequency(forms, db_path, overflow_words)[:max_results]
    prefix = normalize(raw_token).encode("utf-8")
    if not prefix:  # a term normalized to nothing, as an emoji: LMDB fails on an empty key
        return []
    table = _AUTOCOMPLETE_UNACCENTED if unaccented_keys else _AUTOCOMPLETE_WORDS
    suggestions = _table_suggestions(db_path, table, prefix)
    if suggestions is None:
        return kept(_lmdb_expand_term(txn, prefix, None, max_results))
    if suggestions:
        return kept(suggestions)[:max_results]
    forms = kept(_lmdb_expand_term(txn, prefix, None, AUTOCOMPLETE_SUGGESTIONS))
    return _by_frequency(forms, db_path, overflow_words)[:max_results]


def _autocomplete_forms(
    txn, raw_token: str, db_path: str, ascii_conversion: bool, lowercase: bool, max_results: int, overflow_words
) -> list[str]:
    """The forms of norm_word.lmdb (txn) that start with raw_token, or that a regex matches the start of, most frequent
    first (see expand_autocomplete); with ascii_conversion, those of the lookups of a term (see _foldings)"""
    if ascii_conversion:
        lookups = _foldings(txn, raw_token, lowercase)
    elif _is_regex_pattern(raw_token):  # (its literal characters as _norm makes them, in their case)
        lookups = [(txn, lambda text: _norm(text, False), None)]
    else:  # the norm key as it is
        lookups = [(txn, str.lower if lowercase else str, None)]
    letters = getattr(txn, "letters", None)
    found = [
        _suggestions(scanned, raw_token, normalize, keep, db_path, max_results, overflow_words, scanned is letters)
        for scanned, normalize, keep in lookups
    ]
    if len(found) == 1:
        return found[0]
    # (with the transliteration) the most frequent of its words in Latin letters and of those of the letters it spells
    forms = dict.fromkeys(form for forms in found for form in forms)
    return _by_frequency(list(forms), db_path, overflow_words)[:max_results]


def expand_autocomplete(
    kind: str,
    token: str,
    frequency_file: str,
    db_path: str,
    ascii_conversion: bool,
    lowercase: bool,
    max_results: int = AUTOCOMPLETE_SUGGESTIONS,
    overflow_words=frozenset(),
    flatten_ligatures: bool = False,
) -> list[str]:
    """Expand a single autocomplete token using LMDB cursor scans (no subprocess).

    Returns a list of matching word strings:
    - TERM/QUOTE: original word forms from norm_word.lmdb, most frequent first
    - LEMMA: lemma keys from word_forms.lmdb (e.g. "lemma:être"), most frequent first
    - ATTR/LEMMA_ATTR: key strings from word_forms.lmdb (e.g. "lemma:être:pos:VERB"), in alphabetical order

    The most frequent come from the tables built at load time (build_autocomplete_tables); a database without them
    has its suggestions in alphabetical order. Supports regex patterns (e.g. sens.*, lemma:virt.*) via cursor +
    re.match, the most frequent of the first REGEX_EXPANSION_CAP matches first. overflow_words are those of
    db.locals, whose hits are in files of their own, and with its flatten_ligatures, token is completed with its
    ligatures as letters.
    """
    if kind in ("NOT", "OR", "NULL"):
        return []
    if flatten_ligatures:
        token = _without_ligatures(kind, token)

    if kind in ("TERM", "QUOTE"):
        raw_token = quoted_text(token) if kind == "QUOTE" else token
        if not raw_token:
            return []
        with _norm_txn(frequency_file, ascii_conversion) as txn:
            variants = _long_s_variants(kind, raw_token)
            if len(variants) == 1:
                return _autocomplete_forms(
                    txn, raw_token, db_path, ascii_conversion, lowercase, max_results, overflow_words
                )
            forms: list[str] = []
            for variant in variants:
                for form in _autocomplete_forms(
                    txn, variant, db_path, ascii_conversion, lowercase, max_results, overflow_words
                ):
                    if form not in forms and len(forms) < max_results:
                        forms.append(form)
            return forms

    elif kind in ("LEMMA", "ATTR", "LEMMA_ATTR"):
        if not token:
            return []
        forms_lmdb_path = os.path.join(db_path, "frequencies", "word_forms.lmdb")
        scan_path = forms_lmdb_path if os.path.exists(forms_lmdb_path) else os.path.join(db_path, INDEX)
        with lmdb_env(scan_path) as scan_env:
            with scan_env.begin(buffers=True) as txn:
                if _is_regex_pattern(token):
                    prefix_bytes, pattern_str = _forms_pattern(token)
                    if kind != "LEMMA":
                        return _lmdb_scan_keys(txn, prefix_bytes, pattern_str, max_results, prefix_match=True)
                    keys = _lmdb_scan_keys(txn, prefix_bytes, pattern_str, REGEX_EXPANSION_CAP, prefix_match=True)
                    keys = _lemma_boundary_filter(kind, keys)
                    return _by_frequency(keys, db_path, overflow_words, lemmas=True)[:max_results]
                prefix = token.encode("utf-8")
                if kind == "LEMMA":
                    suggestions = _table_suggestions(db_path, _AUTOCOMPLETE_LEMMAS, prefix)
                    if suggestions:
                        return suggestions[:max_results]
                    if suggestions is not None:  # few lemmas: those, not their attributes, ordered
                        keys = _lemma_boundary_filter(kind, _lmdb_scan_keys(txn, prefix, None))
                        return _by_frequency(keys, db_path, overflow_words, lemmas=True)[:max_results]
                return _lmdb_scan_keys(txn, prefix, None, max_results)

    return []
