import io
import os
import re
import sys

from philologic.runtime.attribute_terms import attribute_term
from philologic.runtime.DB import DB
from philologic.runtime.exceptions import BadRequest
from philologic.runtime.hits import OVERFLOW_DIR, index_path, overflow_count, overflow_name, rows, stored_count, tables
from philologic.runtime.lmdb_env import lmdb_env
from philologic.runtime.Query import filter_philo_ids, get_word_array, split_terms
from philologic.runtime.QuerySyntax import group_terms, parse_query, quoted_text
from philologic.runtime.term_expansion import _is_regex_pattern, expand_query_not
from philologic.runtime.word_properties import LEMMA, split_properties, term_names, value_counts, value_ids

OBJECT_LEVEL = {"doc": 6, "div1": 5, "div2": 4, "div3": 3, "para": 2, "sent": 1}
OBJ_DICT = {"doc": 1, "div1": 2, "div2": 3, "div3": 4, "para": 5, "sent": 6, "word": 7}

# Term kinds that can carry a word property, and the kind they become once they do
PROPERTY_KINDS = {"TERM": "ATTR", "QUOTE": "QUOTE", "LEMMA": "LEMMA_ATTR"}


def with_property(group, word_property, value):
    """Rewrite a single-word term group so that each of its terms carries word_property=value.

    `love | light` becomes `love:pos:NOUN | light:pos:NOUN`, `lemma:love` becomes `lemma:love:pos:NOUN`
    and a quoted word, which stands for that exact form, becomes `"love:pos:NOUN"`, that form with it. Returns None if
    the group can't be broken down by a property, e.g. because it already specifies one.
    """
    rewritten = []
    for kind, token in group:
        if kind in ("OR", "NOT"):
            rewritten.append((kind, token))
        elif kind in PROPERTY_KINDS:
            word = f"{quoted_text(token) if kind == 'QUOTE' else token}:{word_property}:{value}"
            rewritten.append((PROPERTY_KINDS[kind], f'"{word}"' if kind == "QUOTE" else word))
        else:
            return None
    return rewritten


def term_properties(kind, token, names):
    """The word of a term of a query (None for a term of properties alone, pos:NOUN) and the (name, value) pairs of
    word properties it has (names: those of the database): love, [(pos, NOUN)] for love:pos:NOUN"""
    text = quoted_text(token) if kind == "QUOTE" else token
    pairs = attribute_term(text, names)
    return (None, pairs) if pairs else split_properties(text, names)


def has_properties(group, names):
    """Whether a term of a single-word group has word properties already, or is a lemma's in a group that excludes
    words: the index has no keys of its words with one more, or has the excluded words under its keys, so its hits
    are counted by value from the hits themselves (see counts_from_hits)"""
    kinds = [kind for kind, _ in group]
    if "NOT" in kinds and any(kind in ("LEMMA", "LEMMA_ATTR") for kind in kinds):
        return True
    return any(kind not in ("OR", "NOT") and term_properties(kind, token, names)[1] for kind, token in group)


def has_regex(group):
    """Whether a term of a single-word group is a regex (lov.*, lemma:.*ness): the index keys of its words with each
    value would take a scan of the index for each value (a pos tagset can have more than a thousand), so its hits are
    counted by value from the hits themselves (see counts_from_hits)"""
    return any(kind in ("TERM", "LEMMA") and _is_regex_pattern(token) for kind, token in group)


def with_value(group, word_property, value, names, ids):
    """The query of the hits of a single-word group whose word has word_property=value (ids: the ids of its values,
    see word_properties.value_ids), for a group whose hits are counted by value (see has_properties, has_regex): each
    term gets it (pos:NOUN:tag:NC, love:pos:NOUN:tag:NC), or has it instead of a regex of it (pos:ADJ for pos:A.*), but
    those with another value of it, which have no such hits; quoted terms stay quoted, exact forms, and the words the
    group excludes (NOT) as they are"""
    terms, excluded = [], []
    for kind, token in group:
        if excluded or kind == "NOT":
            excluded.append(token)
            continue
        if kind == "OR":
            continue
        word, pairs = term_properties(kind, token, names)
        has = dict(pairs).get(word_property)
        if has is None:
            pairs = pairs + [(word_property, value)]
        elif has != value and (has in ids or not _is_regex_pattern(has) or not re.fullmatch(has, value)):
            continue  # (as attribute_terms._value_mask reads values)
        parts = [word] if word is not None else []
        term = ":".join(parts + [f"{name}:{value if name == word_property else v}" for name, v in pairs])
        terms.append(f'"{term}"' if kind == "QUOTE" else term)
    return " ".join([" | ".join(terms)] + excluded)


def lemma_terms(db, group, names):
    """The terms of a single-word group as with_lemma gives them a lemma, and the words the group excludes (NOT said,
    or ""). For each term: which lemmas' hits it has (a function of their index keys; None for any), and what goes
    before and after the lemma. A term with a lemma has it instead of its own (lemma:aim.*:pos:VERB:
    lemma:aimer:pos:VERB, aime:lemma:aim.*: aime:lemma:aimer), a term of word properties alone in front (pos:VERB:
    lemma:aimer:pos:VERB), and other terms as a property of their word (aim.*:lemma:aimer, "aime:lemma:aimer"). None
    for a group with other terms (a range). names: those of term_names"""
    kinds = [kind for kind, _ in group]
    cut = kinds.index("NOT") if "NOT" in kinds else len(group)
    excluded = " ".join(token for _, token in group[cut:])
    terms = []
    for kind, token in group[:cut]:
        word, pairs = term_properties(kind, token, names) if kind in ("TERM", "ATTR", "QUOTE") else (None, [])
        own = dict(pairs).get(LEMMA)
        if kind in ("LEMMA", "LEMMA_ATTR"):  # (lemmas have no colon: see term_expansion._lemma_boundary_filter)
            lemmas = {":".join(key.split(":", 2)[:2]) for key in index_keys(db, [(kind, token)])}
            rest = token[token.index(":", len("lemma:")) :] if kind == "LEMMA_ATTR" else ""
            terms.append((lemmas.__contains__, "lemma:", rest))
        elif own is not None:  # (as word_properties.term_value_set reads it: as it is, or a regex matching it whole)
            term = ":".join([word] * (word is not None) + [f"{n}:{chr(0) if n == LEMMA else v}" for n, v in pairs])
            before, after = (f'"{term}"' if kind == "QUOTE" else term).split(chr(0), 1)
            lemma_of = lambda lemma, own=own: own == lemma[len("lemma:") :] or (  # noqa: E731
                _is_regex_pattern(own) and re.fullmatch(own, lemma[len("lemma:") :]) is not None
            )
            terms.append((lemma_of, before, after))
        elif kind == "ATTR" and attribute_term(token, names):
            terms.append((None, "lemma:", f":{token}"))
        elif kind in ("TERM", "ATTR"):
            terms.append((None, f"{token}:lemma:", ""))
        elif kind == "QUOTE":
            terms.append((None, f'"{quoted_text(token)}:lemma:', '"'))
        elif kind != "OR":
            return None
    return terms, excluded


def as_class(char):
    """A regex class of char, which the query syntax reads as part of a term: [.] for ., [\\^] for ^, and for a quote,
    a | or a space, which end terms, its code: [\\x7c] for |, [\\x20] for a space"""
    if char in "^[]\\":
        return f"[\\{char}]"
    return f"[\\x{ord(char):02x}]" if char in '"| ' else f"[{char}]"


def with_lemma(terms, lemma):
    """The query of the hits of a single-word group whose word has lemma (its index key, lemma:aimer), from the terms
    of the group and the words it excludes, as lemma_terms gives them (None if it has no such query): each term with
    the lemma, but terms of a lemma without its hits, and the words excluded as they are. A lemma with characters the
    query syntax would read otherwise (as a regex's, or ending terms) has each as a regex class of it, which matches
    the lemmas as they are (lemma:i[.]e for i.e, lemma:feeling[\\x7c]feel for feeling|feel, lemma:νῦν[\\x20]δή for
    νῦν δή). None for a lemma with a colon or another space than " ", which no lemma has"""
    word = lemma[len("lemma:") :]
    if terms is None or re.search(r"[^\S ]|:", word):
        return None
    terms, excluded = terms
    word = re.sub(r'[.^$*+?{}()[\]\\|" ]', lambda match: as_class(match[0]), word)
    with_it = [f"{before}{word}{after}" for has, before, after in terms if has is None or has(lemma)]
    if not with_it:
        return None
    return " ".join([" | ".join(dict.fromkeys(with_it))] + ([excluded] if excluded else []))


def counts_from_hits(db, request, group, word_property, values, names):
    """The hits of the query (a single-word group, in the metadata corpus if any) whose word has each of values of
    word_property, counted from its hits, as the counts of get_word_property_count give them. Not those of words
    without it, whose value is empty: no query finds them (am.*:pos:), and a database may list that value too"""
    if word_property not in names:
        return []
    hits = db.query(request.q, request["method"], request["arg"], raw_results=True, **request.metadata)
    counts = value_counts(db.path, hits.read_array(), word_property)
    ids = value_ids(db.path, word_property)
    return [
        {"label": value, "count": int(counts[ids[value]]), "q": with_value(group, word_property, value, names, ids)}
        for value in values
        if value and value in ids and counts[ids[value]] > 0
    ]


def index_keys(db, group):
    """Return the index keys a single-word term group expands to.

    Such a group resolves to a set of index keys — one per matching form — whose stored hit
    buffers we can count directly, so no search is needed.
    """
    # Reuse the search's own expansion so the keys — and therefore the counts — are identical.
    expanded = io.StringIO()
    expand_query_not(
        [group],
        f"{db.path}/frequencies/normalized_word_frequencies",
        expanded,
        db.locals.ascii_conversion,
        db.locals["lowercase_index"],
        db.locals["flatten_ligatures"],
    )
    return [key for key in expanded.getvalue().split("\n") if key]


def count_hits(txn, keys, overflow_words, db_path, corpus):
    """Count the hits stored under `keys`, restricted to the objects of `corpus` when there is one (their hits made
    into rows, with the ids of their sentences, to find those in it).

    Each key holds the hits for one word form, so the forms are disjoint and the counts add up
    the same way the search's merge of those arrays would.
    """
    count = 0
    for key in keys:
        if corpus is None:
            # No metadata filter: the hit count is the number the stored value starts with,
            # so we never have to materialize the array.
            if key in overflow_words:
                path = os.path.join(db_path, OVERFLOW_DIR, overflow_name(key))
                try:
                    count += overflow_count(path)
                except OSError:
                    pass
            else:
                buffer = txn.get(key.encode("utf8"))
                if buffer is not None:
                    count += stored_count(buffer)
            continue
        word_array = get_word_array(txn, key, overflow_words, db_path)
        if len(word_array):
            count += len(filter_philo_ids(corpus, rows(word_array, tables(db_path)[1])))
    return count


def has_metadata(metadata):
    """Mirror DB.query's test for whether any metadata field is actually set."""
    for value in metadata.values():
        if isinstance(value, str):
            if not value:
                continue
            value = [value]
        if any(v for v in value):
            return True
    return False


def get_corpus(db, request):
    """Resolve the metadata filter to a corpus once, shared by every property value.

    Returns (corpus, empty): `corpus` holds the object ids of the corpus, or is None when no metadata is set,
    and `empty` is True when the metadata matches nothing, in which case every count is 0.
    """
    if not has_metadata(request.metadata):
        return None, False
    # Querying with an empty query string returns the metadata corpus itself. DB.query hashes
    # the metadata before the query string, so this is the same cached corpus file that the
    # per-property queries would each have rebuilt.
    corpus = db.query("", request["method"], request["arg"], raw_results=True, **request.metadata)
    corpus.finish()
    if len(corpus) == 0 or not getattr(corpus, "filename", None):
        return None, True
    # Read from the file the HitList has open: by name, the hitlist cleanup could remove it while we count
    return corpus.read_array(), False


def counts_from_index(db, request, group, word_property, values):
    """The hits of the query (a single-word group of words without properties, in the metadata corpus if any) whose
    word has each of values of word_property, as the counts of get_word_property_count give them"""
    word_property_count = []
    groups = {value: with_property(group, word_property, value) for value in values}

    # Counting hits per property value needs no search: the count is the number each key's stored
    # value starts with, optionally filtered against the metadata corpus.
    corpus, empty_corpus = get_corpus(db, request)
    if not empty_corpus and None not in groups.values():
        keys = {value: index_keys(db, group) for value, group in groups.items()}
        overflow_words = db.locals.overflow_words
        with lmdb_env(index_path(db.path)) as env, env.begin(buffers=True) as txn:
            for value, group in groups.items():
                query = " ".join(token for _, token in group)
                try:
                    count = count_hits(txn, keys[value], overflow_words, db.path, corpus)
                except Exception as e:
                    print(f"Exception occurred during processing {query}: {e}", file=sys.stderr)
                    continue
                if count > 0:
                    word_property_count.append({"label": value, "count": count, "q": query})
    return word_property_count


def get_word_property_count(request, config):
    """Get word property count"""
    db = DB(config.db_path + "/data/")
    results = {"query": dict([i for i in request]), "results": []}

    # Word properties describe single words: the words of a multi-word query each have their own
    split = split_terms(group_terms(parse_query(request.q, query_patterns=db.locals.query_patterns)))
    if len(split) != 1:
        return results

    word_property_count = []
    if request.word_property != "lemma":
        # Get all word properties from config
        if request.word_property not in config.word_attributes:
            raise BadRequest(f"{request.word_property!r} is no word property of this database")
        possible_word_properties = config.word_attributes[request.word_property]
        names = term_names(db.path)
        if has_properties(split[0], names) or (has_regex(split[0]) and request.word_property in names):
            word_property_count = counts_from_hits(
                db, request, split[0], request.word_property, possible_word_properties, names
            )
        else:
            word_property_count = counts_from_index(
                db, request, split[0], request.word_property, possible_word_properties
            )
    else:
        # Get all lemmas
        if not os.path.exists(f"{config.db_path}/data/lemmas.lmdb"):
            raise BadRequest("This database has no lemmas")
        hits = db.query(
            request.q,
            request["method"],
            request["arg"],
            raw_results=True,
            raw_bytes=True,
            **request.metadata,
        )
        lemma_count = {}
        total_count_per_lemma = {}
        with lmdb_env(f"{config.db_path}/data/lemmas.lmdb") as lemma_db_env, lemma_db_env.begin() as txn:
            for hit in hits:
                lemma = txn.get(hit)
                if lemma is not None:  # some hits may not have corresponding lemmas
                    lemma = lemma.decode("utf8")
                    if lemma in lemma_count:
                        lemma_count[lemma] += 1
                    else:
                        lemma_count[lemma] = 1
        # Each lemma's query of its hits, when there is one (see with_lemma): the clients link to it, else not
        terms = lemma_terms(db, split[0], term_names(db.path))
        word_property_count = []
        for k, v in lemma_count.items():
            result = {"label": k.replace("lemma:", ""), "count": v}
            query = with_lemma(terms, k)
            if query:
                result["q"] = query
            word_property_count.append(result)

    word_property_count.sort(key=lambda x: x["count"], reverse=True)
    results["results"] = word_property_count
    return results
