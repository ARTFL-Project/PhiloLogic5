#!/var/lib/philologic5/philologic_env/bin/python3
"""Find similar words to query term."""


import hashlib
import os

from Levenshtein import distance, ratio
from philologic.runtime.attribute_terms import attribute_term
from philologic.runtime.Query import get_word_groups, rewrite_terms_file, split_terms
from philologic.runtime.QuerySyntax import group_terms, parse_query
from philologic.runtime.word_properties import property_names
from unidecode import unidecode


def get_query_groups(db, request):
    """The groups of the query, as the search sees them (see split_terms)."""
    words = request["q"].replace('"', "")
    return split_terms(group_terms(parse_query(words, query_patterns=db.locals.query_patterns)))


def group_tokens(group):
    """The tokens of a query group that words must match (not its OR, nor the NOT filter and what follows)."""
    tokens = []
    for kind, token in group:
        if kind == "NOT":
            break
        if kind != "OR":
            tokens.append(token.replace('"', ""))
    return tokens


def group_exclusion(group):
    """A query group's NOT filter, as written (" NOT a | b"), or "": similar words are filtered as the query's are."""
    kinds = [kind for kind, _ in group]
    if "NOT" not in kinds:
        return ""
    return " " + " ".join(token for _, token in group[kinds.index("NOT"):])


def get_all_words(db, request, query_groups):
    """The words of each query group, normalized as in the word frequencies: those it expands to, or for a group
    that expands to none, as a misspelled word does, its own tokens; its terms of word properties alone (pos:ADJ) as
    they are, which have no spelling to be near."""
    words = request["q"].replace('"', "")
    hits = db.query(words)
    hits.finish()
    terms_file = f"{hits.filename}.terms"
    if not os.path.exists(terms_file):  # removed by the hitlist cleanup, from a cached search
        rewrite_terms_file(db, words, hits.filename)
    names = property_names(db.path)
    word_groups = []
    for group, expanded in zip(query_groups, get_word_groups(terms_file)):
        normalized_group = []
        for word in expanded or group_tokens(group):
            if attribute_term(word, names):
                normalized_group.append(word)
                continue
            word = word.lower()
            if db.locals.ascii_conversion is True:
                word = unidecode(word)
            normalized_group.append(word)
        word_groups.append(normalized_group)
    return word_groups


def similarity_test(request):
    """The test of whether a word is similar to one of the query: at most approximate_letters letters changed, added or
    dropped, or for the clients and links from before it, a ratio of at least approximate_ratio, where a changed letter
    counts as one dropped and one added."""
    if request.approximate_letters:
        letters = request.approximate_letters
        return lambda query_word, word: distance(query_word, word, score_cutoff=letters) <= letters
    minimum = float(request.approximate_ratio)
    return lambda query_word, word: ratio(query_word, word) >= minimum


def find_similar_words(db, config, request):
    """The query with each word replaced by the words of the database similar to it (see similarity_test)."""
    # Check if lookup is cached
    hashed_query = hashlib.sha256()
    hashed_query.update(request["q"].encode("utf8"))
    if request.approximate_letters:
        hashed_query.update(f" letters:{request.approximate_letters}".encode("utf8"))
    else:
        hashed_query.update(str(request.approximate_ratio).encode("utf8"))
    approximate_filename = os.path.join(db.hitlist_dir, f"{hashed_query.hexdigest()}.approximate_terms")
    if os.path.isfile(approximate_filename):
        with open(approximate_filename, encoding="utf8") as fh:
            approximate_terms = fh.read().strip()
        if approximate_terms:  # an empty one is from an earlier version, which could lose every query group
            return approximate_terms
    query_groups = get_query_groups(db, request)
    word_groups = get_all_words(db, request, query_groups)
    file_path = os.path.join(config.db_path, "data/frequencies/normalized_word_frequencies")
    # A group's terms of word properties alone are kept as they are, its words get their similar words
    names = property_names(db.path)
    new_query_groups = [{word for word in group if attribute_term(word, names)} for group in word_groups]
    word_groups = [[word for word in group if not attribute_term(word, names)] for group in word_groups]
    is_similar = similarity_test(request)
    with open(file_path, encoding="utf8") as fh:
        for line in fh:
            line = line.strip()
            try:
                normalized_word, regular_word = line.split("\t")
                for pos, word_group in enumerate(word_groups):
                    for query_word in word_group:
                        if is_similar(query_word, normalized_word):
                            new_query_groups[pos].add(f'"{regular_word}"')
            except ValueError:
                pass
    # A group with no similar word keeps its own tokens, which find nothing: dropping it would change the query, or
    # leave none, which would be a search for everything.
    new_query = " ".join(
        (" | ".join(sorted(similar)) if similar else " | ".join(group_tokens(group))) + group_exclusion(group)
        for group, similar in zip(query_groups, new_query_groups)
    ) or request["q"]
    with open(approximate_filename, "w", encoding="utf8") as cached_file:
        cached_file.write(new_query)
    return new_query
