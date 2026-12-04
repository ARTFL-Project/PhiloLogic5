"""DB class containing many niceties to retrieve data from SQL"""
#!/var/lib/philologic5/philologic_env/bin/python3


import hashlib
import os
import sqlite3
import struct
from functools import partial

from philologic.Config import DB_LOCALS_DEFAULTS, DB_LOCALS_HEADER, Config
from philologic.runtime import HitList, MetadataQuery, Query, QuerySyntax
from philologic.runtime.exceptions import BadRequest, NotFound
from philologic.runtime.HitList import claim_hitlist
from philologic.runtime.hitlist_dir import get_hitlist_dir
from philologic.runtime.HitWrapper import HitWrapper, PageWrapper
from philologic.runtime.sql_validation import validate_column

LEVEL_MAP = {"doc": 1, "div1": 2, "div2": 3, "div3": 4, "para": 5, "sent": 6}


def hit_to_string(hit, width):
    """Convert Philo hit to a string"""
    if isinstance(hit, sqlite3.Row):
        hit = hit["philo_id"]
    if isinstance(hit, str):
        hit = list(map(int, hit.strip().split(" ")))
    if isinstance(hit, int):
        hit = [hit]
    if len(hit) > width:
        hit = hit[:width]
    pad = width - len(hit)
    hit_string = " ".join(map(str, hit))
    hit_string += "".join(" 0" for _ in range(pad))
    return hit_string


class DB:
    """Main class to access SQL data"""

    def __init__(self, dbpath, width=7, cached=True):
        """Disabling cache allows to use multiple DB objects in the same script
        without running into collisions"""
        self.path = dbpath
        self.width = width
        self.locals = Config(dbpath + "/db.locals.py", DB_LOCALS_DEFAULTS, DB_LOCALS_HEADER)
        self.cached = cached
        self.dbh = sqlite3.connect(self.path + "/toms.db")
        self.dbh.text_factory = str
        self.dbh.row_factory = sqlite3.Row
        self._row_cache = {}

    @property
    def hitlist_dir(self):
        """Where this database's hitlists go (see philologic.runtime.hitlist_dir)"""
        return get_hitlist_dir(self.path, self.locals)

    def __getitem__(self, item):
        """The text object (or page, if width is 9) whose philo_id is item, a string, list or int. Raises BadRequest
        if item is no philo_id, NotFound if there is no such object."""
        try:
            hit_s = hit_to_string(item, self.width)
        except ValueError:
            raise BadRequest(f"Invalid philo_id: {item!r}") from None
        if self.width != 9:  # verify this isn't a page id
            row = self.get_id_lowlevel(hit_s)
            if row is None:
                raise NotFound(f"No text object {hit_s}")
            hit = [int(x) for x in row["philo_id"].split(" ")]
            return HitWrapper(hit, self)
        hit = [int(x) for x in hit_s.split(" ")]
        if not self.get_page(hit):  # its text was read from the empty bytes of no page (a 500)
            raise NotFound(f"No page {hit_s}")
        return PageWrapper(hit, self)

    def get_id_lowlevel(self, item):
        """Retrieve text object metadata"""
        hit_s = hit_to_string(item, self.width)
        if hit_s in self._row_cache:
            return self._row_cache[hit_s]
        c = self.dbh.cursor()
        c.execute("SELECT * FROM toms WHERE philo_id=? LIMIT 1;", (hit_s,))
        return c.fetchone()

    def prefetch_rows(self, philo_id_strings):
        """Batch-fetch toms rows into cache. Accepts a list of philo_id strings."""
        if not philo_id_strings:
            return
        c = self.dbh.cursor()
        c.execute("CREATE TEMP TABLE IF NOT EXISTS _prefetch (philo_id TEXT)")
        c.executemany("INSERT INTO _prefetch VALUES (?)", [(s,) for s in philo_id_strings])
        c.execute("SELECT toms.* FROM toms INNER JOIN _prefetch ON toms.philo_id = _prefetch.philo_id")
        for row in c:
            self._row_cache[row["philo_id"]] = row
        c.execute("DROP TABLE _prefetch")

    def prefetch_hits(self, hits, start, end):
        """Pre-fetch all toms rows needed for a hitlist page slice in one batch query."""
        if not hasattr(hits, "filename"):
            return
        hits.wait_for(end)  # the hits of the page, which a search may not have found yet
        needed_levels = {1}  # always need doc level
        for f_type in self.locals["metadata_types"].values():
            if f_type in LEVEL_MAP:
                needed_levels.add(LEVEL_MAP[f_type])
            elif f_type == "div":
                needed_levels.update((2, 3, 4))

        hit_count = min(end, len(hits)) - max(start - 1, 0)
        if hit_count <= 0:
            return

        offset_bytes = hits.hitsize * (start - 1)
        raw_data = hits.read_data(offset_bytes, hits.hitsize * hit_count)
        raw_hits = [
            struct.unpack(hits.format, raw_data[i * hits.hitsize : (i + 1) * hits.hitsize])
            for i in range(len(raw_data) // hits.hitsize)
        ]

        unique_ids = set()
        for raw in raw_hits:
            for level in needed_levels:
                unique_ids.add(hit_to_string(raw[:level], self.width))

        self.prefetch_rows(list(unique_ids))

    def get_page(self, item):
        """Retrieve page data"""
        page_id_s = " ".join(str(s) for s in item)
        c = self.dbh.cursor()
        try:
            c.execute("SELECT * FROM pages WHERE philo_id=? LIMIT 1;", (page_id_s,))
            return c.fetchone()
        except sqlite3.OperationalError:
            return ""

    def get_line(self, byte_offset, doc_id):
        """The line of a document around a byte offset. Its bytes are stored as text: compared as numbers (as text,
        "99" is after "100")."""
        c = self.dbh.cursor()
        try:
            c.execute(
                "SELECT * FROM lines WHERE doc_id=? and CAST(start_byte AS INTEGER) < ? "
                "and CAST(end_byte AS INTEGER) > ? LIMIT 1",
                (doc_id, byte_offset, byte_offset),
            )
            return c.fetchone()
        except sqlite3.OperationalError:
            return ""

    def get_all(
        self, philo_type="doc", sort_order=["rowid"], raw_results=False
    ):  # pylint: disable=dangerous-default-value
        """get all objects of type philo_type"""
        hash = hashlib.sha1()
        hash.update(self.path.encode("utf8"))
        hash.update(philo_type.encode("utf8"))
        all_hash = hash.hexdigest()
        all_file = os.path.join(self.hitlist_dir, all_hash + ".hitlist")
        if philo_type == "div":
            param_dicts = [{"philo_type": ['"div1"|"div2"|"div3"']}]
        else:
            param_dicts = [{"philo_type": ['"%s"' % philo_type]}]
        # write out the corpus file
        produce = partial(
            MetadataQuery.metadata_query,
            self,
            all_file,
            param_dicts,
            sort_order,
            raw_results=raw_results,
            ascii_conversion=self.locals.ascii_conversion,
        )
        with claim_hitlist(all_file) as lock:
            if lock is not None:
                return produce(lock=lock)
        return HitList.HitList(
            all_file,
            0,
            self,
            sort_order=sort_order,
            raw=raw_results,
            ascii_conversion=self.locals.ascii_conversion,
            produce=produce,
        )

    def query(
        self,
        qs="",
        method="",
        method_arg="",
        limit="",
        sort_order=["rowid"],
        raw_results=False,
        raw_bytes=False,
        get_word_count_field=None,
        **metadata,
    ):  # pylint: disable=dangerous-default-value
        """query the PhiloLogic database"""
        if qs:
            grouped = QuerySyntax.group_terms(QuerySyntax.parse_query(qs, query_patterns=self.locals.query_patterns))
            Query.check_phrases(grouped)
            Query.check_parentheses(grouped)
            Query.check_method(Query.split_terms(grouped), method, method_arg, Query.phrase_lengths(grouped))
        if isinstance(limit, str):
            try:
                limit = int(limit)
            except (TypeError, ValueError):
                limit = 10000000

        hash = hashlib.sha1()
        hash.update(self.path.encode("utf8"))
        has_metadata = False
        corpus_file = None

        for key, value in metadata.items():
            if isinstance(value, str):
                if value == "":
                    pass
                else:
                    value = [value]
                    metadata[key] = value
            value = [v for v in value if v]
            if value:
                has_metadata = True
                key_value = "%s=%s" % (key, "|".join(value))
                hash.update(key_value.encode("utf8"))
        if get_word_count_field is not None:
            return MetadataQuery.metadata_total_word_count_query(
                self, metadata, get_word_count_field, ascii_conversion=self.locals.ascii_conversion
            )
        if has_metadata:
            corpus_hash = hash.hexdigest()
            corpus_file = os.path.join(self.hitlist_dir, corpus_hash + ".hitlist")

            # before we query, we need to figure out what type each parameter belongs to,
            # and sort them into a list of dictionaries, one for each type.
            metadata_dicts = [{} for level in self.locals["metadata_hierarchy"]]
            for k, v in list(metadata.items()):
                for i, params in enumerate(self.locals["metadata_hierarchy"]):
                    if v and (k in params):
                        metadata_dicts[i][k] = v
                        if k in self.locals["metadata_types"]:
                            this_type = self.locals["metadata_types"][k]
                            if this_type == "div":
                                metadata_dicts[i]["philo_type"] = ['"div"|"div1"|"div2"|"div3"']
                            else:
                                metadata_dicts[i]["philo_type"] = ['"%s"' % self.locals["metadata_types"][k]]
            metadata_dicts = [d for d in metadata_dicts if d]
            if "philo_id" in metadata:
                if metadata_dicts:
                    metadata_dicts[-1]["philo_id"] = metadata["philo_id"]
                else:
                    metadata_dicts.append({"philo_id": metadata["philo_id"]})
            produce = partial(
                MetadataQuery.metadata_query,
                self,
                corpus_file,
                metadata_dicts,
                sort_order,
                raw_results=raw_results,
                ascii_conversion=self.locals.ascii_conversion,
            )
            with claim_hitlist(corpus_file) as lock:
                if lock is not None:  # this means it contains a word query too
                    corpus = produce(lock=lock)
            if lock is None:  # no word query here
                if sort_order == ["rowid"]:
                    sort_order = None
                corpus = HitList.HitList(
                    corpus_file,
                    0,
                    self,
                    sort_order=sort_order,
                    raw=raw_results,
                    raw_bytes=raw_bytes,
                    ascii_conversion=self.locals.ascii_conversion,
                    produce=produce,
                )
                corpus.finish()
            if len(corpus) == 0:
                return corpus
        else:
            corpus = None
        if qs:
            # The search filters its hits against the corpus's object ids, read here from the file its HitList has
            # open: by name, the hitlist cleanup could remove the corpus before or while the search reads it.
            corpus_ids = corpus.read_array() if corpus is not None else None
            hash.update(qs.encode("utf8"))
            hash.update(method.encode("utf8"))
            hash.update(str(method_arg).encode("utf8"))
            hash.update(str(limit).encode("utf8"))
            # Sorted by fields of documents, the search writes its hits sorted, as they are found: a hitlist of its own
            doc_sort = None
            if sort_order and HitList.sorts_documents(sort_order, self.locals["metadata_types"]):
                doc_sort = [validate_column(field, self) for field in sort_order]
                hash.update(f"sorted by {','.join(doc_sort)}".encode("utf8"))
                sort_order = None
            search_hash = hash.hexdigest()
            search_file = os.path.join(self.hitlist_dir, search_hash + ".hitlist")
            if sort_order == ["rowid"]:
                sort_order = None
            with claim_hitlist(search_file) as lock:
                if lock is not None:
                    return Query.query(
                        self,
                        qs,
                        corpus=corpus_ids,
                        method=method,
                        method_arg=method_arg,
                        filename=search_file,
                        sort_order=sort_order,
                        raw_results=raw_results,
                        raw_bytes=raw_bytes,
                        ascii_conversion=self.locals.ascii_conversion,
                        lock=lock,
                        doc_sort=doc_sort,
                    )
            parsed = QuerySyntax.parse_query(qs, query_patterns=self.locals.query_patterns)
            grouped = QuerySyntax.group_terms(parsed)
            split = Query.split_terms(grouped)
            return HitList.HitList(
                search_file,
                Query.words_per_hit(method, split),
                self,
                sort_order=sort_order,
                raw=raw_results,
                raw_bytes=raw_bytes,
                ascii_conversion=self.locals.ascii_conversion,
                produce=partial(
                    Query.start_search,
                    self,
                    qs,
                    search_file,
                    corpus=corpus_ids,
                    method=method,
                    method_arg=method_arg,
                    doc_sort=doc_sort,
                ),
            )
        if corpus:
            return corpus
        return self.get_all(self.locals["default_object_level"], sort_order)


if __name__ == "__main__":
    import sys

    path = sys.argv[1]
    db = DB(path)
    terms = sys.argv[2:]
    hits = db.query(" ".join(terms), "proxy", "0", **{"philo_type": ""})
    hits.finish()
    print(len(hits))
