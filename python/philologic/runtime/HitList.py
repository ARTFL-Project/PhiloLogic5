#!/var/lib/philologic5/philologic_env/bin/python3

import fcntl
import os
import sqlite3
import struct
import threading
import time
from contextlib import contextmanager

import numpy as np
from unidecode import unidecode

from .exceptions import BadRequest
from .HitWrapper import HitWrapper
from .sql_validation import validate_column, validate_philo_type

obj_dict = {"doc": 1, "div1": 2, "div2": 3, "div3": 4, "para": 5, "sent": 6, "word": 7}

FAILED = "failed\n"  # the .done flag of a hitlist whose production failed (see fail_hitlist)
REFUSED = "refused\n"  # the first line of the .done flag of a hitlist whose search was stopped, then why


class HitlistFailed(Exception):
    """The search or metadata query producing a hitlist failed, so what it holds is not its result."""


class TooManyResults(BadRequest):
    """A search stopped before its hits took more disk space than they may (see HitlistWriter). The readers of its
    hitlist raise it too, saying why, which the web app tells the user (see refuse_hitlist)."""


class HitlistWriter:
    """The file a search writes its hits to (file, open), which stops it, raising TooManyResults, before they take more
    than limit bytes (if not None), or more than the disk has left. A hit takes hit_bytes."""

    def __init__(self, file, limit=None, hit_bytes=36):
        self.file = file
        self.name = getattr(file, "name", None)
        self.limit = limit
        self.hit_bytes = hit_bytes
        self.written = 0

    def write(self, data):
        with memoryview(data) as view:
            self.written += view.nbytes
        if self.limit is not None and self.written > self.limit:
            raise TooManyResults(
                f"it finds more than {_in_words(self.limit // self.hit_bytes)} results, too many to keep. Narrow it "
                "down: rarer words, a shorter distance, or fewer texts"
            )
        if self.written > _disk_left(self.file.fileno()):
            raise TooManyResults(
                "its results would take more disk space than the server has left. Narrow it down, or try again later"
            )
        return self.file.write(data)

    def flush(self):
        self.file.flush()

    def tell(self):
        return self.file.tell()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.file.close()


def hitlist_writer(filename, limit=None, hit_bytes=36):
    """The HitlistWriter of the hitlist at filename, created (or emptied)"""
    return HitlistWriter(open(filename, "wb"), limit, hit_bytes)


def _disk_left(fd):
    """The bytes left (to its user) on the disk of the file open as fd"""
    disk = os.fstatvfs(fd)
    return disk.f_bavail * disk.f_frsize


def _in_words(n):
    """n as a reader takes it in at once: 166 million rather than 166,666,666"""
    return f"{n // 10**6:,} million" if n >= 10**6 else f"{n:,}"


def sort_key(value, ascii_conversion):
    """Sort key of a metadata value: numbers in numeric order, then text regardless of case (and of accents with
    ascii_conversion), then missing values."""
    if value is None or value == "":
        return (2, "")
    if isinstance(value, (int, float)):
        return (0, value)
    value = str(value)
    return (1, (unidecode(value) if ascii_conversion else value).casefold())


def sort_ranks(values, ascii_conversion):
    """The rank of each of the metadata values (missing ones aside) in the order sort_key sorts them: values sorting
    alike share a rank."""
    keys = {value: sort_key(value, ascii_conversion) for value in set(values) if value not in (None, "")}
    key_rank = {key: rank for rank, key in enumerate(sorted(set(keys.values())))}
    return {value: key_rank[key] for value, key in keys.items()}


def _id_keys(ids, depth):
    """The first `depth` columns of rows of object ids, as byte strings that compare like the id tuples."""
    return np.ascontiguousarray(ids[:, :depth], dtype=">u4").view(f"S{4 * depth}").ravel()


def _field_types(sort_order, metadata_types):
    """The object types each of the sort_order fields describes (a div field, those of every div level)"""
    return [{"div1", "div2", "div3"} if metadata_types[f] == "div" else {metadata_types[f]} for f in sort_order]


def _objects_in_sort_order(cursor, sort_order, field_types, ascii_conversion, columns=()):
    """The objects of the types sort_order fields describe (toms rows in load order, with their columns too), their
    ids (rows of 7), their depths, and their order sorted by their sort keys (stable: those that sort alike in load
    order). An object's value for a field is that of the deepest object of the field's type containing it which has
    one (see sort_hits)."""
    philo_types = sorted(validate_philo_type(t) for t in set().union(*field_types))
    cursor.execute(
        f"select philo_id, philo_type, {', '.join(list(sort_order) + list(columns))} from toms "
        f"where philo_type in ({', '.join('?' for _ in philo_types)}) order by rowid",
        philo_types,
    )
    rows = cursor.fetchall()
    object_ids = np.array([[int(i) for i in row["philo_id"].split()[:7]] for row in rows], dtype=np.uint32)
    object_ids = object_ids.reshape(-1, 7)
    depths = np.array([obj_dict[row["philo_type"]] for row in rows])

    missing = sort_key(None, ascii_conversion)
    keys_by_id = {}  # object id -> its sort keys, with the ones it lacks taken from the objects containing it
    object_keys = [None] * len(rows)
    id_lists = object_ids.tolist()
    for i in np.argsort(depths, kind="stable").tolist():  # containing objects first
        row = rows[i]
        philo_id = tuple(id_lists[i][: depths[i]])
        keys = [
            sort_key(row[f], ascii_conversion) if row["philo_type"] in types else missing
            for f, types in zip(sort_order, field_types)
        ]
        if missing in keys:
            for d in range(len(philo_id) - 1, 0, -1):  # the deepest containing object, its keys inherited already
                parent = keys_by_id.get(philo_id[:d])
                if parent is not None:
                    keys = [p if k == missing else k for k, p in zip(keys, parent)]
                    break
        keys_by_id[philo_id] = object_keys[i] = keys
    return rows, object_ids, depths, sorted(range(len(rows)), key=object_keys.__getitem__)


def sort_hits(hits, dbh, sort_order, ascii_conversion):
    """Order of hits (rows of object ids) sorted by the sort_order metadata of the objects containing them.

    Sort fields describe one object type (e.g. doc for author and title), so rather than hits, we sort those
    objects, then give each hit the rank of the deepest one containing it. Ties, and hits within an object, keep
    their load order; hits in no such object come last.

    Like HitWrapper, a hit's value for a field is that of the deepest object of the field's type containing it
    which has one: a div3 without a head shows its div2's or div1's, so it is sorted by that value too.
    """
    rows, object_ids, depths, object_order = _objects_in_sort_order(
        dbh.dbh.cursor(), sort_order, _field_types(sort_order, dbh.locals["metadata_types"]), ascii_conversion
    )
    object_ranks = np.empty(len(rows), dtype=np.int64)
    object_ranks[object_order] = np.arange(len(rows))

    ranks = np.full(len(hits), len(rows), dtype=np.int64)
    unranked = np.ones(len(hits), dtype=bool)
    for depth in sorted(set(depths.tolist()), reverse=True):  # the deepest object containing a hit decides
        at_depth = depths == depth
        keys = _id_keys(object_ids[at_depth], depth)
        by_key = np.argsort(keys)
        keys, ranks_at_depth = keys[by_key], object_ranks[at_depth][by_key]
        hit_keys = _id_keys(hits, depth)
        found = np.minimum(np.searchsorted(keys, hit_keys), len(keys) - 1)
        matched = unranked & (keys[found] == hit_keys)
        ranks[matched] = ranks_at_depth[found[matched]]
        unranked &= ~matched
    return np.argsort(ranks, kind="stable")


def sorts_documents(sort_order, metadata_types):
    """Whether hits sorted by sort_order are those of each document in turn, the documents sorted: whether its fields
    all describe documents (as author and title do). A search can then write its hits sorted (see
    docs_in_sort_order) rather than have them sorted once all are found."""
    return bool(sort_order) and all(metadata_types.get(field) == "doc" for field in sort_order)


_docs_in_sort_order = {}  # (toms.db, its identity, sort_order, ascii_conversion) -> docs_in_sort_order's
_docs_lock = threading.Lock()


def docs_in_sort_order(db_path, sort_order, ascii_conversion):
    """The ids of the documents of the database at db_path (its data directory), sorted by sort_order, fields of
    documents (see sorts_documents), as sort_hits sorts them, and their number of words, if toms has them (else
    None). The hits of a search sorted by sort_order are those of each of them in turn: those of documents without a
    row of their own come last (see sort_hits). Kept for the next search, for as long as toms.db is the same file."""
    path = os.path.join(db_path, "toms.db")
    key = (path, _file_identity(path), tuple(sort_order), ascii_conversion)
    with _docs_lock:
        if key in _docs_in_sort_order:
            return _docs_in_sort_order[key]
    connection = sqlite3.connect(path)
    try:
        connection.row_factory = sqlite3.Row
        cursor = connection.cursor()
        has_counts = "word_count" in {row[1] for row in cursor.execute("pragma table_info(toms)")}
        rows, object_ids, _, order = _objects_in_sort_order(
            cursor, sort_order, [{"doc"}] * len(sort_order), ascii_conversion, ("word_count",) if has_counts else ()
        )
    finally:
        connection.close()
    docs = np.ascontiguousarray(object_ids[order, 0])
    word_counts = None
    if has_counts:
        word_counts = np.array([_whole_number(rows[i]["word_count"]) for i in order], dtype=np.int64)
    if _file_identity(path) == key[1]:  # (not replaced while read: then kept for the next search)
        with _docs_lock:
            for old in [k for k in _docs_in_sort_order if k[0] == path and k[1] != key[1]]:  # of a toms.db replaced
                del _docs_in_sort_order[old]
            _docs_in_sort_order[key] = (docs, word_counts)
    return docs, word_counts


def _file_identity(path):
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _whole_number(value):
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def open_sorted_hitlist(hitlist, dbh, sort_order, ascii_conversion):
    """Open a copy of a complete hitlist with its hits sorted by sort_order, sorting them unless done already.
    It is written whole under a temporary name, so readers only ever see it complete. Returns its path and file."""
    path = f"{hitlist.filename}.sorted.{','.join(sort_order)}"
    while True:
        try:
            return path, open(path, "rb")
        except FileNotFoundError:  # not sorted yet, or removed by the hitlist cleanup
            hits = hitlist.read_array()
            tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
            hits[sort_hits(hits, dbh, sort_order, ascii_conversion)].tofile(tmp)
            os.replace(tmp, path)


class HitlistClaim:
    """The right to produce a hitlist: an exclusive flock on it, held until finish_hitlist() writes its .done flag."""

    def __init__(self, fd):
        self.fd = fd
        self.handed_over = False
        self._lock = threading.Lock()

    def hand_over(self):
        """Record that a producer now owns the claim and will finish_hitlist() it on every path, so that the claimer
        failing afterwards (e.g. while building its HitList) no longer undoes it under the producer."""
        self.handed_over = True

    def release(self):
        # The claimer and its producer thread can both get here: close the descriptor only once, since closing it
        # again could close a file another thread has just opened under the same number.
        with self._lock:
            fd, self.fd = self.fd, None
        if fd is not None:
            os.close(fd)


def _create_locked(filename):
    """Create filename with its flock already held, so that no other claimer ever sees it unlocked. Returns the file
    descriptor, or None if filename already exists."""
    tmp = f"{filename}.{os.urandom(8).hex()}.claim"
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)  # nobody else knows tmp, so this never waits
        os.link(tmp, filename)
        return fd
    except FileExistsError:
        os.close(fd)
        return None
    except OSError:  # no hard links on this filesystem: create it in place, where it is briefly visible unlocked
        os.close(fd)
        try:
            fd = os.open(filename, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
        except FileExistsError:
            return None
        fcntl.flock(fd, fcntl.LOCK_EX)
        return fd
    except BaseException:
        os.close(fd)
        raise
    finally:
        os.remove(tmp)


def _replace_locked(filename):
    """Replace filename with a new, empty file with its flock already held. Returns the file descriptor."""
    tmp = f"{filename}.{os.urandom(8).hex()}.claim"
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)  # nobody else knows tmp, so this never waits
        os.replace(tmp, filename)
        return fd
    except BaseException:
        os.close(fd)
        try:
            os.remove(tmp)
        except FileNotFoundError:
            pass
        raise


def _same_file(fd, path):
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return False
    fst = os.fstat(fd)
    return (st.st_dev, st.st_ino) == (fst.st_dev, fst.st_ino)


@contextmanager
def claim_hitlist(filename):
    """Try to become the producer of a hitlist file.

    Yields a HitlistClaim if the caller must produce the hitlist, None if it is done or being produced. The claim
    holds an exclusive flock on the hitlist, which the producer keeps until finish_hitlist() has written the .done
    flag. If the producer dies before that, the kernel releases the lock and the next claim takes the unfinished
    hitlist over, so orphaned hitlists are told apart from ones still being produced, however long that takes. A
    hitlist file is never changed once produced: taking one over replaces it with a new file. If the caller fails
    before handing the claim over to its producer, the claim is undone.
    """
    while True:
        fd = _create_locked(filename)
        if fd is not None:
            break
        try:
            # Read-only is enough for flock, and lets processes that can read a hitlist but not write it use it
            fd = os.open(filename, os.O_RDONLY)
        except FileNotFoundError:  # removed in between: try again
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:  # a live producer holds it
            os.close(fd)
            yield None
            return
        if not _same_file(fd, filename):  # replaced while we were locking it: try again
            os.close(fd)
            continue
        if os.path.exists(filename + ".done"):
            os.close(fd)
            yield None
            return
        # Orphaned by a producer that died: produce it again, into a new file replacing it (while we hold the old one,
        # so that nobody else takes it over too). The old file is left as it is to its readers, who follow the
        # replacement (see HitList.update): emptying it in place instead would also pull the hits from under the
        # readers of a complete hitlist whose .done flag alone was removed, as the hitlist cleanup can do.
        try:
            new_fd = _replace_locked(filename)
        except PermissionError:  # not ours to produce
            os.close(fd)
            yield None
            return
        os.close(fd)
        fd = new_fd
        break
    for suffix in (".done", ".terms", ".total"):  # left behind by an earlier producer, or by a hitlist cleanup removed
        try:
            os.remove(filename + suffix)
        except FileNotFoundError:
            pass
    claim = HitlistClaim(fd)
    try:
        yield claim
    except BaseException:
        if not claim.handed_over:
            claim.release()
            try:
                os.remove(filename)
            except FileNotFoundError:
                pass
        raise


def being_produced(fh):
    """Whether a producer holds its claim on the hitlist file open as fh."""
    try:
        fcntl.flock(fh, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    fcntl.flock(fh, fcntl.LOCK_UN)
    return False


def finish_hitlist(filename, lock, message="1"):
    """Mark a hitlist produced under claim_hitlist() as complete, then release its claim."""
    if lock is not None:
        lock.hand_over()  # complete (or, if writing .done fails, orphaned) from here on: never undone by the claimer
    try:
        with open(filename + ".done", "w", encoding="utf8") as flag:
            flag.write(message)
    finally:
        if lock is not None:
            lock.release()


def fail_hitlist(filename, lock):
    """Mark a hitlist whose production failed, so that its readers raise HitlistFailed rather than take what it holds
    for its result, and remove it, so that the next request for it produces it again."""
    fd = lock.fd if lock is not None else None
    if fd is not None and _same_file(fd, filename):
        for path in (filename, filename + ".total"):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
    finish_hitlist(filename, lock, FAILED)


def refuse_hitlist(filename, lock, reason):
    """Mark a hitlist whose search was stopped (see HitlistWriter), so that its readers raise TooManyResults saying
    reason: those of the next requests for it too, rather than search again, until the hitlist cleanup removes it.
    The hits written are replaced by an empty file, which gives their disk space back once their readers let go of
    them (they follow the replacement: see HitList.update)."""
    if lock is not None:
        lock.hand_over()
    try:
        with open(filename + ".done", "w", encoding="utf8") as flag:
            flag.write(REFUSED + reason)
        # Only once flagged: until then, the empty file, unlocked, would pass for orphaned and be produced again
        if lock is not None and lock.fd is not None and _same_file(lock.fd, filename):
            tmp = f"{filename}.{os.urandom(8).hex()}.refused"
            os.close(os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
            os.replace(tmp, filename)
            try:
                os.remove(filename + ".total")
            except FileNotFoundError:
                pass
    finally:
        if lock is not None:
            lock.release()


def _read_flag(filename):
    """The content of a hitlist's .done flag, or None if it has none."""
    try:
        with open(filename + ".done", encoding="utf8") as flag:
            return flag.read()
    except FileNotFoundError:
        return None


def _read_total(filename):
    """The number of hits a hitlist's search said it will have (see Query.write_total), or None if it hasn't."""
    try:
        with open(filename + ".total", encoding="utf8") as total:
            return int(total.read())
    except (FileNotFoundError, ValueError):
        return None


class _RawReader:
    """File-like reader of a hitlist's bytes, from the file a HitList has open (see HitList.open_raw)."""

    def __init__(self, hitlist):
        self.hitlist = hitlist
        self.offset = 0

    def seek(self, offset):
        self.offset = offset

    def read(self, size=-1):
        data = self.hitlist.read_raw(self.offset, size)
        self.offset += len(data)
        return data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class HitList(object):
    """Iterable containing philologic hits"""

    def __init__(
        self,
        filename,
        words,
        dbh,
        encoding=None,
        doc=0,
        byte=6,
        method="proxy",
        methodarg=3,
        sort_order=None,
        raw=False,
        raw_bytes=False,
        ascii_conversion=True,
        produce=None,
    ):
        self.filename = filename
        # produce(lock=...) produces this hitlist again, if its producer dies before finishing it
        self.produce = produce
        self.next_producer_check = time.monotonic() + 1
        self.words = words
        self.method = method
        self.methodarg = methodarg
        self.sort_order = sort_order
        if self.sort_order == ["rowid"]:
            self.sort_order = None
        self.raw = raw  # if true, this return the raw hitlist consisting of an iterable of philo_ids
        self.raw_bytes = raw_bytes  # if true, this returns the raw hitlist consisting of an iterable of bytes
        self.dbh = dbh
        self.encoding = encoding or "utf-8"
        self.length = 7 + 2 * (words)
        # The hitlist file. Its status and content are read from this open file rather than by name, since the
        # hitlist cleanup can remove the name at any time (see update() for what happens then).
        self.hitlist_fh = self._open_hitlist()
        self.fh = self.hitlist_fh  # the file hits are read from: the hitlist, or once complete, a sorted copy
        self.format = "%dI" % self.length  # short for object id's, int for byte offset.
        self.hitsize = struct.calcsize(self.format)
        self.doc = doc
        self.byte = byte
        self.position = 0
        self.done = False
        self.update()

        self.data_file = self.filename
        self.ascii_conversion = ascii_conversion
        if self.sort_order:  # complete, but sorted once a hit is read (see _sorted): its number needs no sort
            self.sort_order = [validate_column(col, dbh) for col in self.sort_order]
            self.finish()

    def _sorted(self):
        """Read hits from the sorted copy of the hitlist, once complete, if it has a sort order"""
        if self.sort_order and self.fh is self.hitlist_fh:
            self.finish()
            self.data_file, self.fh = open_sorted_hitlist(self, self.dbh, self.sort_order, self.ascii_conversion)
            self.position = 0

    def _open_hitlist(self):
        """Open the hitlist file, producing it again if it was removed (by the hitlist cleanup) before we got to it."""
        while True:
            try:
                return open(self.filename, "rb")
            except FileNotFoundError:
                if self.produce is None:
                    raise
                with claim_hitlist(self.filename) as lock:
                    if lock is not None:
                        self.produce(lock=lock)

    def _follow_replacement(self):
        """If the hitlist's name now refers to another file, i.e. ours was removed (by the hitlist cleanup, or because
        producing it failed) and the hitlist is being produced again, read that one instead: it has the same hits.
        Returns whether it did."""
        try:
            current = os.stat(self.filename)
        except FileNotFoundError:
            return False
        ours = os.fstat(self.hitlist_fh.fileno())
        if (current.st_dev, current.st_ino) == (ours.st_dev, ours.st_ino):
            return False
        try:
            fh = open(self.filename, "rb")
        except FileNotFoundError:
            return False
        old, self.hitlist_fh = self.hitlist_fh, fh
        if self.fh is old:
            self.fh = fh
            self.position = -1  # seek again before reading the next hit
        old.close()
        return True

    def __getitem__(self, n):
        self.update()
        if isinstance(n, slice):
            return self.get_slice(n)
        else:
            if self.raw:
                return self.readhit(n)
            else:
                return HitWrapper(self.readhit(n), self.dbh)

    def get_slice(self, n):
        self.update()
        # need to handle negative offsets.
        slice_position = n.start or 0
        # No seek here: readhit() waits for each hit and positions the file itself, and its IndexError ends the
        # slice, so a slice past the end is empty (like a list's) instead of raising.
        while True:
            if n.stop is not None:
                if slice_position >= n.stop:
                    break
            try:
                hit = self.readhit(slice_position)
            except IndexError as IOError:
                break
            if self.raw:
                yield hit
            else:
                yield HitWrapper(hit, self.dbh)
            slice_position += 1

    def __len__(self):
        self.update()
        return self.count

    def __iter__(self):
        self.update()
        iter_position = 0
        self.seek(iter_position)
        while True:
            try:
                hit = self.readhit(iter_position)
            except IndexError as IOError:
                break
            if self.raw:
                yield hit
            else:
                yield HitWrapper(hit, self.dbh)
            iter_position += 1

    def seek(self, n):
        self._sorted()
        if self.position == n:
            pass
        else:
            if not self._wait(lambda: n < len(self)):
                raise IndexError
            offset = self.hitsize * n
            self.fh.seek(offset)
            self.position = n

    def update(self):
        # Since the file could be growing, we should frequently check size/ if it's finished yet.
        if self.done:
            pass
        else:
            if not self._follow_replacement():
                flag = _read_flag(self.filename)
                if flag is not None:
                    # Only once its producer has let go: until then, the flag is one left behind by an earlier
                    # hitlist of the same name, which the producer is about to remove.
                    if not being_produced(self.hitlist_fh):
                        if flag == FAILED:
                            raise HitlistFailed(f"producing {self.filename} failed")
                        if flag.startswith(REFUSED):
                            raise TooManyResults(flag[len(REFUSED) :])
                        self.done = True
                elif self.produce is not None and time.monotonic() >= self.next_producer_check:
                    self.next_producer_check = time.monotonic() + 1
                    with claim_hitlist(self.filename) as lock:
                        if lock is not None:  # its producer died before finishing it, or it was removed
                            self.produce(lock=lock)
            self.size = os.fstat(self.hitlist_fh.fileno()).st_size  # in bytes
            self.count = int(self.size / self.hitsize)

    def finish(self):
        self.update()
        self._wait(lambda: False)

    def wait_for(self, n):
        """Wait until the hitlist has n hits, or is done with fewer."""
        self._wait(lambda: n <= len(self))

    def total(self):
        """The number of hits of the complete hitlist: as soon as its search knows it (that of a word, from the
        index: see Query.write_total), else once it is done."""
        known = []
        if self._wait(lambda: known.append(_read_total(self.filename)) or known[-1] is not None):
            return known[-1]
        return len(self)

    def _wait(self, enough):
        """Wait until enough() or the hitlist is done; return whether enough(). Checked every millisecond at first, as
        a search's first hits come soon, then every 10 at most."""
        delay = 0.001
        while not enough():
            if self.done:
                return False
            time.sleep(delay)
            delay = min(2 * delay, 0.01)
            self.update()
        return True

    def _read_at(self, fh, offset, size):
        fh.seek(offset)
        self.position = -1  # hits are read from these files too: seek again before reading the next one
        return fh.read(size)

    def read_raw(self, offset=0, size=-1):
        """The hitlist's bytes from offset, as its producer wrote them (in load order, whatever the sort, unless the
        search wrote them sorted: see DB.query), read from the file this HitList has open: unlike reading it by name,
        this survives the hitlist cleanup removing it."""
        return self._read_at(self.hitlist_fh, offset, size)

    def read_data(self, offset=0, size=-1):
        """Like read_raw, but in this HitList's order: from its sorted copy if it has a sort order."""
        self._sorted()
        return self._read_at(self.fh, offset, size)

    def read_array(self):
        """All the hits of the complete hitlist, as its producer wrote them (see read_raw), as rows of an array."""
        self.finish()
        return np.frombuffer(self.read_raw(), dtype=np.uint32).reshape(-1, self.length)

    def open_raw(self):
        """A file-like reader of read_raw(), for code written to read the hitlist file."""
        return _RawReader(self)

    def readhit(self, n):
        # reads hitlist into buffer, unpacks
        # should do some work to read k at once, track buffer state.
        self._sorted()
        if not self.done:
            self.update()
        if not self._wait(lambda: n < len(self)):
            raise IndexError
        if n != self.position:
            offset = self.hitsize * n
            self.fh.seek(offset)
            self.position = n
        buffer = self.fh.read(self.hitsize)
        self.position += 1
        if self.raw_bytes:
            return buffer
        return struct.unpack(self.format, buffer)

    def get_total_word_count(self):
        philo_ids = []
        total_count = 0
        iter_position = 0
        self.seek(iter_position)
        while True:
            try:
                hit = self.readhit(iter_position)
                philo_ids.append(hit)
            except IndexError as IOError:
                break
            iter_position += 1
        c = self.dbh.dbh.cursor()
        ids = []
        for id in philo_ids:
            ids.append(" ".join(map(str, id)))
            if len(ids) == 999:  # max expression tree in sqlite is 1000
                placeholders = " OR ".join("philo_id=?" for _ in ids)
                c.execute(f"SELECT SUM(word_count) FROM toms WHERE {placeholders}", ids)
                total_count += int(c.fetchone()[0])
                ids = []
        if ids:
            placeholders = " OR ".join("philo_id=?" for _ in ids)
            c.execute(f"SELECT SUM(word_count) FROM toms WHERE {placeholders}", ids)
            total_count += int(c.fetchone()[0])
        return total_count


# TODO: check if we still need this...
class CombinedHitlist(object):
    """A combined hitlists used for binding collocation hits"""

    def __init__(self, *hitlists):
        self.combined_hitlist = []
        # sentence_ids = set()
        # for hit in sorted(chain(*hitlists), key=lambda x: x.date):
        #     sentence_id = hit.philo_id[:6]
        #     if sentence_id not in sentence_ids:
        #         self.combined_hitlist.append(hit)
        #         sentence_ids.add(sentence_id)
        from collections import defaultdict

        sentence_counts = defaultdict(int)
        for pos, hitlist in enumerate(hitlists):
            max_sent_count = 2
            for hit in hitlist:
                sentence_id = repr(hit.philo_id[:6])
                if sentence_id not in sentence_counts or sentence_counts[sentence_id] == max_sent_count:
                    self.combined_hitlist.append(hit)
                    sentence_counts[sentence_id] += 1

        self.done = True

    def __len__(self):
        return len(self.combined_hitlist)

    def __getitem__(self, key):
        return self.combined_hitlist[key]

    def __getattr__(self, name):
        return self.combined_hitlist[name]


class WordPropertyHitlist(object):
    def __init__(self, hitlist):
        self.done = True
        self.hitlist = hitlist

    def __getitem__(self, key):
        return self.hitlist[key]

    def __getattr__(self, name):
        return self.hitlist[name]

    def __len__(self):
        return len(self.hitlist)


class NoHits(object):
    def __init__(self):
        self.done = True

    def __len__(self):
        return 0

    def total(self):
        return 0

    def __getitem__(self, item):
        return ""

    def __iter__(self):
        yield ""

    def finish(self):
        return

    def update(self):
        return

    def get_total_word_count(self):
        return 0
