"""The hits of the word index: data/hits.lmdb, and the files of the words it has on their own (data/overflow_hits).

A word's hits are in the order of their keys, the order of the text. A hit's key is the row of its sentence in the
sentence table (collocations/sent_keys_native.npy, the sentences in the order of their ids) << 24 | its position in
the sentence: the search kernels match hits by key alone. The rest of what a hitlist row has, the division of the
hit's sentence (its rank among the divisions, whose ids are in collocations/division_ids.npy), its para and sent ids,
its page and its byte offset, is in blocks of 128 hits: for each of these fields and each block, the smallest value,
and each hit's value minus it in as few bytes as the block needs (0 to 4). Rows are made from a word's own hits and
the small tables of the divisions and documents, read in one piece: no table is looked up per sentence, so a search
reads the hits it needs and little else, even cold.

A value (an LMDB value, or an overflow file) of n hits in b blocks, little-endian:
    n (uint64); the n keys (uint64); a record of 48 bytes for each block: where its offsets start in the payload
    (uint64), its smallest value of each field (5 uint32, fields in the order of FIELDS), where each field's offsets
    start from there (5 uint16), its width of each field in bytes (5 uint8), and 5 zero bytes; the payload: block after
    block, each field's offsets one after the other; then 4 zero bytes (4 bytes are read at any offset) and zeros to a
    multiple of 8 bytes. A field of a hit is read from its block's record (one cache line) and the payload.

The value of a key whose hits are those of another but some (a word's hits of its most common value of an attribute:
all its hits but those of its other values, see loadtime/word_index.py) is n | 1 << 63 (uint64), the number m of the
other's hits it hasn't (uint64), their indexes there (m uint32, in order), zeros to a multiple of 8 bytes, then the
other's key in UTF-8 and zeros to a multiple of 8 bytes (see derived_value). Searches read the other's hits, but those
(see Hits, and the skips of a layout).

A hitlist has 9 uint32 a hit, as the index before this one did (words.lmdb): the sentence's 6 ids (doc, div1, div2,
div3, para, sent), then the page, the position and the byte offset (see rows).
"""

import hashlib
import io
import os

import llvmlite.ir as ir
import numba
import numpy as np
from numba.core import cgutils, types
from numba.extending import intrinsic

from philologic.runtime.lmdb_env import mapped_file

ROW_COLUMNS = 9  # of a hitlist's hits
INDEX = "hits.lmdb"
OVERFLOW_DIR = "overflow_hits"
SENTENCES = os.path.join("collocations", "sent_keys_native.npy")
DOC_SENTENCES = os.path.join("collocations", "doc_sentences.npy")  # each document's first sentence (see doc_starts)
DIVISION_IDS = os.path.join("collocations", "division_ids.npy")  # each division's ids (see division_tables)
CONVERTER = "python3 -m philologic.utils.compact_index"
DERIVED = 1 << 63  # of the number of hits a value starts with: the value is made of others' (see derived_value)

POS_BITS = 24  # of a key, the position; the rest, the sentence's row
POS_MASK = np.uint64((1 << POS_BITS) - 1)
ROW_SHIFT = np.uint64(POS_BITS)
MAX_ROWS = 1 << (64 - POS_BITS)
BLOCK_BITS = 7
BLOCK = 1 << BLOCK_BITS  # hits a block
FIELDS = ("division", "byte", "page", "para", "sent")
DIVISION, BYTE, PAGE, PARA, SENT = range(5)
RECORD = 48  # bytes of a block's record: where its offsets start, then the minimums, starts and widths of its fields
MINIMUMS, STARTS, WIDTHS = 8, 28, 38  # (where they are in a record)
M32 = np.uint64(0xFFFFFFFF)
S32 = np.uint64(32)
# Hits ahead whose division is fetched into the cache while rows are made: the division table is larger than a core's
# cache for the largest databases. As far ahead as the 16 of 8, 16 and 32 that made rows fastest on EEBO and tgb.
PREFETCH_HITS = 16


class MissingIndex(RuntimeError):
    """A database without this index: loaded before it, it has to be converted"""

    def __init__(self, db_path):
        super().__init__(
            f"{db_path} has no {INDEX}, the word index of this version of PhiloLogic: convert the database's index "
            f"with {CONVERTER} {os.path.dirname(os.path.normpath(db_path))}"
        )


class Hits:
    """The hits of a value of the index (data, a uint64 array: see the module's doc) from hit start on, but those at
    skips if any (their indexes, a uint32 array, in order: see index_hits). A hit's index is its place in the value."""

    __slots__ = ("data", "n", "start", "skips", "length")

    def __init__(self, data, n, start=0, skips=None):
        self.data = data
        self.n = n
        self.start = start
        self.length = n - start
        if skips is not None and len(skips):
            self.length -= len(skips) - _skips_before(skips, start)
        else:
            skips = None
        self.skips = skips

    def __len__(self):
        return self.length

    def index_of(self, k):
        """The index of the hit after the first k of these (n if none)"""
        if self.skips is None:
            return min(self.n, self.start + k)
        return _index_after(self.skips, self.start, k, self.n)

    def __getitem__(self, index):
        """the hits from a later one on (index a slice [i:]), or none ([0:0])"""
        if index.stop is not None:
            assert index.start in (0, None) and index.stop == 0
            return Hits(self.data, self.n, self.n)
        return Hits(self.data, self.n, self.index_of(index.start or 0), self.skips)


def stored(value):
    """The Hits of a value of the index (bytes-like), not copied, unless it isn't aligned for uint64 (small values in
    LMDB's pages); of a value made of another's (see derived_value), n has its DERIVED bit (see derived_hits)"""
    data = np.frombuffer(value, dtype=np.uint64)
    if not data.flags.aligned:
        data = data.copy()
    return Hits(data, int(data[0]))


def no_hits():
    return Hits(np.zeros(2, dtype=np.uint64), 0)


def value_bytes(hits):
    """The bytes the index stores for hits (all of a value's)"""
    assert hits.start == 0
    return hits.data.tobytes()


def stored_count(value):
    """The number of hits of a value of the index (bytes-like, its first 8 bytes at least)"""
    return int.from_bytes(bytes(value[:8]), "little") & ~DERIVED


def is_derived(value):
    """Whether a value of the index is made of others (see derived_value)"""
    return bool(int.from_bytes(bytes(value[:8]), "little") & DERIVED)


def derived_value(n, base, skips):
    """The value of a key whose n hits are those of the key base but those at skips (their indexes there, in order: a
    word's hits of its most common value of an attribute, see loadtime/word_index.py)"""
    skips = np.ascontiguousarray(skips, dtype=np.uint32)
    head = np.array([n | DERIVED, len(skips)], dtype=np.uint64).tobytes()
    base = base.encode("utf8")
    return head + skips.tobytes() + bytes(-4 * len(skips) % 8) + base + bytes(-len(base) % 8)


def index_hits(value_of, key):
    """The Hits of a key of the index, None if it has none. value_of(key): the value the index has under a key
    (bytes-like), None if none. Those of a value made of another's (see derived_value) are the other's, but its skips:
    nothing is copied."""
    value = value_of(key)
    if value is None or len(value) == 0:
        return None
    hits = stored(value)
    return hits if hits.n < DERIVED else derived_hits(hits.data, value_of, key)


def derived_hits(data, value_of, key):
    """The Hits of a value made of another's (see derived_value): data, the value as stored gives it; value_of, key:
    see index_hits"""
    m = int(data[1])
    at = 16 + 4 * m + (-4 * m % 8)
    base = data.view(np.uint8)[at:].tobytes().rstrip(b"\0").decode("utf8")
    base_value = value_of(base)
    hits = None if base_value is None or len(base_value) == 0 else stored(base_value)
    if hits is None or hits.n >= DERIVED:
        raise ValueError(f"{key}: the index has no hits of {base} of its own")
    return Hits(hits.data, hits.n, 0, data.view(np.uint32)[4 : 4 + m])


@numba.jit(nopython=True, cache=True, nogil=True)
def _skips_before(skips, i):
    """How many of skips (in order) are before i: by binary search"""
    low, high = 0, len(skips)
    while low < high:
        middle = (low + high) >> 1
        if np.int64(skips[middle]) < i:
            low = middle + 1
        else:
            high = middle
    return low


@numba.jit(nopython=True, cache=True, nogil=True)
def _index_after(skips, start, k, n):
    """The index of the hit after the first k from start of a value of n hits, but those at skips (see Hits): by
    binary search of the first skip after it, among those after start"""
    low = first = _skips_before(skips, start)  # (the first skip from start on)
    high = len(skips)
    while low < high:  # the first skip j with more than k hits kept before it: skips[j] - start - (j - first) > k
        middle = (low + high) >> 1
        if np.int64(skips[middle]) - start - (middle - first) <= k:
            low = middle + 1
        else:
            high = middle
    return min(n, start + k + low - first)


def overflow_count(path):
    """The number of hits of an overflow file (see stored_count)"""
    with open(path, "rb") as f:
        return stored_count(f.read(8))


def index_path(db_path):
    """The index of a database (its data directory), MissingIndex if it has none"""
    path = os.path.join(db_path, INDEX)
    if not os.path.exists(path):
        raise MissingIndex(db_path)
    return path


def overflow_name(word):
    return f"{hashlib.sha256(word.encode('utf8')).hexdigest()}.bin"


def overflow_file(db_path, word):
    """The bytes of the file of a word the index has on its own, kept mapped with the index (see lmdb_env)"""
    return mapped_file(os.path.join(db_path, OVERFLOW_DIR, overflow_name(word)), os.path.join(db_path, INDEX))


# ── the small tables ─────────────────────────────────────────────────────────


def _mapped_npy(path, index_path, keep=False):
    """The array of a .npy file, mapped read-only and kept mapped with the index at index_path (see mapped_file); with
    keep, kept in memory (see lmdb_env.mapped_file)"""
    data = mapped_file(path, index_path, keep=keep)
    header = io.BytesIO(data[: min(len(data), 1 << 16)])
    version = np.lib.format.read_magic(header)
    read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    shape, fortran_order, dtype = read_header(header)
    assert not fortran_order, path
    return np.frombuffer(data, dtype=dtype, count=int(np.prod(shape)), offset=header.tell()).reshape(shape)


def tables(db_path):
    """The small tables of a database (its data directory) searches read: where each document's sentences start among
    the rows of the sentence table (see doc_starts), and the ids of each division (see division_tables). Mapped
    read-only with the index, and kept in memory."""
    index = os.path.join(db_path, INDEX)
    return tuple(_mapped_npy(os.path.join(db_path, name), index, keep=True) for name in (DOC_SENTENCES, DIVISION_IDS))


def doc_starts(sentences):
    """Where the sentences of each document start in the sentence table: those of document d from doc_starts[d] to
    doc_starts[d + 1], the last the number of sentences"""
    docs = np.ascontiguousarray(sentences[:, 0])
    last = int(docs[-1]) if len(docs) else 0
    return np.searchsorted(docs, np.arange(last + 2, dtype=np.int64)).astype(np.int64)


def division_tables(sentences):
    """The divisions of the sentence table (its distinct doc, div1, div2, div3), in order: each one's ids as 2 uint64,
    doc << 32 | div1 and div2 << 32 | div3 (so that comparing them compares the ids); the first sentence row of each,
    then the number of sentences; and the division of each sentence row"""
    division_of_row = np.zeros(len(sentences), dtype=np.uint32)
    firsts = []
    step = 1 << 24
    rank = -1
    previous = None
    for start in range(0, len(sentences), step):  # (in parts: the largest tables are several GB)
        part = np.asarray(sentences[start : start + step, :4])
        change = np.ones(len(part), dtype=bool)
        change[1:] = np.any(part[1:] != part[:-1], axis=1)
        if previous is not None:
            change[0] = bool(np.any(part[0] != previous))
        firsts.append(start + np.flatnonzero(change))
        division_of_row[start : start + len(part)] = rank + np.cumsum(change)
        rank += int(change.sum())
        previous = part[-1].copy()
    first = np.concatenate(firsts + [np.array([len(sentences)])]).astype(np.uint64)
    ids = np.asarray(sentences[first[:-1].astype(np.int64), :4]).astype(np.uint64).reshape(-1, 4)
    division_ids = np.empty((len(ids), 2), dtype=np.uint64)
    division_ids[:, 0] = (ids[:, 0] << S32) | ids[:, 1]
    division_ids[:, 1] = (ids[:, 2] << S32) | ids[:, 3]
    return division_ids, first, division_of_row


# ── reading values (by address, in the kernels) ─────────────────────────────


def _load(llvm_type, numba_type, align):
    @intrinsic
    def load(typingctx, address):
        def codegen(context, builder, sig, args):
            ptr = builder.inttoptr(args[0], llvm_type.as_pointer())
            value = builder.load(ptr, align=align)
            return builder.zext(value, ir.IntType(64)) if llvm_type.width < 64 else value

        return numba_type(types.int64), codegen

    return load


load_u64 = _load(ir.IntType(64), types.uint64, 8)
load_u32 = _load(ir.IntType(32), types.uint64, 4)
load_u32_unaligned = _load(ir.IntType(32), types.uint64, 1)
load_u16 = _load(ir.IntType(16), types.uint64, 2)
load_u8 = _load(ir.IntType(8), types.uint64, 1)


@intrinsic
def _prefetch(typingctx, address):
    """Fetch the memory at an address into the cache, to read it soon"""

    def codegen(context, builder, sig, args):
        i8p = builder.inttoptr(args[0], ir.IntType(8).as_pointer())
        i32 = ir.IntType(32)
        fn = cgutils.get_or_insert_function(
            builder.module,
            ir.FunctionType(ir.VoidType(), [ir.IntType(8).as_pointer(), i32, i32, i32]),
            "llvm.prefetch.p0i8",
        )
        # (a read, kept in all levels of the cache, of data)
        builder.call(fn, [i8p, ir.Constant(i32, 0), ir.Constant(i32, 3), ir.Constant(i32, 1)])
        return context.get_dummy_value()

    return types.void(types.int64), codegen


@numba.jit(nopython=True, cache=True, nogil=True)
def layout(address):
    """Where the parts of the value at address are: its number of hits, and the addresses of its keys, of its blocks'
    records and of its payload"""
    n = np.int64(load_u64(address))
    n_blocks = (n + BLOCK - 1) >> BLOCK_BITS
    keys = address + 8
    records = keys + 8 * n
    return n, keys, records, records + RECORD * n_blocks


@numba.jit(nopython=True, cache=True, nogil=True)
def layouts(addresses):
    """The layout of the value at each address, a (6, n) int64 array (see layout), and where the indexes of the hits
    to skip are (rows 4 and 5: their address and number, none here, see set_skips)"""
    out = np.zeros((6, len(addresses)), dtype=np.int64)
    for f in range(len(addresses)):
        out[0, f], out[1, f], out[2, f], out[3, f] = layout(addresses[f])
    return out


def set_skips(lay, f, hits):
    """In the layout of the values of Hits (lay[:, f] for hits), where the indexes of the hits to skip are, if any (see
    Hits): they must stay readable while the layout is used"""
    if hits.skips is not None:
        lay[4, f] = hits.skips.ctypes.data
        lay[5, f] = len(hits.skips)


@numba.jit(nopython=True, cache=True, nogil=True)
def skip_at(lay, f, j):
    """The index of the jth hit of value f of layout lay to skip"""
    return np.int64(load_u32(lay[4, f] + 4 * j))


@numba.jit(nopython=True, cache=True, nogil=True)
def skips_from(lay, f, i):
    """Which of the hits of value f of layout lay to skip is the first that is hit i or after it (their number if
    none): by binary search"""
    low, high = 0, lay[5, f]
    while low < high:
        middle = (low + high) >> 1
        if skip_at(lay, f, middle) < i:
            low = middle + 1
        else:
            high = middle
    return low


@numba.jit(nopython=True, cache=True, nogil=True)
def skips_in(lay, f, start, end):
    """Whether some of the hits start to end of value f of layout lay are to be skipped"""
    if lay[5, f] == 0:
        return False
    j = skips_from(lay, f, start)
    return j < lay[5, f] and skip_at(lay, f, j) < end


@numba.jit(nopython=True, cache=True, nogil=True)
def key_at(lay, f, i):
    """The key of hit i of the value of layout lay[:, f]"""
    return load_u64(lay[1, f] + 8 * i)


@numba.jit(nopython=True, cache=True, nogil=True)
def _mask(w):
    """The bits of a width of w bytes"""
    return (np.uint64(1) << np.uint64(8 * w)) - np.uint64(1)


@numba.jit(nopython=True, cache=True, nogil=True)
def _read_field(record, payload, j, k):
    """Field k of hit j of the block of a record, its offsets in payload"""
    w = np.int64(load_u8(record + WIDTHS + k))
    p = payload + np.int64(load_u64(record)) + np.int64(load_u16(record + STARTS + 2 * k)) + j * w
    return load_u32(record + MINIMUMS + 4 * k) + (load_u32_unaligned(p) & _mask(w))


@numba.jit(nopython=True, cache=True, nogil=True)
def field_at(lay, f, i, k):
    """Field k (see FIELDS) of hit i of the value of layout lay[:, f]"""
    return _read_field(lay[2, f] + RECORD * (i >> BLOCK_BITS), lay[3, f], i & (BLOCK - 1), k)


@numba.jit(nopython=True, cache=True, nogil=True)
def write_row_at(out, r, division_ids, lay, f, i):
    """The hitlist row of hit i of the value of layout lay[:, f] in out[r]"""
    record = lay[2, f] + RECORD * (i >> BLOCK_BITS)
    j = i & (BLOCK - 1)
    payload = lay[3, f]
    d = np.int64(_read_field(record, payload, j, DIVISION))
    key = load_u64(lay[1, f] + 8 * i)
    out[r, 0] = np.uint32(division_ids[d, 0] >> S32)
    out[r, 1] = np.uint32(division_ids[d, 0] & M32)
    out[r, 2] = np.uint32(division_ids[d, 1] >> S32)
    out[r, 3] = np.uint32(division_ids[d, 1] & M32)
    out[r, 4] = np.uint32(_read_field(record, payload, j, PARA))
    out[r, 5] = np.uint32(_read_field(record, payload, j, SENT))
    out[r, 6] = np.uint32(_read_field(record, payload, j, PAGE))
    out[r, 7] = np.uint32(key & POS_MASK)
    out[r, 8] = np.uint32(_read_field(record, payload, j, BYTE))


@numba.jit(nopython=True, cache=True, nogil=True)
def rows_at(lay, f, start, end, division_ids, out, first_row):
    """The hitlist rows of hits start to end of the value of layout lay[:, f] but those to skip (see set_skips) in out,
    from its row first_row: block after block, each field read as 4 bytes masked to its block's width, the hits of a
    block up to the next to skip at a time. Returns the row after them."""
    n = lay[0, f]
    keys = lay[1, f]
    r = first_row
    divisions = division_ids.ctypes.data
    n_skips = lay[5, f]
    j = skips_from(lay, f, start) if n_skips else 0
    skip = skip_at(lay, f, j) if j < n_skips else end  # (the next hit to skip)
    for b in range(start >> BLOCK_BITS, (end + BLOCK - 1) >> BLOCK_BITS):
        b0 = b << BLOCK_BITS
        in_block = min(BLOCK, n - b0)
        record = lay[2, f] + RECORD * b
        p = lay[3, f] + np.int64(load_u64(record))
        w_div, w_byte = np.int64(load_u8(record + WIDTHS + DIVISION)), np.int64(load_u8(record + WIDTHS + BYTE))
        w_page, w_para = np.int64(load_u8(record + WIDTHS + PAGE)), np.int64(load_u8(record + WIDTHS + PARA))
        w_sent = np.int64(load_u8(record + WIDTHS + SENT))
        p_div = p + np.int64(load_u16(record + STARTS + 2 * DIVISION))
        p_byte = p + np.int64(load_u16(record + STARTS + 2 * BYTE))
        p_page = p + np.int64(load_u16(record + STARTS + 2 * PAGE))
        p_para = p + np.int64(load_u16(record + STARTS + 2 * PARA))
        p_sent = p + np.int64(load_u16(record + STARTS + 2 * SENT))
        m_div, m_byte, m_page, m_para, m_sent = _mask(w_div), _mask(w_byte), _mask(w_page), _mask(w_para), _mask(w_sent)
        v_div, v_byte = load_u32(record + MINIMUMS + 4 * DIVISION), load_u32(record + MINIMUMS + 4 * BYTE)
        v_page, v_para = load_u32(record + MINIMUMS + 4 * PAGE), load_u32(record + MINIMUMS + 4 * PARA)
        v_sent = load_u32(record + MINIMUMS + 4 * SENT)
        i, stop = max(start, b0), min(end, b0 + in_block)
        while i < stop:
            to = min(stop, skip)
            for h in range(i, to):
                k = h - b0
                if k + PREFETCH_HITS < in_block:  # (the division of a hit further on, fetched into the cache)
                    ahead = v_div + (load_u32_unaligned(p_div + (k + PREFETCH_HITS) * w_div) & m_div)
                    _prefetch(divisions + 16 * np.int64(ahead))
                d = np.int64(v_div + (load_u32_unaligned(p_div + k * w_div) & m_div))
                key = load_u64(keys + 8 * h)
                out[r, 0] = np.uint32(division_ids[d, 0] >> S32)
                out[r, 1] = np.uint32(division_ids[d, 0] & M32)
                out[r, 2] = np.uint32(division_ids[d, 1] >> S32)
                out[r, 3] = np.uint32(division_ids[d, 1] & M32)
                out[r, 4] = np.uint32(v_para + (load_u32_unaligned(p_para + k * w_para) & m_para))
                out[r, 5] = np.uint32(v_sent + (load_u32_unaligned(p_sent + k * w_sent) & m_sent))
                out[r, 6] = np.uint32(v_page + (load_u32_unaligned(p_page + k * w_page) & m_page))
                out[r, 7] = np.uint32(key & POS_MASK)
                out[r, 8] = np.uint32(v_byte + (load_u32_unaligned(p_byte + k * w_byte) & m_byte))
                r += 1
            i = to
            if to == skip and to < stop:  # (past the hit to skip, to the next)
                i += 1
                j += 1
                skip = skip_at(lay, f, j) if j < n_skips else end
    return r


@numba.jit(nopython=True, cache=True, nogil=True)
def locations_at(lay, f, start, end, out, first_row):
    """The page, position and byte offset (columns 6 to 8 of their rows) of hits start to end of the value of layout
    lay[:, f] in out, from its row first_row, block after block: what tells apart the rows of hits of a sentence"""
    n = lay[0, f]
    keys = lay[1, f]
    r = first_row
    for b in range(start >> BLOCK_BITS, (end + BLOCK - 1) >> BLOCK_BITS):
        b0 = b << BLOCK_BITS
        record = lay[2, f] + RECORD * b
        p = lay[3, f] + np.int64(load_u64(record))
        w_page, w_byte = np.int64(load_u8(record + WIDTHS + PAGE)), np.int64(load_u8(record + WIDTHS + BYTE))
        p_page = p + np.int64(load_u16(record + STARTS + 2 * PAGE))
        p_byte = p + np.int64(load_u16(record + STARTS + 2 * BYTE))
        m_page, m_byte = _mask(w_page), _mask(w_byte)
        v_page, v_byte = load_u32(record + MINIMUMS + 4 * PAGE), load_u32(record + MINIMUMS + 4 * BYTE)
        for i in range(max(start, b0), min(end, b0 + min(BLOCK, n - b0))):
            j = i - b0
            out[r, 6] = np.uint32(v_page + (load_u32_unaligned(p_page + j * w_page) & m_page))
            out[r, 7] = np.uint32(load_u64(keys + 8 * i) & POS_MASK)
            out[r, 8] = np.uint32(v_byte + (load_u32_unaligned(p_byte + j * w_byte) & m_byte))
            r += 1


@numba.jit(nopython=True, cache=True, nogil=True)
def bytes_into(lay, f, start, end, out, at):
    """The byte offsets of hits start to end of the value of layout lay[:, f] in out from at, block after block"""
    n = lay[0, f]
    for b in range(start >> BLOCK_BITS, (end + BLOCK - 1) >> BLOCK_BITS):
        b0 = b << BLOCK_BITS
        record = lay[2, f] + RECORD * b
        w = np.int64(load_u8(record + WIDTHS + BYTE))
        p = lay[3, f] + np.int64(load_u64(record)) + np.int64(load_u16(record + STARTS + 2 * BYTE))
        minimum, mask = load_u32(record + MINIMUMS + 4 * BYTE), _mask(w)
        for i in range(max(start, b0), min(end, b0 + min(BLOCK, n - b0))):
            out[at + i - start] = minimum + (load_u32_unaligned(p + (i - b0) * w) & mask)


def hits_layout(hits):
    """The layout of a Hits' value, as the kernels take it (a (6, 1) array: see layouts)"""
    lay = layouts(np.array([hits.data.ctypes.data], dtype=np.int64))
    set_skips(lay, 0, hits)
    return lay


def rows(hits, division_ids):
    """The hitlist rows of Hits, an (n, 9) uint32 array"""
    out = np.empty((len(hits), ROW_COLUMNS), dtype=np.uint32)
    if len(hits):
        rows_at(hits_layout(hits), 0, hits.start, hits.n, division_ids, out, 0)
    return out


def keys_of(hits):
    """The keys of the hits of a Hits' value from its start, those to skip too (a view)"""
    return hits.data[1 + hits.start : 1 + hits.n]


# ── making values ────────────────────────────────────────────────────────────


@numba.jit(nopython=True, cache=True, nogil=True)
def _width(span):
    return 0 if span == 0 else 1 if span < (1 << 8) else 2 if span < (1 << 16) else 3 if span < (1 << 24) else 4


@numba.jit(nopython=True, cache=True, nogil=True)
def encode(keys, fields):
    """The value (a uint64 array, see the module's doc) of hits of keys (uint64) and fields ((n, 5) uint32, in the order
    of FIELDS)"""
    n = keys.shape[0]
    n_blocks = (n + BLOCK - 1) >> BLOCK_BITS
    minimums = np.zeros((n_blocks, 5), dtype=np.uint32)
    widths = np.zeros((n_blocks, 5), dtype=np.int64)
    block_starts = np.zeros(n_blocks, dtype=np.int64)
    total = 0
    for b in range(n_blocks):
        s, e = b << BLOCK_BITS, min(n, (b + 1) << BLOCK_BITS)
        block_starts[b] = total
        for k in range(5):
            low = high = fields[s, k]
            for i in range(s + 1, e):
                v = fields[i, k]
                if v < low:
                    low = v
                elif v > high:
                    high = v
            minimums[b, k] = low
            widths[b, k] = _width(np.int64(high) - np.int64(low))
            total += widths[b, k] * (e - s)
    size = 8 + 8 * n + RECORD * n_blocks + total + 4
    value = np.zeros((size + 7) // 8, dtype=np.uint64)
    value[0] = n
    value[1 : 1 + n] = keys
    raw = value.view(np.uint8)
    payload = 8 + 8 * n + RECORD * n_blocks
    for b in range(n_blocks):
        s, e = b << BLOCK_BITS, min(n, (b + 1) << BLOCK_BITS)
        record = 8 + 8 * n + RECORD * b
        raw[record : record + 8] = np.array([block_starts[b]], dtype=np.uint64).view(np.uint8)
        raw[record + MINIMUMS : record + MINIMUMS + 20] = minimums[b].view(np.uint8)
        start = 0
        for k in range(5):
            raw[record + STARTS + 2 * k] = start & 255
            raw[record + STARTS + 2 * k + 1] = start >> 8
            raw[record + WIDTHS + k] = widths[b, k]
            start += widths[b, k] * (e - s)
        p = payload + block_starts[b]
        for k in range(5):
            w = widths[b, k]
            for i in range(s, e):
                offset = np.int64(fields[i, k]) - np.int64(minimums[b, k])
                for c in range(w):
                    raw[p + c] = (offset >> (8 * c)) & 255
                p += w
    return value


@numba.jit(nopython=True, cache=True, nogil=True)
def gather(lay, refs):
    """The value of the hits refs (each the value f of layout lay[:, f] << 40 | the hit's index there), in order"""
    n = len(refs)
    keys = np.empty(n, dtype=np.uint64)
    fields = np.empty((n, 5), dtype=np.uint32)
    for r in range(n):
        f, i = np.int64(refs[r] >> np.uint64(40)), np.int64(refs[r] & np.uint64((1 << 40) - 1))
        keys[r] = key_at(lay, f, i)
        for k in range(5):
            fields[r, k] = np.uint32(field_at(lay, f, i, k))
    return encode(keys, fields)


def hits_of(keys, fields):
    """The Hits of keys and fields (see encode)"""
    data = encode(np.ascontiguousarray(keys, dtype=np.uint64), np.ascontiguousarray(fields, dtype=np.uint32))
    return Hits(data, len(keys))


def subset(hits, keep):
    """The Hits of those of hits where keep (a boolean array over the hits of keys_of(hits)) is True, but those to
    skip: those of the same value, the others skipped too (nothing is copied)"""
    skips = np.flatnonzero(~keep).astype(np.uint32) + np.uint32(hits.start)
    if hits.skips is not None:
        skips = np.union1d(hits.skips[_skips_before(hits.skips, hits.start) :], skips).astype(np.uint32)
    return Hits(hits.data, hits.n, hits.start, skips)


def materialized(hits):
    """Hits in a value of their own: theirs, those to skip left out"""
    keep = np.ones(hits.n - hits.start, dtype=np.bool_)
    if hits.skips is not None:
        keep[hits.skips[_skips_before(hits.skips, hits.start) :].astype(np.int64) - hits.start] = False
    index = np.flatnonzero(keep).astype(np.uint64) + np.uint64(hits.start)
    return Hits(gather(hits_layout(hits), index), len(index))


@numba.jit(nopython=True, cache=True, nogil=True)
def _compare_sentence(sentences, s, rows, i):
    """-1, 0 or 1 as sentence s of the table is before, the same as or after the sentence of rows[i] (by their ids)"""
    for c in range(6):
        if sentences[s, c] != rows[i, c]:
            return -1 if sentences[s, c] < rows[i, c] else 1
    return 0


@numba.jit(nopython=True, cache=True, nogil=True)
def _first_sentence_from(sentences, low, high, rows, i):
    """The first sentence of the table from low to high not before that of rows[i]"""
    while low < high:
        middle = (low + high) >> 1
        if _compare_sentence(sentences, middle, rows, i) < 0:
            low = middle + 1
        else:
            high = middle
    return low


@numba.jit(nopython=True, cache=True, nogil=True)
def compact(rows, sentences, division_of_row):
    """The keys and fields (see encode) of hits as hitlist rows ((n, 9) uint32), whether their keys are in order, and
    the first hit whose sentence isn't in the table or whose position doesn't fit a key, -1 if none (the hits are then
    not all made). The sentence of each hit is found by galloping from that of the one before (by search from the
    first if it is before)."""
    n, n_sentences = rows.shape[0], sentences.shape[0]
    keys = np.empty(n, np.uint64)
    fields = np.empty((n, 5), np.uint32)
    s = 0
    in_order = True
    for i in range(n):
        if i == 0 or _compare_sentence(rows, i - 1, rows, i) != 0:
            if s < n_sentences and _compare_sentence(sentences, s, rows, i) > 0:
                s = _first_sentence_from(sentences, 0, s, rows, i)
            else:
                step = 1
                while s + step < n_sentences and _compare_sentence(sentences, s + step, rows, i) < 0:
                    s += step
                    step *= 2
                s = _first_sentence_from(sentences, s, min(s + step, n_sentences), rows, i)
            if s >= n_sentences or _compare_sentence(sentences, s, rows, i) != 0:
                return keys, fields, in_order, i
        if np.uint64(rows[i, 7]) > POS_MASK:
            return keys, fields, in_order, i
        keys[i] = (np.uint64(s) << ROW_SHIFT) | np.uint64(rows[i, 7])
        fields[i, DIVISION] = division_of_row[s]
        fields[i, BYTE] = rows[i, 8]
        fields[i, PAGE] = rows[i, 6]
        fields[i, PARA] = rows[i, 4]
        fields[i, SENT] = rows[i, 5]
        if i and keys[i] < keys[i - 1]:
            in_order = False
    return keys, fields, in_order, -1


# ── documents ────────────────────────────────────────────────────────────────


@numba.jit(nopython=True, cache=True, nogil=True)
def doc_of(starts, key):
    """The document of a hit: the last d whose sentences start at or before its sentence (see doc_starts)"""
    row = np.int64(key >> ROW_SHIFT)
    low, high = 0, len(starts)
    while low < high:
        middle = (low + high) >> 1
        if starts[middle] <= row:
            low = middle + 1
        else:
            high = middle
    return np.int64(low - 1)


@numba.jit(nopython=True, cache=True, nogil=True)
def doc_from(starts, key, doc):
    """doc_of(starts, key) for a hit of document doc or of a later one: by galloping from doc (the next document of a
    word's hits is mostly near)"""
    row = np.int64(key >> ROW_SHIFT)
    n = len(starts)
    low, step = doc, 1  # (starts[low] <= row)
    while low + step < n and starts[low + step] <= row:
        low += step
        step *= 2
    high = min(low + step, n)  # (starts[high] > row, if there is one)
    while low + 1 < high:
        middle = (low + high) >> 1
        if starts[middle] <= row:
            low = middle
        else:
            high = middle
    return np.int64(low)


@numba.jit(nopython=True, cache=True, nogil=True)
def doc_key(starts, doc):
    """The key of the first hit a document could have: hits before it have smaller keys (doc past the last document
    with sentences: the number of sentences << ROW_SHIFT, past all keys)"""
    return np.uint64(starts[min(doc, len(starts) - 1)]) << ROW_SHIFT
