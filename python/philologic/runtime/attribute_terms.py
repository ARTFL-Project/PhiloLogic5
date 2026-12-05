"""Terms of word properties alone (pos:ADJ). The loader (and the converter of old indexes) writes, for a database
with word properties, each word's byte offset and page from the index (see loadtime/word_index.write_token_tables),
which searches of properties alone read with the collocation arrays."""

import os

TOKEN_BYTES = os.path.join("collocations", "token_bytes.npy")  # each word's byte offset (uint32)
PAGE_STARTS = os.path.join("collocations", "page_starts.npy")  # the first word of each run of words of a page (int64)
PAGE_IDS = os.path.join("collocations", "page_ids.npy")  # the page of each run (uint32)
