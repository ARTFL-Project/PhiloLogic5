"""Write the index of unaccented words of databases loaded before this version of PhiloLogic (data/frequencies/
unaccented_words.lmdb, see runtime/term_expansion.build_unaccented_words), which the loader now writes: the words that
have a letter of another script than Latin (Greek, Cyrillic, Hebrew...), by their letters without diacritics. With
ascii_conversion, a search of such a word then finds it with any diacritics, but not words of other letters: ηστο finds
ἧστο and ἦστο, not ἔστω, which a search in Latin letters (esto) still finds. Without the index, searches go on finding
words as before. Databases without ascii_conversion are left alone, as are those that have the index, unless --force is
given. Run it as a user who can write the databases' data directories, and again after changing their lowercase_index.

    python3 -m philologic.utils.unaccented_words [--force] /var/www/html/philologic5/mydb [...]
"""

import os
import sys
import time

from philologic.Config import MakeDBConfig
from philologic.runtime import term_expansion


def main(databases, force=False):
    """Write the index of each database of databases that needs it; False if one couldn't be written"""
    if term_expansion.icu is None:
        print("The index of unaccented words needs PyICU.", file=sys.stderr)
        return False
    ok = True
    for database in databases:
        data = os.path.join(database, "data")
        try:
            db_locals = MakeDBConfig(os.path.join(data, "db.locals.py"))
            if db_locals["ascii_conversion"] is not True:
                print(f"{database}: no ascii_conversion, left alone")
                continue
            if not force and os.path.exists(os.path.join(data, "frequencies", term_expansion.UNACCENTED_WORDS)):
                print(f"{database}: has it already")
                continue
            start = time.time()
            count = term_expansion.build_unaccented_words(data, db_locals["lowercase_index"])
            print(f"{database}: {count} unaccented words in {time.time() - start:.1f}s")
        except Exception as error:  # pylint: disable=broad-except
            print(f"{database}: not written: {error!r}", file=sys.stderr)
            ok = False
    return ok


if __name__ == "__main__":
    args = sys.argv[1:]
    databases = [arg for arg in args if arg != "--force"]
    if not databases:
        sys.exit(__doc__)
    sys.exit(0 if main(databases, force="--force" in args) else 1)
