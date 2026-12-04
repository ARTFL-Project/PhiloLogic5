"""The line of a hit (HitWrapper.line, citations of object_level line): the line around its byte offset."""

import sqlite3

import pytest

from philologic.runtime.HitWrapper import LineWrapper


def lines_across_a_power_of_ten(db, n=5):
    """Lines whose start and end offsets have different numbers of digits, with a byte offset within each: as text,
    the end ("100231") is before the start ("92787")."""
    con = sqlite3.connect(f"file:{db.path}/toms.db?mode=ro", uri=True)
    rows = con.execute(
        "SELECT philo_id, doc_id, start_byte, end_byte FROM lines WHERE length(start_byte) < length(end_byte) LIMIT ?",
        (n,),
    ).fetchall()
    return [(philo_id, int(doc_id), (int(start) + int(end)) // 2) for philo_id, doc_id, start, end in rows]


@pytest.mark.integration
def test_line_of_a_byte_offset(shakespeare_db):
    lines = lines_across_a_power_of_ten(shakespeare_db)
    assert lines
    for philo_id, doc_id, byte in lines:
        assert shakespeare_db.get_line(byte, doc_id)["philo_id"] == philo_id
        assert LineWrapper((doc_id, 0, 0, 0, 0, 0, 0), byte, shakespeare_db)["philo_id"] == philo_id  # was a TypeError
