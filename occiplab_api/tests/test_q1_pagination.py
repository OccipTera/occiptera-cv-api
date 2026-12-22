"""Q1: unit tests for occiplab_api.api.pagination (opaque page cursors).

Covers the encode/decode round trip, the no-cursor default, and the refusal of
tampered / malformed / out-of-range cursors (all a 400).
"""

import base64
import json

import pytest
from fastapi import HTTPException

from occiplab_api.api.pagination import decode_cursor, encode_cursor


def test_round_trip_returns_the_same_page():
    for page in (1, 2, 10, 1000):
        assert decode_cursor(encode_cursor(page)) == page


def test_no_cursor_defaults_to_page_one():
    assert decode_cursor(None) == 1
    assert decode_cursor("") == 1


def test_the_cursor_is_base64_json_and_opaque():
    cursor = encode_cursor(5)
    # It is a base64-encoded JSON document the client hands back unchanged.
    decoded = json.loads(base64.urlsafe_b64decode(cursor.encode()))
    assert decoded == {"p": 5}


def test_a_tampered_cursor_with_a_non_integer_page_is_refused_with_400():
    # The cursor is unsigned base64 JSON, so the only tampering the code can
    # detect is a structurally invalid one: a page that is not an int.
    payload = base64.urlsafe_b64encode(json.dumps({"p": "abc"}).encode()).decode()
    with pytest.raises(HTTPException) as exc:
        decode_cursor(payload)
    assert exc.value.status_code == 400


def test_a_malformed_cursor_is_refused_with_400():
    for bad in ("not-base64!!!", base64.urlsafe_b64encode(b"garbage").decode()):
        with pytest.raises(HTTPException) as exc:
            decode_cursor(bad)
        assert exc.value.status_code == 400


def test_a_cursor_pointing_before_page_one_is_refused_with_400():
    for page in (0, -1):
        cursor = encode_cursor(page)
        with pytest.raises(HTTPException) as exc:
            decode_cursor(cursor)
        assert exc.value.status_code == 400


def test_a_cursor_missing_the_page_field_is_refused_with_400():
    cursor = base64.urlsafe_b64encode(json.dumps({"x": 5}).encode()).decode()
    with pytest.raises(HTTPException) as exc:
        decode_cursor(cursor)
    assert exc.value.status_code == 400
