"""Regression tests for malformed KServe BYTES payload handling."""
from pathlib import Path
import sys

MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_ROOT))

from serving.python_server.server import decode_bytes_tensor, encode_bytes_tensor  # noqa: E402


def test_bytes_tensor_round_trip():
    values = [b"mammogram", b"", b"\x00\xff"]
    assert decode_bytes_tensor(encode_bytes_tensor(values)) == values


def test_bytes_tensor_rejects_truncated_length_prefix():
    try:
        decode_bytes_tensor(b"\x01\x02")
    except ValueError as exc:
        assert "length prefix" in str(exc)
    else:
        raise AssertionError("truncated length prefix was accepted")


def test_bytes_tensor_rejects_truncated_value():
    try:
        decode_bytes_tensor(b"\x05\x00\x00\x00ab")
    except ValueError as exc:
        assert "value" in str(exc)
    else:
        raise AssertionError("truncated tensor value was accepted")
