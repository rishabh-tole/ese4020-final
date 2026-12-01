"""Minimal TFRecord + tf.train.Example reader with no TensorFlow dependency.

TFRecord framing: uint64 length, uint32 masked crc(length), bytes data, uint32 masked crc(data).
tf.train.Example is a protobuf: Example{1: Features{1: map<string, Feature>}} and
Feature{1: BytesList, 2: FloatList, 3: Int64List}. We decode only the wire format we need.
"""

from __future__ import annotations

import io
import struct
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image

_HEADER = 12  # 8-byte length + 4-byte crc
_FOOTER = 4


def iter_records(path: str | Path) -> Iterator[bytes]:
    """Yield raw serialized records from a TFRecord file."""
    with open(path, "rb") as f:
        while True:
            header = f.read(_HEADER)
            if not header:
                return
            if len(header) < _HEADER:
                raise ValueError(f"Truncated TFRecord header in {path}")
            (length,) = struct.unpack("<Q", header[:8])
            data = f.read(length)
            if len(data) < length or len(f.read(_FOOTER)) < _FOOTER:
                raise ValueError(f"Truncated TFRecord body in {path}")
            yield data


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    result, shift = 0, 0
    while True:
        byte = buf[i]
        i += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return result, i


def _fields(buf: bytes) -> Iterator[tuple[int, int, bytes | int]]:
    """Yield (field_number, wire_type, value) for one protobuf message."""
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        field, wire = key >> 3, key & 7
        if wire == 2:
            n, i = _varint(buf, i)
            yield field, wire, buf[i : i + n]
            i += n
        elif wire == 0:
            v, i = _varint(buf, i)
            yield field, wire, v
        elif wire == 5:
            yield field, wire, buf[i : i + 4]
            i += 4
        elif wire == 1:
            yield field, wire, buf[i : i + 8]
            i += 8
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")


def _decode_feature(buf: bytes) -> list[bytes] | np.ndarray:
    for kind, _, payload in _fields(buf):
        if kind == 1:  # BytesList{1: repeated bytes}
            return [v for _, _, v in _fields(payload)]
        if kind == 2:  # FloatList{1: packed float}
            packed = b"".join(v for _, w, v in _fields(payload) if w == 2)
            return np.frombuffer(packed, dtype="<f4").copy()
        if kind == 3:  # Int64List{1: packed varint}
            values: list[int] = []
            for _, w, v in _fields(payload):
                if w == 2:
                    j = 0
                    while j < len(v):
                        x, j = _varint(v, j)
                        values.append(x)
                else:
                    values.append(int(v))
            return np.asarray(values, dtype=np.int64)
    return []


def parse_example(record: bytes, keys: set[str] | None = None) -> dict[str, list[bytes] | np.ndarray]:
    """Parse a serialized tf.train.Example into {key: bytes list | ndarray}."""
    out: dict[str, list[bytes] | np.ndarray] = {}
    for field, _, features in _fields(record):
        if field != 1:
            continue
        for _, _, entry in _fields(features):
            parts = {f: v for f, _, v in _fields(entry)}
            key = parts[1].decode("utf-8")
            if keys is None or key in keys:
                out[key] = _decode_feature(parts.get(2, b""))
    return out


def decode_png_stack(frames: list[bytes]) -> np.ndarray:
    """Decode a list of PNG frames into a [T, H, W, (C)] array, preserving dtype."""
    return np.stack([np.asarray(Image.open(io.BytesIO(b))) for b in frames])
