"""Lossless run-length encoding for binary segmentation masks."""

from __future__ import annotations

import struct
import time

import numpy as np

HEADER = struct.Struct(">IIB")


def _binary(mask):
    array = np.asarray(mask)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("mask must be a non-empty 2-D array")
    return (array > 0).astype(np.uint8)


def rle_encode(mask):
    """Vectorized RLE format: height, width, first value, then uint32 runs."""
    binary = _binary(mask)
    flat = binary.ravel()
    boundaries = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    lengths = np.diff(np.concatenate((starts, [flat.size])))
    if lengths.max(initial=0) > np.iinfo(np.uint32).max:
        raise ValueError("a run is too long for this encoding")
    header = HEADER.pack(binary.shape[0], binary.shape[1], int(flat[0]))
    return header + lengths.astype(">u4", copy=False).tobytes()


def rle_encode_reference(mask):
    """Straightforward Python RLE encoder, retained as a benchmark reference."""
    binary = _binary(mask)
    flat = binary.ravel()
    value = int(flat[0])
    count = 1
    lengths = []
    for pixel in flat[1:]:
        current = int(pixel)
        if current == value and count < np.iinfo(np.uint32).max:
            count += 1
            continue
        lengths.append(count)
        value = current
        count = 1
    lengths.append(count)
    return HEADER.pack(binary.shape[0], binary.shape[1], int(flat[0])) + np.asarray(
        lengths, dtype=">u4"
    ).tobytes()


def rle_decode(encoded):
    """Decode bytes produced by :func:`rle_encode` to a uint8 {0,1} mask."""
    payload = memoryview(encoded)
    if len(payload) < HEADER.size or (len(payload) - HEADER.size) % 4:
        raise ValueError("invalid RLE payload length")
    height, width, first_value = HEADER.unpack(payload[:HEADER.size])
    if height <= 0 or width <= 0 or first_value not in (0, 1):
        raise ValueError("invalid RLE header")
    lengths = np.frombuffer(payload[HEADER.size:], dtype=">u4").astype(np.uint64)
    if lengths.size == 0 or lengths.sum() != height * width:
        raise ValueError("RLE run lengths do not match the mask dimensions")
    values = np.empty(lengths.size, dtype=np.uint8)
    values[0::2] = first_value
    values[1::2] = 1 - first_value
    flat = np.repeat(values, lengths.astype(np.int64))
    return flat.reshape(height, width)


def benchmark_rle(mask, trials=3):
    """Measure exactness, size ratio, and reference/optimized encode speed."""
    if trials < 1:
        raise ValueError("trials must be positive")
    binary = _binary(mask)
    fast = rle_encode(binary)
    reference = rle_encode_reference(binary)
    if fast != reference:
        raise AssertionError("optimized and reference encodings differ")
    if not np.array_equal(rle_decode(fast), binary):
        raise AssertionError("RLE reconstruction is not lossless")
    durations = {"reference": [], "vectorized": []}
    for _ in range(trials):
        start = time.perf_counter()
        rle_encode_reference(binary)
        durations["reference"].append(time.perf_counter() - start)
        start = time.perf_counter()
        rle_encode(binary)
        durations["vectorized"].append(time.perf_counter() - start)
    raw_bytes = int(binary.size)
    compressed_bytes = len(fast)
    reference_seconds = float(np.mean(durations["reference"]))
    vectorized_seconds = float(np.mean(durations["vectorized"]))
    return {
        "height": int(binary.shape[0]),
        "width": int(binary.shape[1]),
        "raw_bytes": raw_bytes,
        "compressed_bytes": compressed_bytes,
        "compression_ratio": float(raw_bytes / compressed_bytes),
        "space_saving_fraction": float(1 - compressed_bytes / raw_bytes),
        "lossless": True,
        "reference_encode_ms": reference_seconds * 1000,
        "vectorized_encode_ms": vectorized_seconds * 1000,
        "speedup": float(reference_seconds / vectorized_seconds)
        if vectorized_seconds else float("inf"),
    }
