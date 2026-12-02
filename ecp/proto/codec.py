"""Systematic Reed-Solomon coding through zfec.

Fragments 0..k-1 are the k data blocks of the zero-padded payload and
fragments k..n-1 are parity, so any k distinct fragments give the payload back.
"""

from __future__ import annotations

import math

import zfec


def chunk_size(size: int, k: int) -> int:
    """Length of one fragment for a payload of `size` bytes."""
    return max(1, math.ceil(size / k))


def encode(payload: bytes, k: int, n: int) -> list:
    """Return the n fragments of `payload`."""
    if not 1 <= k <= n <= 256:
        raise ValueError("need 1 <= k <= n <= 256")
    c = chunk_size(len(payload), k)
    padded = bytes(payload) + bytes(c * k - len(payload))
    blocks = tuple(padded[i * c:(i + 1) * c] for i in range(k))
    return [bytes(b) for b in zfec.Encoder(k, n).encode(blocks)]


def decode(blocks, nums, k: int, n: int, size: int) -> bytes:
    """Decode from exactly k fragments with distinct numbers in [0, n).

    The numbers are checked here because zfec 1.6 does not return when a
    number repeats.
    """
    blocks = [bytes(b) for b in blocks]
    nums = [int(x) for x in nums]
    if len(blocks) != k or len(nums) != k:
        raise ValueError(f"need exactly {k} fragments")
    if len(set(nums)) != k or min(nums) < 0 or max(nums) >= n:
        raise ValueError("fragment numbers must be distinct and in [0, n)")
    if len({len(b) for b in blocks}) != 1:
        raise ValueError("fragments differ in length")
    out = zfec.Decoder(k, n).decode(tuple(blocks), tuple(nums))
    return b"".join(out)[:size]
