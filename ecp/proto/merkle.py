"""Merkle commitment to the n fragments of one object.

    leaf_i = SHA-256(0x00 || i as 4-byte big-endian || fragment_i)
    node   = SHA-256(0x01 || left || right)

Leaves are padded to a power of two with SHA-256(0x02). The index is hashed
into the leaf, so a fragment only verifies at its own position: a valid
fragment presented under another index fails.
"""

from __future__ import annotations

import hashlib
import hmac

EMPTY = hashlib.sha256(b"\x02").digest()


def leaf_hash(index: int, data: bytes) -> bytes:
    h = hashlib.sha256(b"\x00")
    h.update(int(index).to_bytes(4, "big"))
    h.update(data)
    return h.digest()


def node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


def depth(n: int) -> int:
    """Number of sibling hashes in a proof for n leaves."""
    if n < 1:
        raise ValueError("need at least one leaf")
    return (n - 1).bit_length()


def build(fragments) -> tuple:
    """Return (root, proofs); proofs[i] lists sibling hashes from leaf i upwards."""
    n = len(fragments)
    d = depth(n)
    level = [leaf_hash(i, f) for i, f in enumerate(fragments)] + [EMPTY] * ((1 << d) - n)
    levels = [level]
    while len(level) > 1:
        level = [node_hash(level[j], level[j + 1]) for j in range(0, len(level), 2)]
        levels.append(level)
    proofs = []
    for i in range(n):
        path, pos = [], i
        for lv in levels[:-1]:
            path.append(lv[pos ^ 1])
            pos >>= 1
        proofs.append(path)
    return levels[-1][0], proofs


def verify(root: bytes, n: int, index: int, data: bytes, proof) -> bool:
    """True if `data` is fragment `index` of the object committed by `root`."""
    if not 0 <= index < n or len(proof) != depth(n):
        return False
    h, pos = leaf_hash(index, data), index
    for sib in proof:
        if len(sib) != 32:
            return False
        h = node_hash(sib, h) if pos & 1 else node_hash(h, sib)
        pos >>= 1
    return hmac.compare_digest(h, root)


def encode_proof(proof) -> str:
    return "".join(p.hex() for p in proof)


def decode_proof(text: str) -> list:
    raw = bytes.fromhex(text)
    if len(raw) % 32:
        raise ValueError("proof length is not a multiple of 32 bytes")
    return [raw[i:i + 32] for i in range(0, len(raw), 32)]
