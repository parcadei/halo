"""Tile-local lossless archival of raw BF16 bytes on the host."""

from __future__ import annotations

from collections.abc import Buffer
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

_TILE_BYTES = 4096 * 2
_CODEBOOK_SIZE = 7
_DIGEST_SIZE = sha256().digest_size


def _pack_tile(raw: memoryview) -> bytes:
    words = np.frombuffer(raw, dtype="<u2")
    exponents = (words >> 7) & 0xFF
    counts = np.bincount(exponents, minlength=256)
    codebook = np.argsort(-counts, kind="stable")[:_CODEBOOK_SIZE].astype(np.uint8)
    escape_count = words.size - int(counts[codebook].sum())
    if _CODEBOOK_SIZE + _DIGEST_SIZE + (3 * words.size + 7) // 8 + words.size + escape_count >= raw.nbytes:
        return raw.tobytes()

    lookup = np.full(256, _CODEBOOK_SIZE, dtype=np.uint8)
    lookup[codebook] = np.arange(_CODEBOOK_SIZE, dtype=np.uint8)
    codes = lookup[exponents]
    packed = np.packbits(((codes[:, None] >> (0, 1, 2)) & 1).reshape(-1), bitorder="little")
    sign_fraction = (((words >> 8) & 0x80) | (words & 0x7F)).astype(np.uint8)
    escapes = exponents[codes == _CODEBOOK_SIZE].astype(np.uint8)
    return b"".join(
        (codebook.tobytes(), sha256(raw).digest(), packed.tobytes(), sign_fraction.tobytes(), escapes.tobytes())
    )


def _unpack_tile(tile: bytes, dst: memoryview) -> None:
    # Both encodings share the same index entry; length tags raw tiles without adding a header.
    if len(tile) == dst.nbytes:
        dst[:] = tile
        return

    words = np.frombuffer(dst, dtype="<u2")
    code_start = _CODEBOOK_SIZE + _DIGEST_SIZE
    code_end = code_start + (3 * words.size + 7) // 8
    escape_start = code_end + words.size
    if not escape_start <= len(tile) < dst.nbytes:
        raise ValueError("Invalid compressed BF16 tile size")
    encoded = np.frombuffer(tile, dtype=np.uint8)
    bits = np.unpackbits(encoded[code_start:code_end], count=3 * words.size, bitorder="little").reshape(-1, 3)
    codes = bits[:, 0] | (bits[:, 1] << 1) | (bits[:, 2] << 2)
    escaped = codes == _CODEBOOK_SIZE
    if np.count_nonzero(escaped) != len(tile) - escape_start:
        raise ValueError("Invalid BF16 tile escape count")
    exponents = encoded[np.minimum(codes, _CODEBOOK_SIZE - 1)].astype(np.uint16)
    exponents[escaped] = encoded[escape_start:]
    sign_fraction = encoded[code_end:escape_start].astype(np.uint16)
    words[:] = ((sign_fraction & 0x80) << 8) | (exponents << 7) | (sign_fraction & 0x7F)
    if sha256(dst).digest() != tile[_CODEBOOK_SIZE:code_start]:
        raise ValueError("BF16 archive tile checksum mismatch")


@dataclass(frozen=True, slots=True)
class BF16Archive:
    """In-memory BF16 frames sized for direct restore into a raw host buffer."""

    tiles: tuple[bytes, ...]
    nbytes: int

    @classmethod
    def pack(cls, source: Buffer) -> BF16Archive:
        """Pack contiguous little-endian BF16 bytes without converting their values."""
        raw = memoryview(source).cast("B")
        if raw.nbytes % 2:
            raise ValueError("BF16 archive requires whole 16-bit words")
        tiles = tuple(_pack_tile(raw[start : start + _TILE_BYTES]) for start in range(0, raw.nbytes, _TILE_BYTES))
        return cls(tiles, raw.nbytes)

    def unpack_into(self, destination: Buffer) -> None:
        """Restore exact bytes into a writable, contiguous buffer of the original size."""
        dst = memoryview(destination).cast("B")
        if dst.readonly or dst.nbytes != self.nbytes:
            raise ValueError("BF16 archive destination must be writable and match the raw size")
        for start, tile in zip(range(0, dst.nbytes, _TILE_BYTES), self.tiles, strict=True):
            _unpack_tile(tile, dst[start : start + _TILE_BYTES])
