"""CPU checks for exact BF16 archival and bounded raw fallback."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from halo.models.bf16_archive import BF16Archive


def test_archive_compressed_round_trip_covers_every_bf16_bit_pattern():
    exponents = np.arange(256, dtype=np.uint16)[:, None] << 7
    sign_fraction = np.arange(256, dtype=np.uint16)
    words = (exponents | ((sign_fraction & 0x80) << 8) | (sign_fraction & 0x7F)).astype("<u2")
    archive = BF16Archive.pack(words)
    # Each frame has sixteen equally frequent exponents; nine take the escape path.
    assert len(archive.tiles) == 16
    assert all(len(tile) < 8192 for tile in archive.tiles)

    restored = np.empty_like(words)
    archive.unpack_into(restored)
    np.testing.assert_array_equal(restored, words)
    assert sha256(restored).digest() == sha256(words).digest()


def test_archive_keeps_incompressible_frame_and_short_tail_raw():
    words = np.arange(8192 + 3, dtype="<u2") * np.uint16(193)
    words[4096:8192] = 0x8000
    archive = BF16Archive.pack(words)

    assert archive.tiles[0] == words[:4096].tobytes()
    assert len(archive.tiles[1]) < 8192
    assert archive.tiles[2] == words[-3:].tobytes()
    restored = np.empty_like(words)
    archive.unpack_into(restored)
    np.testing.assert_array_equal(restored, words)


def test_archive_checks_buffer_size_and_compressed_tile_integrity():
    words = np.full(257, 0x7FC1, dtype="<u2")
    archive = BF16Archive.pack(words)
    restored = bytearray(words.nbytes)
    archive.unpack_into(restored)
    assert restored == words.tobytes()
    with pytest.raises(ValueError, match="raw size"):
        archive.unpack_into(restored[:-1])
    with pytest.raises(ValueError, match="whole 16-bit words"):
        BF16Archive.pack(b"x")

    tile = bytearray(archive.tiles[0])
    tile[-1] ^= 1
    corrupted = replace(archive, tiles=(bytes(tile),))
    with pytest.raises(ValueError, match="checksum"):
        corrupted.unpack_into(restored)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
