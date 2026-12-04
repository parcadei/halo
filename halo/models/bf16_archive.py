"""Lossless, opt-in archive representation for BF16 weight tensors.

The split form keeps a seven-entry exponent table, packs three-bit indexes and
stores sign/mantissa bytes separately. Exponents outside the table use a raw
16-bit escape, so every BF16 bit pattern round-trips unchanged.
"""

from __future__ import annotations

import struct
from collections import Counter

import torch

from halo.env import env_flag

_MAGIC = b"H2BA"
_VERSION = 1
_RAW_MODE = 0
_SPLIT_MODE = 1
_CODE_BITS = 3
_ESCAPE_CODE = 0b111
_MAX_TABLE_ENTRIES = _ESCAPE_CODE
_HEADER = struct.Struct("<4sBBBBQ")
_U64 = struct.Struct("<Q")


def bf16_archive_enabled() -> bool:
    """Whether the Inkling 2 BF16 archive is enabled; the default is the raw path."""
    return env_flag("HALO_INKLING2_BF16_ARCHIVE", default=False)


def _raw_bytes(tensor: torch.Tensor) -> bytes:
    """Return contiguous little-endian BF16 words without changing their bits."""
    words = tensor.detach().cpu().contiguous().view(torch.uint16)
    return words.numpy().astype("<u2", copy=False).tobytes()


def _shape_header(shape: tuple[int, ...], numel: int, mode: int, table_size: int) -> bytes:
    if len(shape) > 255:
        raise ValueError(f"BF16 archive supports at most 255 dimensions, got {len(shape)}")
    return _HEADER.pack(_MAGIC, _VERSION, mode, len(shape), table_size, numel) + b"".join(
        _U64.pack(int(size)) for size in shape
    )


def _split_payload(raw: bytes, numel: int) -> tuple[bytes, bytes, bytes]:
    exponents = Counter((word >> 7) & 0xFF for (word,) in struct.iter_unpack("<H", raw))
    table = tuple(exponent for exponent, _ in exponents.most_common(_MAX_TABLE_ENTRIES))
    table_index = {exponent: index for index, exponent in enumerate(table)}
    codes = bytearray((numel * _CODE_BITS + 7) // 8)
    payload = bytearray()
    for index, (word,) in enumerate(struct.iter_unpack("<H", raw)):
        code = table_index.get(word >> 7 & 0xFF, _ESCAPE_CODE)
        if code == _ESCAPE_CODE:
            payload.extend(struct.pack("<H", word))
        else:
            payload.append((word >> 15 << 7) | (word & 0x7F))
        bit_offset = index * _CODE_BITS
        byte_offset, bit_in_byte = divmod(bit_offset, 8)
        codes[byte_offset] |= (code << bit_in_byte) & 0xFF
        if bit_in_byte > 8 - _CODE_BITS:
            codes[byte_offset + 1] |= code >> (8 - bit_in_byte)
    return bytes(table), bytes(codes), bytes(payload)


def encode_bf16_archive(tensor: torch.Tensor) -> bytes:
    """Encode a BF16 tensor, using raw words unless the archive flag is enabled.

    The encoded bytes include shape and mode metadata. Non-contiguous tensors are
    read in logical order; the decoder returns a contiguous tensor with that shape.
    """
    if tensor.dtype != torch.bfloat16:
        raise TypeError(f"BF16 archive requires torch.bfloat16, got {tensor.dtype}")
    shape = tuple(int(size) for size in tensor.shape)
    numel = tensor.numel()
    raw = _raw_bytes(tensor)
    if numel and bf16_archive_enabled():
        table, codes, payload = _split_payload(raw, numel)
        if len(table) + len(codes) + len(payload) < len(raw):
            return b"".join((_shape_header(shape, numel, _SPLIT_MODE, len(table)), table, codes, payload))
    return _shape_header(shape, numel, _RAW_MODE, 0) + raw


def _read_header(archive: bytes) -> tuple[int, tuple[int, ...], int, int, int]:
    if len(archive) < _HEADER.size:
        raise ValueError("BF16 archive is truncated before its header")
    magic, version, mode, rank, table_size, numel = _HEADER.unpack_from(archive)
    if magic != _MAGIC or version != _VERSION:
        raise ValueError("BF16 archive has an unsupported magic or version")
    if mode not in (_RAW_MODE, _SPLIT_MODE):
        raise ValueError(f"BF16 archive has an unsupported mode {mode}")
    if mode == _RAW_MODE and table_size:
        raise ValueError("raw BF16 archive cannot carry an exponent table")
    if mode == _SPLIT_MODE and not 1 <= table_size <= _MAX_TABLE_ENTRIES:
        raise ValueError("split BF16 archive has an invalid exponent table size")
    offset = _HEADER.size
    shape = []
    for _ in range(rank):
        if offset + _U64.size > len(archive):
            raise ValueError("BF16 archive is truncated in its shape")
        (size,) = _U64.unpack_from(archive, offset)
        shape.append(size)
        offset += _U64.size
    expected_numel = 1
    for size in shape:
        expected_numel *= size
    if expected_numel != numel:
        raise ValueError("BF16 archive shape does not match its element count")
    return mode, tuple(shape), table_size, numel, offset


def _words_to_tensor(raw: bytearray, shape: tuple[int, ...], device: torch.device | str | None) -> torch.Tensor:
    if len(raw) % 2:
        raise ValueError("BF16 archive has an odd number of data bytes")
    if not raw:
        return torch.empty(shape, dtype=torch.bfloat16, device=device)
    words = torch.frombuffer(raw, dtype=torch.uint8).view(torch.uint16)
    tensor = words.view(torch.bfloat16).reshape(shape)
    return tensor if device is None else tensor.to(device)


def _decode_split(archive: bytes, table: bytes, codes: bytes, numel: int) -> bytearray:
    raw = bytearray(2 * numel)
    payload_offset = 0
    for index in range(numel):
        bit_offset = index * _CODE_BITS
        byte_offset, bit_in_byte = divmod(bit_offset, 8)
        code = codes[byte_offset] >> bit_in_byte
        if bit_in_byte > 8 - _CODE_BITS:
            code |= codes[byte_offset + 1] << (8 - bit_in_byte)
        code &= (1 << _CODE_BITS) - 1
        output_offset = 2 * index
        if code == _ESCAPE_CODE:
            if payload_offset + 2 > len(archive):
                raise ValueError("split BF16 archive is truncated in a raw escape")
            raw[output_offset : output_offset + 2] = archive[payload_offset : payload_offset + 2]
            payload_offset += 2
            continue
        if code >= len(table):
            raise ValueError("split BF16 archive contains an invalid exponent code")
        if payload_offset >= len(archive):
            raise ValueError("split BF16 archive is truncated in its payload")
        payload = archive[payload_offset]
        payload_offset += 1
        word = (table[code] << 7) | (payload & 0x7F) | (payload >> 7 << 15)
        raw[output_offset : output_offset + 2] = struct.pack("<H", word)
    if payload_offset != len(archive):
        raise ValueError("split BF16 archive has trailing payload bytes")
    return raw


def decode_bf16_archive(
    archive: bytes | bytearray | memoryview, device: torch.device | str | None = None
) -> torch.Tensor:
    """Decode an archive and return a BF16 tensor with the original shape and bits."""
    archive = bytes(archive)
    mode, shape, table_size, numel, offset = _read_header(archive)
    if mode == _RAW_MODE:
        raw = archive[offset:]
        if len(raw) != 2 * numel:
            raise ValueError("raw BF16 archive has an unexpected data length")
        return _words_to_tensor(bytearray(raw), shape, device)
    table_end = offset + table_size
    code_end = table_end + (numel * _CODE_BITS + 7) // 8
    if code_end > len(archive):
        raise ValueError("split BF16 archive is truncated before its payload")
    raw = _decode_split(archive[code_end:], archive[offset:table_end], archive[table_end:code_end], numel)
    return _words_to_tensor(raw, shape, device)
