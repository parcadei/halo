import pytest
import torch

from halo.models.bf16_archive import decode_bf16_archive, encode_bf16_archive


def _bits(values: torch.Tensor) -> torch.Tensor:
    return values.view(torch.uint16)


def test_disabled_archive_uses_raw_words(monkeypatch):
    monkeypatch.setenv("HALO_INKLING2_BF16_ARCHIVE", "0")
    values = torch.tensor([0x0000, 0x8000, 0x7F80, 0xFFFF], dtype=torch.uint16).view(torch.bfloat16)
    archive = encode_bf16_archive(values)
    assert archive[5] == 0
    assert torch.equal(_bits(decode_bf16_archive(archive)), _bits(values))


def test_split_archive_round_trips_raw_escape_words(monkeypatch):
    monkeypatch.setenv("HALO_INKLING2_BF16_ARCHIVE", "1")
    words = [(exponent << 7) | mantissa for exponent in range(7) for mantissa in range(128)] + [(100 << 7) | 1]
    values = torch.tensor(words, dtype=torch.uint16).view(torch.bfloat16)
    archive = encode_bf16_archive(values)
    assert archive[5] == 1
    table_size = archive[7]
    numel = int.from_bytes(archive[8:16], "little")
    codes_start = 24 + table_size
    codes = archive[codes_start : codes_start + (3 * numel + 7) // 8]
    escape_count = 0
    for index in range(numel):
        bit_offset = 3 * index
        byte_offset, bit_in_byte = divmod(bit_offset, 8)
        code = codes[byte_offset] >> bit_in_byte
        if bit_in_byte > 5:
            code |= codes[byte_offset + 1] << (8 - bit_in_byte)
        escape_count += (code & 0b111) == 0b111
    assert escape_count == 1
    assert torch.equal(_bits(decode_bf16_archive(archive)), _bits(values))


def test_every_bf16_encoding_round_trips_bitwise(monkeypatch):
    monkeypatch.setenv("HALO_INKLING2_BF16_ARCHIVE", "1")
    values = torch.arange(1 << 16, dtype=torch.int32).to(torch.uint16)
    raw_archive = encode_bf16_archive(values.view(torch.bfloat16))
    assert raw_archive[5] == 0
    assert torch.equal(_bits(decode_bf16_archive(raw_archive)), values)

    common = torch.full((1 << 16,), (42 << 7) | 1, dtype=torch.uint16)
    values = torch.cat((values, common)).view(torch.bfloat16)
    archive = encode_bf16_archive(values)
    assert archive[5] == 1
    restored = decode_bf16_archive(archive)
    assert torch.equal(_bits(restored), _bits(values))


def test_shape_and_noncontiguous_layout_are_preserved(monkeypatch):
    monkeypatch.setenv("HALO_INKLING2_BF16_ARCHIVE", "1")
    source = torch.arange(24, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16).reshape(4, 6).t()
    restored = decode_bf16_archive(encode_bf16_archive(source))
    assert restored.shape == source.shape
    assert torch.equal(_bits(restored), _bits(source.contiguous()))


def test_empty_scalar_and_no_grad_inputs(monkeypatch):
    monkeypatch.setenv("HALO_INKLING2_BF16_ARCHIVE", "1")
    scalar = torch.tensor(0x8000, dtype=torch.uint16).view(torch.bfloat16).requires_grad_()
    empty = torch.empty((0, 3), dtype=torch.bfloat16)
    with torch.no_grad():
        scalar_restored = decode_bf16_archive(encode_bf16_archive(scalar))
        empty_restored = decode_bf16_archive(encode_bf16_archive(empty))
    assert scalar_restored.shape == () and torch.equal(_bits(scalar_restored), _bits(scalar.detach()))
    assert empty_restored.shape == (0, 3) and empty_restored.numel() == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int32])
def test_non_bf16_input_is_refused(dtype):
    with pytest.raises(TypeError, match="torch.bfloat16"):
        encode_bf16_archive(torch.zeros(2, dtype=dtype))
