"""CPU coverage for the fail-closed Triton PDL helper."""

import pytest
import torch

from halo.kernels import pdl


def test_pdl_is_disabled_on_cpu(monkeypatch):
    monkeypatch.setenv("HALO_TRITON_PDL", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pdl.clear_pdl_cache()

    assert not pdl.triton_pdl_enabled(torch.device("cpu"))
    assert pdl.pdl_launch_kwargs(False) == {"USE_PDL": False}


def test_pdl_probe_is_skipped_during_cuda_capture(monkeypatch):
    device = torch.device("cuda", 0)
    monkeypatch.setenv("HALO_TRITON_PDL", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(pdl, "_has_pdl_intrinsics", lambda: True)
    probe_calls = []

    def successful_probe(dev):
        probe_calls.append(dev)
        return True

    monkeypatch.setattr(pdl, "_probe_pdl_launch", successful_probe)
    pdl.clear_pdl_cache()

    assert not pdl.triton_pdl_enabled(device)
    assert probe_calls == []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert pdl.triton_pdl_enabled(device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert pdl.triton_pdl_enabled(device)
    assert probe_calls == [device]
    pdl.clear_pdl_cache()
    assert pdl.pdl_launch_kwargs(False) == {"USE_PDL": False}
    assert pdl.pdl_launch_kwargs(True) == {"USE_PDL": True, "launch_pdl": True}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
