"""Device and CUDA graph guards for Triton programmatic dependent launch."""

import pytest
import torch

from halo.kernels import pdl


@pytest.mark.parametrize("probe_ok", [True, False])
def test_pdl_probe_runs_only_outside_capture(monkeypatch: pytest.MonkeyPatch, probe_ok: bool) -> None:
    device = torch.device("cuda:0")
    capturing = True
    probes = []

    def probe(dev: torch.device) -> bool:
        probes.append(dev)
        return probe_ok

    pdl.clear_pdl_cache()
    monkeypatch.setenv("HALO_TRITON_PDL", "1")
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(pdl, "_has_pdl_intrinsics", lambda: True)
    monkeypatch.setattr(pdl, "_probe_pdl_launch", probe)

    try:
        assert not pdl.triton_pdl_enabled("cpu")
        assert not pdl.triton_pdl_enabled(device)
        assert probes == []
        capturing = False
        assert pdl.triton_pdl_enabled(device) is probe_ok
        capturing = True
        assert pdl.triton_pdl_enabled(device) is probe_ok
        assert probes == [device]
        assert pdl.pdl_launch_kwargs(probe_ok) == ({"launch_pdl": True} if probe_ok else {})
        monkeypatch.setenv("HALO_TRITON_PDL", "0")
        assert not pdl.triton_pdl_enabled(device)
    finally:
        pdl.clear_pdl_cache()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
