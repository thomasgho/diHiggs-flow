import pytest
import torch

from dihiggs_flow import runtime


def test_auto_falls_back_to_cpu_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runtime.resolve_device("auto") == torch.device("cpu")


def test_explicit_cuda_without_a_supported_gpu_fails(monkeypatch):
    monkeypatch.setattr(runtime, "cuda_supported", lambda index=0: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        runtime.resolve_device("cuda")


@pytest.mark.parametrize(
    ("capability", "arch_list", "supported"),
    [
        ((8, 6), ["sm_80", "sm_90"], True),  # same major version, newer minor
        ((5, 2), ["sm_75", "sm_80", "sm_90"], False),  # dropped architecture
        ((12, 0), ["sm_90", "compute_90"], True),  # newer GPU via PTX
        ((7, 5), ["sm_80"], False),
    ],
)
def test_cuda_supported_checks_the_architecture(monkeypatch, capability, arch_list, supported):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=0: capability)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: arch_list)
    assert runtime.cuda_supported() is supported
