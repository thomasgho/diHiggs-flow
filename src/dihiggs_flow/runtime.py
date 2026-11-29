import logging
import random

import numpy as np
import torch

log = logging.getLogger(__name__)


def cuda_supported(index: int = 0) -> bool:
    """True if CUDA is available and this PyTorch build has kernels for the GPU.

    Recent PyTorch wheels drop older architectures. On such a GPU
    ``torch.cuda.is_available()`` is still true, but the first kernel fails.
    """
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(index)
    capability = major * 10 + minor
    for arch in torch.cuda.get_arch_list():
        kind, _, version = arch.partition("_")
        # sm_XY runs on exactly that architecture family; compute_XY (PTX) is
        # compiled just in time for any newer one.
        if kind == "sm" and int(version) // 10 == major and int(version) <= capability:
            return True
        if kind == "compute" and int(version) <= capability:
            return True
    return False


def resolve_device(name: str) -> torch.device:
    """``auto`` picks a supported GPU if there is one; otherwise the named device is used."""
    if name == "auto":
        if cuda_supported():
            return torch.device("cuda")
        if torch.cuda.is_available():
            log.warning(
                "%s is not supported by this PyTorch build; using the CPU",
                torch.cuda.get_device_name(0),
            )
        return torch.device("cpu")

    device = torch.device(name)
    if device.type == "cuda" and not cuda_supported(device.index or 0):
        raise RuntimeError(f"device {name!r} was requested but no supported CUDA GPU is available")
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)  # noqa: NPY002 - for libraries using the global RNG
    torch.manual_seed(seed)
