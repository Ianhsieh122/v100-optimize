import os
import pytest
import torch


def _find_v100_device() -> torch.device:
    if "V100_DEVICE_ID" in os.environ:
        idx = int(os.environ["V100_DEVICE_ID"])
        return torch.device(f"cuda:{idx}")
    for i in range(torch.cuda.device_count()):
        if torch.cuda.get_device_capability(i) == (7, 0):
            return torch.device(f"cuda:{i}")
    pytest.skip("No Tesla V100 (sm_70) GPU detected")


def _find_non_sm70_device() -> torch.device | None:
    for i in range(torch.cuda.device_count()):
        if torch.cuda.get_device_capability(i) != (7, 0):
            return torch.device(f"cuda:{i}")
    return None


@pytest.fixture(scope="session")
def v100_device() -> torch.device:
    return _find_v100_device()


@pytest.fixture(scope="session")
def non_sm70_device() -> torch.device | None:
    return _find_non_sm70_device()


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().double().reshape(-1)
    bf = b.detach().double().reshape(-1)
    denom = af.norm() * bf.norm()
    if denom == 0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return (torch.dot(af, bf) / denom).item()
