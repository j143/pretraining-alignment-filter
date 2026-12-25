"""Device selection for CUDA, Apple MPS, and CPU."""

from __future__ import annotations

VALID_DEVICES = ("auto", "cuda", "mps", "cpu")


def pick_device(preferred: str = "auto") -> str:
    if preferred not in VALID_DEVICES:
        raise ValueError(f"device must be one of {VALID_DEVICES}")
    if preferred == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        if preferred == "auto":
            return "cpu"
        raise
    cuda_ok = torch.cuda.is_available()
    if preferred == "cuda" or (preferred == "auto" and cuda_ok):
        if not cuda_ok:
            raise ValueError("CUDA is not available")
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    mps_ok = bool(mps and mps.is_available())
    if preferred == "mps" or (preferred == "auto" and mps_ok):
        if not mps_ok:
            raise ValueError("MPS is not available")
        return "mps"
    return "cpu"


def use_bf16(device: str) -> bool:
    """bf16 training is only enabled on CUDA; MPS and CPU train in fp32."""
    if device != "cuda":
        return False
    import torch

    return bool(torch.cuda.is_bf16_supported())
