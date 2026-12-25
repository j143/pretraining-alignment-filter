import pytest

from apdf.device import pick_device, use_bf16


def test_cpu_is_always_available():
    assert pick_device("cpu") == "cpu"


def test_invalid_device_is_rejected():
    with pytest.raises(ValueError, match="device"):
        pick_device("tpu")


def test_auto_returns_known_device():
    assert pick_device("auto") in ("cuda", "mps", "cpu")


def test_bf16_is_off_for_mps_and_cpu():
    assert use_bf16("mps") is False
    assert use_bf16("cpu") is False
