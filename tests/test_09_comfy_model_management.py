"""ComfyUI comfy.model_management capability hook tests (tests/test_09)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import types

import pytest
import torch

import volta_native
from volta_native.patch_comfy_model_management import install_comfy_model_management_patches


def _make_mock_comfy_model_management() -> types.ModuleType:
    """Build a faithful minimal replica of ComfyUI's comfy.model_management probes."""
    mm = types.ModuleType("comfy.model_management")
    mm.FORCE_FP32 = False
    mm.SUPPORT_FP8_OPS = False
    mm.torch_version_numeric = (2, 12)
    mm.WINDOWS = sys.platform == "win32"

    def is_nvidia():
        return bool(torch.version.cuda)

    def cpu_mode():
        return False

    def mps_mode():
        return False

    def is_device_cpu(device):
        return hasattr(device, "type") and device.type == "cpu"

    def get_supported_float8_types():
        float8_types = []
        for name in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz", "float8_e8m0fnu"):
            dt = getattr(torch, name, None)
            if dt is not None:
                float8_types.append(dt)
        return float8_types

    def should_use_bf16(device=None, model_params=0, prioritize_performance=True, manual_cast=False):
        if device is not None and is_device_cpu(device):
            return False
        if mm.FORCE_FP32:
            return False
        props = torch.cuda.get_device_properties(device)
        if props.major >= 8:
            return True
        if torch.cuda.is_bf16_supported() and manual_cast and not prioritize_performance:
            return True
        return False

    def supports_fp8_compute(device=None):
        if is_device_cpu(device):
            return False
        if mm.SUPPORT_FP8_OPS:
            return True
        if not is_nvidia():
            return False
        props = torch.cuda.get_device_properties(device)
        if props.major >= 9:
            return True
        if props.major < 8 or props.minor < 9:
            return False
        return True

    def supports_nvfp4_compute(device=None):
        if is_device_cpu(device):
            return False
        if not is_nvidia():
            return False
        props = torch.cuda.get_device_properties(device)
        return props.major >= 10

    def supports_mxfp8_compute(device=None):
        if is_device_cpu(device):
            return False
        if not is_nvidia():
            return False
        props = torch.cuda.get_device_properties(device)
        return props.major >= 10

    def get_disabled_quant_formats(device=None):
        disabled = set()
        if not mm.supports_nvfp4_compute(device):
            disabled.add("nvfp4")
        if not mm.supports_mxfp8_compute(device):
            disabled.add("mxfp8")
        if not mm.supports_fp8_compute(device):
            disabled.add("float8_e4m3fn")
            disabled.add("float8_e5m2")
        return disabled

    mm.is_nvidia = is_nvidia
    mm.cpu_mode = cpu_mode
    mm.mps_mode = mps_mode
    mm.is_device_cpu = is_device_cpu
    mm.get_supported_float8_types = get_supported_float8_types
    mm.FLOAT8_TYPES = get_supported_float8_types()
    mm.should_use_bf16 = should_use_bf16
    mm.supports_fp8_compute = supports_fp8_compute
    mm.supports_nvfp4_compute = supports_nvfp4_compute
    mm.supports_mxfp8_compute = supports_mxfp8_compute
    mm.get_disabled_quant_formats = get_disabled_quant_formats
    return mm


def _run_fresh_py(
    script: str,
    env_overrides: dict[str, str] | None = None,
    pythonpath: Path | None = None,
    check: bool = True,
):
    env = os.environ.copy()
    for k in ("VOLTA_NATIVE_DISABLE", "VOLTA_NATIVE_STRICT", "VOLTA_NATIVE_LOG"):
        env.pop(k, None)
    if pythonpath is not None:
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(pythonpath) + (os.pathsep + existing if existing else "")
    if env_overrides:
        env.update(env_overrides)
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if check and res.returncode != 0:
        raise AssertionError(
            f"Subprocess failed (rc={res.returncode})\n--- STDOUT ---\n{res.stdout}\n--- STDERR ---\n{res.stderr}"
        )
    return res


def _write_synthetic_comfy_pkg(root: Path) -> None:
    comfy_dir = root / "comfy"
    comfy_dir.mkdir(parents=True, exist_ok=True)
    (comfy_dir / "__init__.py").write_text("", encoding="utf-8")
    # Mirrors real ComfyUI comfy/model_management.py ordering:
    # imports torch & comfy_kitchen BEFORE defining should_use_bf16 / supports_fp8_compute / supports_nvfp4_compute
    (comfy_dir / "model_management.py").write_text(
        """
import torch
import comfy_kitchen as ck  # noqa: F401

FORCE_FP32 = False
SUPPORT_FP8_OPS = False

def get_supported_float8_types():
    out = []
    for name in ("float8_e4m3fn", "float8_e5m2"):
        dt = getattr(torch, name, None)
        if dt is not None:
            out.append(dt)
    return out

FLOAT8_TYPES = get_supported_float8_types()

def is_nvidia():
    return bool(torch.version.cuda)

def cpu_mode():
    return False

def mps_mode():
    return False

def is_device_cpu(device):
    return hasattr(device, "type") and device.type == "cpu"

def should_use_bf16(device=None, model_params=0, prioritize_performance=True, manual_cast=False):
    if device is not None and is_device_cpu(device):
        return False
    if FORCE_FP32:
        return False
    return torch.cuda.get_device_properties(device).major >= 8

def supports_fp8_compute(device=None):
    if is_device_cpu(device):
        return False
    props = torch.cuda.get_device_properties(device)
    return props.major >= 9 or (props.major == 8 and props.minor >= 9)

def supports_nvfp4_compute(device=None):
    if is_device_cpu(device):
        return False
    return torch.cuda.get_device_properties(device).major >= 10
""",
        encoding="utf-8",
    )


def test_patch_comfy_mm_sm70_and_mixed_gpu_safety(v100_device, non_sm70_device):
    """Verify sm_70 enables BF16/FP8/NVFP4 while non-sm_70, CPU, FORCE_FP32, and disable() stay untouched."""
    mm = _make_mock_comfy_model_management()

    # Before patching: stock ComfyUI logic blocks BF16/FP8/NVFP4 on sm_70
    assert mm.should_use_bf16(v100_device) is False
    assert mm.supports_fp8_compute(v100_device) is False
    assert mm.supports_nvfp4_compute(v100_device) is False

    assert install_comfy_model_management_patches(mm) is True
    # Idempotent
    assert install_comfy_model_management_patches(mm) is True
    assert mm._volta_native_patched is True

    # Truthful device capability never spoofed
    assert torch.cuda.get_device_capability(v100_device) == (7, 0)

    # Explicit sm_70 device (torch.device, int, str)
    for dev in (v100_device, v100_device.index, f"cuda:{v100_device.index}"):
        assert mm.should_use_bf16(dev) is True
        assert mm.supports_fp8_compute(dev) is True
        assert mm.supports_nvfp4_compute(dev) is True

    # MXFP8 remains disabled; float8 types preserved
    assert mm.supports_mxfp8_compute(v100_device) is False
    fp8_types = mm.get_supported_float8_types()
    assert torch.float8_e4m3fn in fp8_types and torch.float8_e5m2 in fp8_types

    # MixedPrecisionOps get_disabled_quant_formats enables nvfp4 + fp8 on sm_70
    disabled_v100 = mm.get_disabled_quant_formats(v100_device)
    assert "nvfp4" not in disabled_v100
    assert "float8_e4m3fn" not in disabled_v100
    assert "float8_e5m2" not in disabled_v100
    assert "mxfp8" in disabled_v100

    # device=None follows current CUDA device
    with torch.cuda.device(v100_device):
        assert mm.should_use_bf16(None) is True
        assert mm.supports_fp8_compute(None) is True
        assert mm.supports_nvfp4_compute(None) is True

    # CPU always False (ComfyUI's is_device_cpu expects torch.device("cpu"))
    cpu_dev = torch.device("cpu")
    assert mm.should_use_bf16(cpu_dev) is False
    assert mm.supports_fp8_compute(cpu_dev) is False
    assert mm.supports_nvfp4_compute(cpu_dev) is False

    # FORCE_FP32=True disables BF16 even on sm_70
    mm.FORCE_FP32 = True
    assert mm.should_use_bf16(v100_device) is False
    mm.FORCE_FP32 = False

    # Non-sm_70 GPU (e.g. RTX 3070 sm_86) stays completely untouched
    if non_sm70_device is not None:
        cap = torch.cuda.get_device_capability(non_sm70_device)
        assert cap != (7, 0)
        assert mm.should_use_bf16(non_sm70_device) is (cap[0] >= 8)
        assert mm.supports_fp8_compute(non_sm70_device) is (cap >= (8, 9))
        assert mm.supports_nvfp4_compute(non_sm70_device) is (cap[0] >= 10)
        disabled_other = mm.get_disabled_quant_formats(non_sm70_device)
        assert "nvfp4" in disabled_other
        assert "float8_e4m3fn" in disabled_other
        with torch.cuda.device(non_sm70_device):
            assert mm.supports_fp8_compute(None) is (cap >= (8, 9))
            assert mm.supports_nvfp4_compute(None) is (cap[0] >= 10)
            assert mm.should_use_bf16(None) is (cap[0] >= 8)

    # volta_native.disable() reverts sm_70 probes to stock behavior
    try:
        volta_native.disable()
        assert mm.should_use_bf16(v100_device) is False
        assert mm.supports_fp8_compute(v100_device) is False
        assert mm.supports_nvfp4_compute(v100_device) is False
    finally:
        volta_native.enable()

    assert mm.should_use_bf16(v100_device) is True
    assert mm.supports_fp8_compute(v100_device) is True
    assert mm.supports_nvfp4_compute(v100_device) is True


@pytest.mark.parametrize(
    "import_stmt",
    [
        "import comfy.model_management as mm",
        "from comfy import model_management as mm",
        "from comfy.model_management import should_use_bf16, supports_fp8_compute, supports_nvfp4_compute",
    ],
)
def test_pth_lazy_hook_patches_comfy_mm_zero_edit(tmp_path, v100_device, non_sm70_device, import_stmt):
    """Fresh subprocess NEVER imports volta_native; .pth hook activates on comfy.model_management."""
    _write_synthetic_comfy_pkg(tmp_path)
    non_sm70_check = ""
    if non_sm70_device is not None:
        non_sm70_check = f"""
other = torch.device("cuda:{non_sm70_device.index}")
assert torch.cuda.get_device_capability(other) == {torch.cuda.get_device_capability(non_sm70_device)}
assert supports_fp8_compute(other) is False
assert supports_nvfp4_compute(other) is False
assert should_use_bf16(other) is True
"""

    if "as mm" in import_stmt:
        bind_fns = """
should_use_bf16 = mm.should_use_bf16
supports_fp8_compute = mm.supports_fp8_compute
supports_nvfp4_compute = mm.supports_nvfp4_compute
assert getattr(mm, "_volta_native_patched", False) is True
"""
    else:
        bind_fns = ""

    script = f"""
import sys
assert "volta_native._C" not in sys.modules
{import_stmt}
{bind_fns}
import torch
import comfy_kitchen as ck

v100 = torch.device("cuda:{v100_device.index}")
assert torch.cuda.get_device_capability(v100) == (7, 0)
assert should_use_bf16(v100) is True
assert supports_fp8_compute(v100) is True
assert supports_nvfp4_compute(v100) is True
assert ck.list_backends()["volta_sm70"]["available"] is True
{non_sm70_check}
print("CMM_HOOK_OK")
"""
    res = _run_fresh_py(script, pythonpath=tmp_path)
    assert "CMM_HOOK_OK" in res.stdout


def test_pth_lazy_hook_respects_disable_flag(tmp_path, v100_device):
    """VOLTA_NATIVE_DISABLE=1 leaves comfy.model_management completely unpatched."""
    _write_synthetic_comfy_pkg(tmp_path)
    script = f"""
import sys
import comfy.model_management as mm
import torch

assert "volta_native._C" not in sys.modules
assert getattr(mm, "_volta_native_patched", False) is False
v100 = torch.device("cuda:{v100_device.index}")
assert mm.should_use_bf16(v100) is False
assert mm.supports_fp8_compute(v100) is False
assert mm.supports_nvfp4_compute(v100) is False
print("CMM_DISABLE_OK")
"""
    res = _run_fresh_py(script, env_overrides={"VOLTA_NATIVE_DISABLE": "1"}, pythonpath=tmp_path)
    assert "CMM_DISABLE_OK" in res.stdout


def test_pth_lazy_hook_logs_when_enabled(tmp_path, v100_device):
    """VOLTA_NATIVE_LOG=1 emits patch confirmation when comfy.model_management loads."""
    _write_synthetic_comfy_pkg(tmp_path)
    script = f"""
import comfy.model_management as mm
import torch
v100 = torch.device("cuda:{v100_device.index}")
assert mm.should_use_bf16(v100) is True
print("CMM_LOG_OK")
"""
    res = _run_fresh_py(script, env_overrides={"VOLTA_NATIVE_LOG": "1"}, pythonpath=tmp_path)
    assert "CMM_LOG_OK" in res.stdout
    assert "[volta_native] patched comfy.model_management capability probes for sm_70" in res.stderr
