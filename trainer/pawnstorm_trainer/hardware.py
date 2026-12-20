"""Best-effort hardware detection for Pawnstorm.

Everything in this module degrades gracefully: information that cannot be
detected is reported as ``None`` (or an empty string) instead of raising.

Detection is cached, so callers can invoke :func:`detect` freely.  Call
``detect.cache_clear()`` to probe again (for example after changing the
hardware or environment).

No CUDA work is performed here: the GPU probe only queries device
properties, and it can be skipped entirely by setting the
``PAWNSTORM_DISABLE_GPU`` environment variable to ``1``.
"""

from __future__ import annotations

import functools
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass

GIB = 1024 ** 3
MIB = 1024 ** 2


@dataclass(frozen=True)
class HardwareInfo:
    """A snapshot of the machine Pawnstorm is running on.

    Any field may be ``None``/empty when the information could not be
    detected, so consumers must handle missing values gracefully.
    """

    cpu_name: str = "Unknown CPU"
    physical_cores: int | None = None
    logical_cores: int | None = None
    ram_total_bytes: int | None = None
    ram_available_bytes: int | None = None
    gpu_name: str | None = None
    gpu_vram_bytes: int | None = None
    os_name: str = ""
    machine: str = ""

    @property
    def ram_total_gib(self) -> float | None:
        """Total physical RAM in GiB, or ``None`` if unknown."""
        return None if self.ram_total_bytes is None else self.ram_total_bytes / GIB

    @property
    def ram_available_gib(self) -> float | None:
        """Currently available RAM in GiB, or ``None`` if unknown."""
        return None if self.ram_available_bytes is None else self.ram_available_bytes / GIB

    @property
    def gpu_vram_gib(self) -> float | None:
        """GPU VRAM in GiB, or ``None`` if unknown."""
        return None if self.gpu_vram_bytes is None else self.gpu_vram_bytes / GIB

    @property
    def has_gpu(self) -> bool:
        """True when a GPU with a known amount of VRAM was detected."""
        return bool(self.gpu_name) and bool(self.gpu_vram_bytes)

    @property
    def core_count(self) -> int:
        """Best available core count, always at least 1."""
        return max(1, self.physical_cores or self.logical_cores or 1)


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------

def _cpu_name() -> str:
    """Human readable CPU name (Windows registry, with platform fallbacks)."""
    if os.name == "nt":
        try:
            import winreg

            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            name = str(value).strip().strip("\x00").strip()
            if name:
                return name
        except OSError:
            pass

    for candidate in (platform.processor(), platform.uname().processor, platform.machine()):
        if candidate and candidate.strip():
            return candidate.strip()
    return "Unknown CPU"


def _windows_physical_cores() -> int | None:
    """Count physical cores on Windows via GetLogicalProcessorInformationEx."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        query = kernel32.GetLogicalProcessorInformationEx
        query.argtypes = [wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
        query.restype = wintypes.BOOL

        relation_processor_core = 0
        length = wintypes.DWORD(0)
        query(relation_processor_core, None, ctypes.byref(length))
        if not length.value:
            return None

        buffer = ctypes.create_string_buffer(length.value)
        if not query(relation_processor_core, buffer, ctypes.byref(length)):
            return None

        raw = buffer.raw[: length.value]
        cores = 0
        offset = 0
        while offset + 8 <= len(raw):
            relationship, size = struct.unpack_from("<II", raw, offset)
            if relationship == relation_processor_core:
                cores += 1
            if size <= 0:
                break
            offset += size
        return cores or None
    except Exception:
        return None


def _linux_physical_cores() -> int | None:
    """Count physical cores on Linux from /proc/cpuinfo."""
    try:
        cores: set[tuple[str | None, str | None]] = set()
        physical_id = core_id = None
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                key, _, value = line.partition(":")
                key, value = key.strip(), value.strip()
                if key == "physical id":
                    physical_id = value
                elif key == "core id":
                    core_id = value
                elif not line.strip() and core_id is not None:
                    cores.add((physical_id, core_id))
                    physical_id = core_id = None
        if core_id is not None:
            cores.add((physical_id, core_id))
        return len(cores) or None
    except OSError:
        return None


def _macos_physical_cores() -> int | None:
    """Count physical cores on macOS via sysctl."""
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "hw.physicalcpu"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            value = int(proc.stdout.strip())
            return value if value > 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def _physical_cores(logical: int | None) -> int | None:
    """Estimate physical cores from OS APIs, falling back to a heuristic."""
    if os.name == "nt":
        cores = _windows_physical_cores()
    elif sys.platform.startswith("linux"):
        cores = _linux_physical_cores()
    elif sys.platform == "darwin":
        cores = _macos_physical_cores()
    else:
        cores = None
    if cores:
        return cores

    # Heuristic fallback: assume SMT (two logical threads per core).
    if logical and logical > 1 and logical % 2 == 0:
        return logical // 2
    return logical


# ---------------------------------------------------------------------------
# RAM
# ---------------------------------------------------------------------------

def _memory_info() -> tuple[int | None, int | None]:
    """Return ``(total_bytes, available_bytes)`` of RAM, or ``(None, None)``."""
    if os.name != "nt":
        return None, None
    try:
        import ctypes
        from ctypes import wintypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None, None
        return int(status.ullTotalPhys), int(status.ullAvailPhys)
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# GPU (probe only -- nothing is ever allocated or run on the GPU)
# ---------------------------------------------------------------------------

def _gpu_via_torch() -> tuple[str | None, int | None]:
    """Query CUDA device 0 through torch, if torch and CUDA are present."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None, None
        props = torch.cuda.get_device_properties(0)
        name = str(props.name).strip()
        vram = int(props.total_memory)
        return (name or None), (vram or None)
    except Exception:
        return None, None


_MEMORY_UNITS = {
    "mib": MIB,
    "mb": 10 ** 6,
    "gib": GIB,
    "gb": 10 ** 9,
}


def _gpu_via_nvidia_smi() -> tuple[str | None, int | None]:
    """Fallback GPU query using the nvidia-smi executable."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None, None
    try:
        kwargs: dict = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            [executable, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            **kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None, None

    name, _, memory = proc.stdout.strip().splitlines()[0].partition(",")
    name = name.strip()
    vram = None
    match = re.search(r"(\d+(?:\.\d+)?)\s*(MiB|GiB|MB|GB)", memory, re.IGNORECASE)
    if match:
        vram = int(float(match.group(1)) * _MEMORY_UNITS[match.group(2).lower()])
    return (name or None), (vram or None)


def _gpu_info() -> tuple[str | None, int | None]:
    """Lazily detect the first GPU without ever running work on it."""
    if os.environ.get("PAWNSTORM_DISABLE_GPU", "").strip().lower() in {"1", "true", "yes"}:
        return None, None
    name, vram = _gpu_via_torch()
    if name:
        return name, vram
    return _gpu_via_nvidia_smi()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def detect() -> HardwareInfo:
    """Detect the current hardware once and cache the result."""
    logical = os.cpu_count() or None
    total_ram, available_ram = _memory_info()
    gpu_name, gpu_vram = _gpu_info()
    uname = platform.uname()
    return HardwareInfo(
        cpu_name=_cpu_name(),
        physical_cores=_physical_cores(logical),
        logical_cores=logical,
        ram_total_bytes=total_ram,
        ram_available_bytes=available_ram,
        gpu_name=gpu_name,
        gpu_vram_bytes=gpu_vram,
        os_name=platform.platform(),
        machine=uname.machine or platform.machine() or "",
    )


def summary(hardware: HardwareInfo | None = None) -> str:
    """Return a short multi-line human readable hardware summary."""
    hardware = hardware or detect()

    if hardware.physical_cores and hardware.logical_cores:
        cores = f"{hardware.physical_cores} physical / {hardware.logical_cores} logical cores"
    elif hardware.logical_cores:
        cores = f"{hardware.logical_cores} logical cores"
    else:
        cores = "cores unknown"

    if hardware.ram_total_bytes is None:
        ram = "unknown"
    else:
        ram = f"{hardware.ram_total_bytes / GIB:.1f} GiB total"
        if hardware.ram_available_bytes is not None:
            ram += f", {hardware.ram_available_bytes / GIB:.1f} GiB available"

    if hardware.gpu_name:
        gpu = hardware.gpu_name
        if hardware.gpu_vram_bytes:
            gpu += f" ({hardware.gpu_vram_bytes / GIB:.1f} GiB VRAM)"
    else:
        gpu = "none detected (CPU only)"

    return "\n".join(
        [
            "Pawnstorm hardware",
            f"  CPU: {hardware.cpu_name} [{cores}]",
            f"  RAM: {ram}",
            f"  GPU: {gpu}",
            f"  OS:  {hardware.os_name or platform.platform()} [{hardware.machine or 'unknown'}]",
        ]
    )
