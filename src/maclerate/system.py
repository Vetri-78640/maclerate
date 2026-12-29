"""What machine are we on? Uses only the standard library and, if present, torch and mlx."""
import importlib.metadata as md
import platform
import subprocess


def _sysctl(name):
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def _version(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def system_info():
    """Return a plain dict describing the machine and the installed ML libraries."""
    mem = _sysctl("hw.memsize")
    info = {
        "platform": platform.system(),
        "machine": platform.machine(),
        "macos": platform.mac_ver()[0] or None,
        "chip": _sysctl("machdep.cpu.brand_string"),
        "memory_gb": round(int(mem) / 2**30, 1) if mem and mem.isdigit() else None,
        "cpu_cores": _sysctl("hw.ncpu"),
        "python": platform.python_version(),
        "torch": _version("torch"),
        "mlx": _version("mlx"),
    }
    try:
        import torch
        info["mps_available"] = bool(torch.backends.mps.is_available())
    except Exception:
        info["mps_available"] = False
    return info
