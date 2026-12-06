"""Raw matrix-multiply throughput per precision, the first measurement maclerate makes."""
import time

import torch

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def _device(device=None):
    if device:
        return device
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def matmul_tflops(dtype, n=4096, iters=20, device=None):
    """Time n x n matrix multiplies and return TFLOPS (2 n^3 floating point operations each)."""
    device = _device(device)
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    for _ in range(3):  # warm up
        torch.matmul(a, b)
    _sync(device)
    start = time.perf_counter()
    for _ in range(iters):
        torch.matmul(a, b)
    _sync(device)
    return iters * 2 * n ** 3 / (time.perf_counter() - start) / 1e12


def run_matmul_bench(device=None, n=None, iters=20):
    """Return {precision: TFLOPS or error string}. A precision that fails is reported, not hidden."""
    device = _device(device)
    n = n or (4096 if device != "cpu" else 1024)
    out = {"device": device, "n": n}
    for name, dt in DTYPES.items():
        try:
            out[name] = round(matmul_tflops(dt, n=n, iters=iters, device=device), 3)
        except Exception as exc:  # unsupported dtype on this backend
            out[name] = f"failed: {type(exc).__name__}"
    return out
