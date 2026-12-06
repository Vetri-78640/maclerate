"""Raw matrix-multiply throughput per precision, the first measurement maclerate makes."""
import statistics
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


def run_matmul_bench(device=None, n=None, iters=20, repeats=5):
    """Return per-precision TFLOPS as median, min and max over `repeats` runs.

    A single run varies by up to about 15 percent with load and temperature on a laptop, so one number is not a result.
    A precision the backend cannot run is reported as "failed: <ErrorName>", never hidden and never a crash.
    """
    device = _device(device)
    n = n or (4096 if device != "cpu" else 1024)
    out = {"device": device, "n": n, "repeats": repeats}
    for name, dt in DTYPES.items():
        try:
            runs = [matmul_tflops(dt, n=n, iters=iters, device=device) for _ in range(repeats)]
            out[name] = {"median": round(statistics.median(runs), 3), "min": round(min(runs), 3),
                         "max": round(max(runs), 3)}
        except Exception as exc:  # unsupported dtype on this backend
            out[name] = f"failed: {type(exc).__name__}"
    return out
