"""maclerate: measure and speed up PyTorch on Apple Silicon."""
from .bench import matmul_tflops, run_matmul_bench
from .system import system_info

__version__ = "0.0.1"
__all__ = ["matmul_tflops", "run_matmul_bench", "system_info", "__version__"]
