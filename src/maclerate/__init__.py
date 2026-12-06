"""maclerate: measure and speed up PyTorch on Apple Silicon."""
from .batch import BatchSweep, sweep_batch_size
from .bench import matmul_tflops, run_matmul_bench
from .gate import Gate, check
from .system import system_info
from .tune import TuneReport, tune

__version__ = "0.0.2"
__all__ = ["BatchSweep", "Gate", "TuneReport", "__version__", "check", "matmul_tflops", "run_matmul_bench",
           "sweep_batch_size", "system_info", "tune"]
