"""maclerate: measure and speed up PyTorch on Apple Silicon."""
from .batch import BatchSweep, sweep_batch_size
from .bench import matmul_tflops, run_matmul_bench
from .compile_probe import CompileProbe, probe_compile
from .doctor import DoctorReport, doctor
from .gate import Gate, check
from .system import system_info
from .tune import TuneReport, tune

__version__ = "0.0.5"
__all__ = ["BatchSweep", "CompileProbe", "DoctorReport", "Gate", "TuneReport", "__version__", "check", "doctor",
           "matmul_tflops", "probe_compile", "run_matmul_bench", "sweep_batch_size", "system_info", "tune"]
