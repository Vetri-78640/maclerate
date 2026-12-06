import argparse
import json

from . import __version__
from .bench import run_matmul_bench
from .system import system_info


def format_bench(bench):
    """One readable line per precision; a failed precision shows its error instead of a number."""
    lines = [f"device: {bench['device']}, matrix size {bench['n']}, {bench['repeats']} runs each"]
    for name in ("fp32", "fp16", "bf16"):
        v = bench[name]
        if isinstance(v, dict):
            lines.append(f"{name}: {v['median']} TFLOPS (min {v['min']}, max {v['max']})")
        else:
            lines.append(f"{name}: {v}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(prog="maclerate", description="Measure and speed up PyTorch on Apple Silicon.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="describe this machine")
    b = sub.add_parser("bench", help="matrix-multiply throughput per precision")
    b.add_argument("--json", action="store_true", help="print the result as one JSON document (for results/)")
    args = p.parse_args(argv)
    if args.cmd == "info":
        print(json.dumps(system_info(), indent=2))
    else:
        result = {"maclerate": __version__, "system": system_info(), "matmul_tflops": run_matmul_bench()}
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(format_bench(result["matmul_tflops"]))

if __name__ == "__main__":
    main()
