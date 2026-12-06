import argparse
import json

from . import __version__
from .bench import run_matmul_bench
from .system import system_info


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
            print("\n".join(f"{k}: {v}" for k, v in result["matmul_tflops"].items()))

if __name__ == "__main__":
    main()
