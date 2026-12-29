import argparse
import json
import sys

from . import __version__
from .bench import run_matmul_bench
from .doctor import doctor
from .results import build_table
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
    d = sub.add_parser("doctor", help="find training steps that are silently wrong on this Mac and torch version")
    d.add_argument("--json", action="store_true", help="print the result as one JSON document (for results/doctor/)")
    t = sub.add_parser("table", help="print the Markdown table of a results folder")
    t.add_argument("folder", nargs="?", default="results")
    args = p.parse_args(argv)
    if args.cmd == "table":
        print(build_table(args.folder), end="")
    elif args.cmd == "info":
        print(json.dumps(system_info(), indent=2))
    elif args.cmd == "doctor":
        if not system_info()["mps_available"]:
            print("maclerate doctor needs an Apple GPU, and torch does not see one here.", file=sys.stderr)
            return 2
        report = doctor()
        print(json.dumps({"maclerate": __version__, **report.to_dict()}, indent=2) if args.json else report)
        return 0 if report.ok else 1
    else:
        result = {"maclerate": __version__, "system": system_info(), "matmul_tflops": run_matmul_bench()}
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(format_bench(result["matmul_tflops"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
