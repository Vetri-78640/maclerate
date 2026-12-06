"""Community results: validate results/*.json and build the Markdown table."""
import json
import re
from pathlib import Path

PRIVATE = re.compile(r"/(Users|home)/[^/\s\"]+|[A-Za-z]:\\Users\\|[\w.+-]+@[\w-]+\.[\w.]+")
PRECISIONS = ("fp32", "fp16", "bf16")


def load(path):
    return json.loads(Path(path).read_text())


def private_text(path):
    """Return the first piece of personal-looking text (home path, email address) in a file, or None."""
    m = PRIVATE.search(Path(path).read_text())
    return m.group(0) if m else None


def _row(path):
    d = load(path)
    s, m = d["system"], d["matmul_tflops"]
    cells = [s.get("chip") or s["machine"], f"{s['memory_gb']:g}" if s.get("memory_gb") else "?"]
    for p in PRECISIONS:
        v = m[p]
        cells.append(f"{v['median']:.2f}" if isinstance(v, dict) else v)
    f32, f16 = m["fp32"], m["fp16"]
    ok = isinstance(f32, dict) and isinstance(f16, dict)
    cells.append(f"{f16['median'] / f32['median']:.2f}" if ok else "-")
    cells += [m["device"], s["torch"]]
    return cells


def build_table(folder):
    """Markdown table of every results/*.json, sorted by chip and memory so the output is deterministic."""
    rows = sorted(_row(p) for p in Path(folder).glob("*.json") if p.name != "schema.json")
    head = ["Chip", "Memory GB", "fp32 TFLOPS", "fp16 TFLOPS", "bf16 TFLOPS", "fp16/fp32", "Device", "torch"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"
