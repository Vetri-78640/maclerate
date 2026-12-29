"""Re-run every wrong result alone in a fresh process, so that a busy GPU or earlier jobs cannot be the cause.

confirm.py results/torch2.16.0.jsonl   (run by confirm.sh with the matching torch version, one version at a time)
"""
import json
import os
import subprocess
import sys

LIMIT = {"fp32": 1e-3, "compile": 1e-3, "fp16": 0.1, "bf16": 0.5}


def is_wrong(x):
    if "wrong" in x:
        return x["wrong"]
    return "out_err" in x and max(x["out_err"], x["grad_err"]) > LIMIT[x["id"].rsplit("/", 1)[1]]


def one(i):
    from published import PUBLISHED
    from sweep import quiet_abort, run_pattern
    quiet_abort()
    if i.startswith("published/"):
        return PUBLISHED[i.split("/", 1)[1]]()
    _, name, size, mode = i.split("/")
    return run_pattern(name, int(size == "large"), mode)


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        print(json.dumps({"id": sys.argv[2], **one(sys.argv[2])}))
    else:
        rows = [json.loads(line) for line in open(sys.argv[1])]
        out = sys.argv[1].replace(".jsonl", ".confirmed.jsonl")
        done = {json.loads(line)["id"] for line in open(out)} if os.path.exists(out) else set()
        with open(out, "a") as f:
            for x in (x for x in rows if is_wrong(x) and x["id"] not in done):
                p = subprocess.run([sys.executable, __file__, "--one", x["id"]], capture_output=True, text=True)
                again = json.loads(p.stdout.splitlines()[-1]) if p.returncode == 0 else {"id": x["id"], "error": p.stderr[-200:]}
                f.write(json.dumps({**again, "confirmed": "error" not in again and is_wrong(again)}) + "\n")
                f.flush()
