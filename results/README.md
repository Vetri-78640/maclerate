# Community results

One JSON file per machine, produced by `maclerate bench --json`. Example shape:

```json
{
  "maclerate": "0.0.2",
  "system": {"platform": "Darwin", "machine": "arm64", "chip": "Apple M3 Pro", "memory_gb": 18.0,
             "cpu_cores": "11", "python": "3.10.11", "torch": "2.10.0", "mlx": null, "mps_available": true},
  "matmul_tflops": {"device": "mps", "n": 4096, "repeats": 5,
                    "fp32": {"median": 4.119, "min": 4.083, "max": 4.137},
                    "fp16": {"median": 4.564, "min": 4.484, "max": 4.601},
                    "bf16": {"median": 4.594, "min": 4.426, "max": 4.601}}
}
```

Each precision is the median, minimum and maximum TFLOPS over `repeats` runs. A precision the backend cannot run is a string such as `"failed: RuntimeError"`.

Rules: name the file `<chip>-<memory>gb.json`; run it on an otherwise idle machine; do not edit the numbers; do not add personal information. A value like `"failed: RuntimeError"` is welcome, it is a result too.

The folder [doctor/](doctor/) holds the output of `maclerate doctor --json`, one file per Mac and torch version.

The format is checked in CI against [schema.json](schema.json), and files with home-directory paths or email addresses fail. After adding a file, regenerate the table with `maclerate table > results/TABLE.md`; CI fails if it is stale.
