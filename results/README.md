# Community results

One JSON file per machine, produced by `maclerate bench --json`. Example shape:

```json
{
  "maclerate": "0.0.1",
  "system": {"platform": "Darwin", "machine": "arm64", "chip": "Apple M3 Pro", "memory_gb": 18.0,
             "cpu_cores": "11", "python": "3.10.11", "torch": "2.10.0", "mlx": null, "mps_available": true},
  "matmul_tflops": {"device": "mps", "n": 4096, "fp32": 3.503, "fp16": 3.941, "bf16": 4.28}
}
```

Rules: name the file `<chip>-<memory>gb.json`; run it on an otherwise idle machine; do not edit the numbers; do not add personal information. A value like `"failed: RuntimeError"` is welcome, it is a result too.
