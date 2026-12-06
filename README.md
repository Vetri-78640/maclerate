# maclerate

[![CI](https://github.com/Vetri-78640/maclerate/actions/workflows/ci.yml/badge.svg)](https://github.com/Vetri-78640/maclerate/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Measure and speed up PyTorch training and inference on Apple Silicon, and check that the speedup did not break the model.

> **Status: early alpha (v0.0.1).** Today it reports your machine and measures matrix-multiply speed per precision. The tuner described below is on the [roadmap](docs/ROADMAP.md) and tracked in [issues](https://github.com/Vetri-78640/maclerate/issues). Nothing here is a finished speedup tool yet, and this README only claims what exists.

## why this exists

- PyTorch on a Mac runs through the MPS backend, and its speed depends on choices most people never test: precision, batch size, attention implementation, whether `torch.compile` works at all.
- The tools that automate those choices (for example PyTorch AutoTune) target CUDA GPUs and check only that outputs are finite, not that training still works.
- A real case: on an M3 Pro, an fp16 version of a transformer *silently stalled* (loss stuck at 2.10 instead of 1.86, no error). A tuner that only measures speed would have picked it. maclerate's design rule is that **a faster configuration that changes the result is not a speedup**.

## what works today

```bash
pip install -e .            # from a clone of this repo
maclerate info              # chip, memory, torch and mlx versions, whether MPS is available
maclerate bench             # TFLOPS for fp32, fp16 and bf16 matrix multiplies
maclerate bench --json      # the same, as a file you can contribute to results/
```

Example on an M3 Pro (18 GB), torch 2.10, while the machine was busy: fp32 3.5, fp16 3.9, bf16 4.3 TFLOPS. Repeat runs differ by up to about 15 percent depending on load and temperature, which is why repeated and sustained measurements are on the roadmap.

## what is planned

1. `tune(model, loss_fn, batch)`: try precision, batch size, attention kernel, memory format and `torch.compile` where they work, and return the fastest configuration that passes the checks below.
2. A correctness gate on every candidate: finite outputs, matching loss within a tolerance, and a short training run whose loss curve must follow the baseline.
3. Memory and thermal awareness for unified-memory laptops: burst versus sustained throughput, and a batch size that avoids swapping.
4. A community results table across M1 to M5 chips, built from files people contribute to [results/](results/).
5. Hints about when MLX would be faster, without converting your model.

## contributing

Contributions are welcome, including very small ones. The easiest first contribution is running `maclerate bench --json` on your Mac and opening a pull request that adds the file to `results/`. See [CONTRIBUTING.md](CONTRIBUTING.md). Work is tracked in [issues](https://github.com/Vetri-78640/maclerate/issues) and [milestones](https://github.com/Vetri-78640/maclerate/milestones).

## limits you should know about

- Developed and measured on one machine (Apple M3 Pro). Other chips and CUDA are untested.
- GitHub-hosted macOS runners have no GPU access, so continuous integration tests run on the CPU. GPU behaviour is verified by contributors on real hardware.
- The speed numbers depend on the model. Do not expect the gains seen on one transformer to carry to every model.

## licence

MIT, see [LICENSE](LICENSE).
