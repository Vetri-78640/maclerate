# Roadmap

Each milestone is tracked as a GitHub milestone with issues. Dates are not promised; this is a volunteer project.

## v0.1 - measure and report (in progress)
- [x] `maclerate info`, `maclerate bench` with JSON output
- [x] Repeated runs with median and spread, so results stop depending on one noisy run
- [x] Results schema check in CI
- [x] Community results folder and a generated table

## v0.2 - the tuner, first version
- [x] `tune()` with precision candidates (fp32, fp16, bf16 autocast), v0.0.2
- [x] Correctness gate: finite outputs, first-step loss match, training-progress check that catches silent stalls, v0.0.2
- [x] Report that lists every candidate, the winner, failures and why, v0.0.2
- [x] Batch-size sweep with out-of-memory handling

## v0.3 - more knobs
- [ ] Fused attention (`scaled_dot_product_attention`) detection and swap suggestions
- [x] `torch.compile` probe: does it work on this torch and chip, and does it help
- [ ] Memory format and optimizer options
- [x] `maclerate doctor`: known silent errors on this machine, and one step of your model against the CPU

## v0.4 - laptop reality
- [ ] Sustained versus burst throughput (thermal throttling)
- [ ] Safe batch size from unified-memory pressure

## v0.5 - ecosystem
- [ ] MLX hints: when would MLX be faster, with a documented example
- [ ] Case studies with measured numbers

## later, if there is interest
- Custom Metal kernels (Metal Shading Language, called from Swift or C++) for specific operations. Python stays the core.
