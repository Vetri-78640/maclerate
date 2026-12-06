# Roadmap

Each milestone is tracked as a GitHub milestone with issues. Dates are not promised; this is a volunteer project.

## v0.1 - measure and report (in progress)
- [x] `maclerate info`, `maclerate bench` with JSON output
- [ ] Repeated runs with median and spread, so results stop depending on one noisy run
- [ ] Results schema check in CI
- [ ] Community results folder and a generated table

## v0.2 - the tuner, first version
- [ ] `tune()` with precision (fp32, fp16, bf16 autocast) and batch size
- [ ] Correctness gate: finite outputs, loss match, short-run loss-curve check (catches silent stalls)
- [ ] Report that lists every candidate, the winner, failures and why

## v0.3 - more knobs
- [ ] Fused attention (`scaled_dot_product_attention`) detection and swap suggestions
- [ ] `torch.compile` probe: does it work on this torch and chip, and does it help
- [ ] Memory format and optimizer options

## v0.4 - laptop reality
- [ ] Sustained versus burst throughput (thermal throttling)
- [ ] Safe batch size from unified-memory pressure

## v0.5 - ecosystem
- [ ] MLX hints: when would MLX be faster, with a documented example
- [ ] Case studies with measured numbers

## later, if there is interest
- Custom Metal kernels (Metal Shading Language, called from Swift or C++) for specific operations. Python stays the core.
