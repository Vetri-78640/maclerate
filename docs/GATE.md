# The correctness gate

A speedup only counts if the model still trains. `maclerate` trains every candidate configuration from the **same initial weights on the same batches** as the fp32 baseline, then applies three checks to the recorded training losses. Any failure rejects the candidate and gives the reason in plain words.

| check | rule | default | catches |
|---|---|---|---|
| finite | every loss value is finite | - | NaN or infinity from overflow |
| first step | first-step loss within a relative tolerance of fp32's | 2% | a wrong forward pass, wrong dtype handling |
| progress | loss reduction (first step minus the mean of the last 5 steps) is at least this fraction of fp32's | 90% | a run that goes on without error but stops learning |

If the fp32 baseline itself makes no progress (for example a constant loss), the progress check is skipped and a warning is added to the report. If the fp32 baseline produces a non-finite loss, nothing can be judged and `tune` says so.

A passing candidate is only *recommended* if it is also at least `min_speedup` (default 1.10x) faster than fp32, because differences below about 10 percent are inside run-to-run noise on a laptop. Otherwise the recommendation is fp32.

All thresholds are arguments (`Gate(...)`, `tune(..., min_speedup=...)`).

## torch.compile needs a stricter check

The three checks above read the loss curve. That is not enough for a compiled model: with torch 2.10 on an M3 Pro, a compiled CNN had exactly the right first loss and passed the progress check while the gradient of one bias was 8 times too large. AdamW rescales each gradient, so the curve hardly changed.

`probe_compile` therefore compares one training step directly, before `tune(..., try_compile=True)` accepts the compiled model:

| check | default |
|---|---|
| something was compiled at all | - |
| relative difference of the loss | 0.1% |
| relative difference of each parameter's gradient (norm of the difference) | 1% |

Healthy compiled fp32 models differed by less than 0.0001% (MLP and transformer, 3 seeds each). A model with dropout draws other random numbers when compiled, so it is compared in eval mode and the report says so. Batch norm's running statistics are not compared.


`experiments/gate_calibration.py` trains four model types (an MLP, a small CNN, a small transformer, an LSTM), 4 seeds each, 40 steps, on an Apple M3 Pro (18 GB), torch 2.10. For healthy runs the progress ratio of a half-precision candidate against fp32 was:

| model | fp16 min / median / max | bf16 min / median / max |
|---|---|---|
| mlp | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| cnn | 0.998 / 1.000 / 1.001 | 0.996 / 1.002 / 1.002 |
| transformer | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| lstm | 1.000 / 1.000 / 1.000 | 0.999 / 1.000 / 1.001 |

All 32 healthy runs passed, and the lowest ratio was 0.996, so the 90 percent threshold leaves a wide margin for these cases. The reproduced stall (`examples/02_silent_fp16_stall.py`) has a progress ratio of about 0 and is rejected.

Speed in the same experiment: half precision was **not** faster than fp32 on these small models (medians 0.76x to 1.06x), which is why `tune` often recommends fp32. Raw numbers: `experiments/gate_calibration.json`.

## limits

- For fp16 and bf16 it reads only losses, so a wrongly scaled gradient hidden by AdamW could pass.
- It checks the **training loss**, not your validation metric. A configuration can follow the loss and still differ in final accuracy. Run your own evaluation before adopting a configuration.
- The default run is 40 steps. Slow failures that appear later in training can be missed; increase `steps` for long-horizon models.
- The calibration uses four small synthetic tasks on one chip. It supports the defaults for those cases, not for every model. Please open an issue if the gate wrongly rejects or accepts your model.
- Dropout and other randomness make loss curves differ slightly between candidates; the tolerances absorb typical noise, but a very noisy loss may need a larger `tail` or a looser threshold.
