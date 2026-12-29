# maclerate

**Find out whether a faster PyTorch configuration on your Mac still trains the same model.**

[![CI](https://github.com/Vetri-78640/maclerate/actions/workflows/ci.yml/badge.svg)](https://github.com/Vetri-78640/maclerate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`maclerate` trains your model for a few dozen steps under different precisions, times each one, and keeps a faster configuration only if it passes a correctness gate: finite losses, the same first-step loss as fp32, and the same training progress as fp32. If nothing is clearly faster and correct, it tells you to stay with fp32.

> **Status: early alpha.** Precision tuning, the correctness gate, the batch-size sweep, the `torch.compile` probe and `maclerate doctor` work and are tested. Attention tuning is on the [roadmap](docs/ROADMAP.md). Everything below describes what exists today.

## Why this exists

PyTorch runs on Apple GPUs through the MPS backend, and its speed depends on choices most people never test. Tools that automate those choices measure speed and nothing else. That is a problem, because a configuration can be faster *and quietly broken*. The case that started this project, measured on an M3 Pro: a transformer trained with fp16 matrix multiplies raised no error, but its loss stalled at 2.10 while fp32 and bf16 reached 1.86.

`maclerate` is built around one rule: **a speedup that changes the result is not a speedup.**

## Install

```bash
git clone https://github.com/Vetri-78640/maclerate.git
cd maclerate
pip install -e .
```

Needs Python 3.10 or newer and PyTorch 2.1 or newer. It runs on CPU and CUDA too, but it is developed and measured only on Apple Silicon.

## Quick start

```python
import torch
import torch.nn as nn
from maclerate import tune

model = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1))
x = torch.randn(512, 64)
y = x[:, :8].sum(1, keepdim=True)

def loss_fn(m, batch):
    inputs, targets = batch
    return ((m(inputs) - targets) ** 2).mean()

report = tune(model, loss_fn, [(x, y)])
print(report)
```

Output on an M3 Pro (18 GB), torch 2.10, idle machine, one run:

```
maclerate tune on mps, 40 training steps per candidate
precision status      ms/step  speedup  notes
fp32      ok              1.4    1.00x  
fp16      ok              1.8    0.81x  
bf16      ok              1.6    0.86x  
best: fp32 (no passing candidate was at least 1.10x faster)
```

On this small model half precision is *slower* than fp32, so the tool recommends staying put. That is a real and common outcome, not a failure.

## The correctness gate in action

```python
def small_loss(m, batch):
    inputs, targets = batch
    return ((m(inputs) - targets) ** 2).mean() * 1e-7   # a mean over many tokens gives losses this small

print(tune(model, small_loss, [(x, y)]))
```

```
precision status      ms/step  speedup  notes
fp32      ok              1.4    1.00x  
fp16      rejected        1.8    0.80x  training stalled: it reduced the loss by 0.0% of what fp32 did (needs at least 90%)
bf16      ok              1.7    0.83x  
best: fp32 (no passing candidate was at least 1.10x faster)
```

Here fp16 ran without any error and learned nothing. A tool that only timed it could have recommended it. Runnable versions are in [examples/](examples/).

## How the gate decides

Every candidate starts from the same weights and sees the same batches as the fp32 baseline.

| check | passes when | default |
|---|---|---|
| finite | every loss value is finite | - |
| first step | first-step loss is within a relative tolerance of fp32's | 2% |
| progress | loss reduction is at least this fraction of fp32's | 90% |

A passing candidate is recommended only if it is also at least 1.10x faster than fp32, because smaller differences are inside run-to-run noise on a laptop. The defaults rest on a calibration across four model types: healthy half-precision runs stayed within 0.4% of fp32's training progress (32 runs, lowest ratio 0.996). Details, the full table and the limits are in [docs/GATE.md](docs/GATE.md).

**What the gate does not check:** your validation accuracy. It watches the training loss. Evaluate your own metric before adopting a configuration.

## Batch-size sweep

```python
from maclerate import sweep_batch_size

print(sweep_batch_size(model, loss_fn, make_batch))   # make_batch(n) returns a batch of n samples
```

```
maclerate batch sweep on mps
   size  status   ms/step   samples/s   mem MB
      8      ok       1.7       4,840        1
     16      ok       1.9       8,328        1
     32      ok       1.9      16,612        1
     64      ok       1.9      32,882        1
    128      ok       2.0      64,622        1
    256      ok       1.7     147,519        2
    512      ok       1.9     270,715        3
   1024      ok       2.7     377,257        4
   2048      ok       2.4     860,353        2
   4096      ok       3.6   1,142,299        2
recommended: 4096 (within 5% of the best throughput)
warning: no size ran out of memory; larger sizes were not tried
warning: a different batch size changes the optimisation: re-check your learning rate and validation metric
```

It times training steps at growing batch sizes until one runs out of memory, then recommends the **smallest size within 5% of the best throughput**, since bigger batches that gain almost nothing only cost memory. Out-of-memory errors are caught and reported; any other error is raised. Note that this model is tiny and its steps take 2 to 3 ms, so the numbers are noisy: the same sweep gave 1.77 and 1.14 million samples per second at size 4096 in two runs. A different batch size also changes the optimisation, so unlike a precision change it cannot be checked by comparing loss curves; re-check your learning rate and validation metric.

## Is torch.compile safe here?

```python
print(tune(model, loss_fn, batches, precisions=("fp32",), try_compile=True))
```

For a small CNN on an M3 Pro with torch 2.10 ([example](examples/04_torch_compile.py)):

```
precision     status      ms/step  speedup  notes
fp32          ok              3.1    1.00x  
fp32+compile  rejected          -        -  compiled gradient of 3.bias is wrong: norm 1.399 instead of 0.1749 (1 of 6 parameters differ)
best: fp32 (no passing candidate was at least 1.10x faster)
```

The compiled model raised no error and returned the right loss, but one gradient was 8 times too large. With torch 2.16 the same model is correct. The compiled model becomes a candidate only if its loss and every gradient match the normal model on the first batch; otherwise the report says why, including the error text when compiling fails. It is off by default because compiling takes extra time. `probe_compile(model, loss_fn, batch)` runs the check alone. Both call `torch.compiler.reset()`, so functions you compiled earlier are compiled again on their next call.

## Is your torch version training correctly?

Some torch versions compute a wrong gradient on Apple GPUs without any error ([study](experiments/mps_correctness/)). `maclerate doctor` runs the twelve known cases as small checks on your machine, in a few seconds:

```
$ maclerate doctor
maclerate doctor: Apple M3 Pro, macOS 27.3, torch 2.10.0

wrong    LayerNorm whose input needs no gradient       error 1
         fix: call x.requires_grad_() on its input, or use torch 2.13 or newer (pytorch #183825)
ok       Linear with bias
ok       Linear with a transposed weight
wrong    attention on permuted inputs                  error 0.77
         fix: call .contiguous() on q, k and v, or use torch 2.12 or newer (pytorch #181133)
...
Wrong on this machine: 10 of 12 checks.
These give no error message. Your model is affected only if it does the same thing.
```

To check your own model, compare one training step with the CPU ([example](examples/05_doctor.py)):

```python
from maclerate import doctor

print(doctor(model, loss_fn, batch))
```

```
your model: wrong, 2 of 4 gradients are wrong and the loss is right
         1.weight (LayerNorm) error 47
         1.bias (LayerNorm) error 15
```

Here a new LayerNorm and head sit on a frozen body. With torch 2.16 the same model is correct. The size of this error changes from run to run, because the faulty step reads whatever is left in GPU memory.

"ok" means correct for the shapes that were tried. The command exits with 1 if a check is wrong and 2 without an Apple GPU. On torch 2.16 one check is still wrong: `embedding_bag` with `scale_grad_by_freq`. The versions in the fixes come from tests on one M3 Pro. Results from other Macs are very welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Measurement tools

```bash
maclerate info            # chip, memory, torch and mlx versions, whether MPS is available
maclerate bench           # matrix-multiply TFLOPS for fp32, fp16 and bf16: median, min and max of 5 runs
maclerate bench --json    # the same, as a file you can contribute to results/
maclerate doctor          # known silent errors, checked on this machine (--json for results/doctor/)
maclerate table           # Markdown table of every file in results/
```

## What the evidence says so far

Measured on one Apple M3 Pro (18 GB), torch 2.10. Small synthetic models, so treat these as one data point:

- Half-precision autocast gave **no speedup** on four small model types (MLP, CNN, transformer, LSTM): median 0.76x to 1.06x against fp32. The raw matrix-multiply gain of fp16 over fp32 on this chip is only about 10 percent.
- fp16 stalled silently when the loss scale was small. bf16 did not.
- `torch.compile` in fp32 (3 seeds per model, median speedup, [raw numbers](experiments/)):

  | model | torch 2.10 | torch 2.16 |
  |---|---|---|
  | MLP | 0.99x | 0.96x |
  | CNN | rejected, wrong gradient | 0.93x |
  | CNN with batch norm | 0.77x | 1.02x |
  | transformer | 1.25x | 1.07x |
  | LSTM | nothing to compile | 1.00x |

  An earlier Inductor compile error on a small transformer (issue #12) did not come back in the variants tried here.

- **Old torch versions can train wrongly without an error** ([study](experiments/mps_correctness/), 63 layer patterns on nine torch versions). On this Mac, the five versions tested from 2.4 to 2.12 compute wrong LayerNorm gradients when the layer's input needs no gradient, for example a new head on a frozen model. Compiled CNNs get wrong gradients on 2.8 and 2.10. torch 2.16 passed every pattern. Test accuracy on 2.10 over 5 seeds, with SGD:

  | model | with the fault | fault avoided |
  |---|---|---|
  | tabular MLP that starts with LayerNorm | 75.4% | 80.5% |
  | new LayerNorm and head on a frozen body | 20.0% (chance) | 82.3% |
  | compiled CNN | 10.0% (chance) | 86.4% |

  With AdamW the same three lost 9.6, 1.9 and 0.4 points. Use torch 2.16, or on an older version call `x.requires_grad_()` on the input of the LayerNorm and do not compile CNNs. The LayerNorm fault was reported as [pytorch #183825](https://github.com/pytorch/pytorch/issues/183825).

On an idle M3 Pro, `maclerate bench` gives fp32 4.1, fp16 4.6 and bf16 4.6 TFLOPS (5 runs, spread under 2 percent).

If your Mac or model behaves differently, that is useful: please [share a result](CONTRIBUTING.md).

## Roadmap

| version | goal | tracking |
|---|---|---|
| done | precision tuning, correctness gate, report, batch-size sweep, `torch.compile` probe, `maclerate doctor` | issues #6, #7, #8, #9, #10, #12 |
| v0.1 | community results table (repeated measurements are done) | [milestone](https://github.com/Vetri-78640/maclerate/milestone/1) |
| v0.2 | batch-size sweep with out-of-memory handling | [milestone](https://github.com/Vetri-78640/maclerate/milestone/2) |
| v0.3 | fused attention | [milestone](https://github.com/Vetri-78640/maclerate/milestone/3) |
| v0.4 | sustained versus burst throughput, memory pressure | [milestone](https://github.com/Vetri-78640/maclerate/milestone/4) |
| v0.5 | hints about when MLX would be faster, case studies | [milestone](https://github.com/Vetri-78640/maclerate/milestone/5) |

## Contributing

The easiest first contribution takes two minutes: run `maclerate bench --json` on your Mac and open a pull request that adds the file to [results/](results/). The measured table is in [results/TABLE.md](results/TABLE.md). Open issues are in the [issue tracker](https://github.com/Vetri-78640/maclerate/issues) and on the [roadmap board](https://github.com/users/Vetri-78640/projects/2); several are marked `good first issue`. Read [CONTRIBUTING.md](CONTRIBUTING.md) first. The one rule: a change that makes something faster must show that results are unchanged.

## Limits

- Developed and measured on one machine. Other chips and CUDA are untested.
- CI runs on GitHub's virtual Apple GPU, which is not a real Mac: with torch 2.16 a plain `nn.Linear` there differs from the CPU by up to 0.25. GPU tests are therefore also run on a real M3 Pro.
- Timing noise on a laptop depends on load: about 1 percent on an idle M3 Pro, but 15 percent or more with other work running (`maclerate bench` reports median, min and max for this reason; `tune` and the batch sweep do not repeat runs yet). Close other apps before measuring.
- Short runs can miss failures that appear late in training.
- The `torch.compile` probe checks one batch in fp32. Other batch shapes, inference and compiled fp16 or bf16 are not checked. The normal model is the reference: a mismatch means the two differ, not which one is right.

## Citing

If this is useful in research, see [CITATION.cff](CITATION.cff).

## Licence

MIT, see [LICENSE](LICENSE).
