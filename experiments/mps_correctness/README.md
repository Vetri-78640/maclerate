# Which torch versions train correctly on a Mac

A step can run on the GPU without any error and still compute a wrong gradient. This study looks for such steps on nine torch versions and measures what they do to a finished model. Results: [RESULTS.md](RESULTS.md).

## What is tested

- `sweep.py`: 63 common training patterns, each at a small and a large size, in fp32, `torch.compile`, fp16 and bf16. Output and every gradient are compared with float64 on the CPU, once with and once without a gradient for the input.
- `published.py`: 26 checks rebuilt from bugs reported in the PyTorch issue tracker. The key is the issue number. The people who filed the issues found these bugs.
- `confirm.py`: runs every wrong result again, alone in a fresh process.
- `whole_models.py`: first-step gradients of five whole models.
- `impact.py`: trains four models with and without the faults and compares test accuracy.
- `report.py`: writes RESULTS.md from the raw files.

## Run it

Needs [uv](https://docs.astral.sh/uv/). Each version runs in a throwaway environment, so your own torch is not touched.

```bash
./run.sh 2.16.0      # about 2 minutes on an M3 Pro
uv run --no-project --python 3.12 --with torch==2.16.0 --with numpy python confirm.py results/torch2.16.0.jsonl
python3 report.py
```

`impact.py` needs the four Fashion-MNIST files and `covtype.data.gz` in one folder.

## Limits

- One Mac: M3 Pro, macOS 27.3. Other chips and macOS versions can differ.
- "ok" means correct for these shapes and settings, not for all of them.
- Eleven of the 26 published checks never failed here. The bug may need another macOS version, an older torch, or conditions that the check does not reproduce.
- torch 2.4 and 2.6 cannot compile most patterns on MPS, and torch 2.4 has no autocast there, so those cells are errors.
- The accuracy experiment uses small models, two datasets and one learning rate per optimizer.
- The LayerNorm fault depends on what is left in GPU memory, so runs with it do not repeat, even with the same seed. An earlier run of the frozen-body model with SGD reached 78.6%, while all five runs in the table ended at chance.
