# Contributing to maclerate

Thank you for helping. Small contributions count.

## easiest way to start: add a result from your Mac

1. `pip install -e .` in a clone of this repo.
2. Run `maclerate bench --json > results/<chip>-<memory>gb.json`, for example `results/m3-pro-18gb.json`.
3. Close other heavy apps first. The command already repeats each measurement 5 times; if min and max differ by more than about 5 percent, something else was using the machine, so run it again.
4. Open a pull request. The file must match [results/README.md](results/README.md). No personal information belongs in it; check the file before you submit. Then run `maclerate table > results/TABLE.md` and commit the table too.

Also useful, and it takes a few seconds: `maclerate doctor --json > results/doctor/<chip>-<memory>gb-torch<version>.json`. It shows which known silent errors your chip, macOS and torch version have. All results so far come from one M3 Pro, so an M1, M2 or M4 is the most helpful. A clean result counts too.

## code contributions

- Open an issue first for anything larger than a bug fix, so we agree on the design.
- Set up: `pip install -e ".[dev]"`, then `pytest`. Run `ruff check .` before pushing.
- Tests that need an Apple GPU carry `@pytest.mark.mps` and skip themselves where no GPU exists. CI only has a virtual GPU whose results can differ from a real Mac, so say in your pull request which Mac and chip you tested on.
- **The rule that matters:** a change that makes something faster must also show that results are unchanged within a stated tolerance. A speedup without a correctness check will not be merged.
- Report numbers with the chip, memory, torch version and how many repeats. Say so when a number is a single run.
- Keep pull requests small and focused. Write plain commit messages.

## how work is tracked

- Issues carry labels: `bug`, `enhancement`, `benchmark-result`, `good first issue`, `help wanted`, `docs`.
- Milestones group the roadmap (see [docs/ROADMAP.md](docs/ROADMAP.md)).
- Pull requests are reviewed by a maintainer; expect comments, and please do not take them personally.

By contributing you agree your work is released under the MIT licence and that you follow the [code of conduct](CODE_OF_CONDUCT.md).
