# Contributing to HypoTrek

Thank you for helping. HypoTrek aims to be infrastructure people can trust, so correctness and clarity
matter more than feature count.

**Project status.** HypoTrek is an experimental research project maintained by one person on a
best-effort basis. Current work is on the reason map and the Claude Code plugin. The most useful contributions
are comparisons where the map gave a wrong or useless answer, then bug reports, reproducibility
problems and small, focused fixes. Larger features are unlikely to be merged without prior discussion in an issue.
Reviews may take a while.

## Development setup

```bash
git clone https://github.com/mahdinass/hypotrek
cd hypotrek
uv sync                      # creates .venv with dev dependencies
uv run pytest -m "not slow"  # fast tests
uv run pytest                # everything, including end-to-end runs
uv run ruff check src tests docs/lab/examples scripts
uv run ruff format --check src tests docs/lab/examples scripts
uv run python docs/lab/examples/scripted_study.py   # only after changes to the lab
```

The slow tests launch real worker and sandbox processes; they take a few minutes. Optional parts
have their own tests: PyTorch for `tests/lab/test_torch.py` and `tests/test_recorder.py`, and
Docker with `HYPOTREK_TEST_DOCKER=1` for `tests/lab/test_docker.py`.

Nothing in the test suite or CI calls a paid API or needs an agent CLI. The agent benchmarks in
`benchmarks/` do run real Claude Code and Codex sessions and are not part of CI.

## Where things are

- **The product:** `.claude-plugin/`, `hooks/`, `skills/`, and the modules directly in `src/hypotrek/`. Apart from numpy (for the
  adviser) and PyTorch (for the recorder) they need only the standard library, and must not import `hypotrek.lab`.
- **Frozen:** `src/hypotrek/lab/`, `tests/lab/` and `docs/lab/`. Fixes that keep it running are fine; new features are not.
- **Records:** `benchmarks/`, see below.

## Guidelines

- **Integrity first.** Any change that touches data access, scoring, verdicts, or the ledger needs a
  test that fails if the guarantee is broken. Read [scientific integrity](docs/lab/scientific-integrity.md)
  first.
- **Keep the MCP layer thin.** Put rules in `Lab`; tools only translate arguments and errors.
- **Agent-facing text is UX.** Tool descriptions and error messages are read by models. Say what the
  tool is for, when to use it, and what to do after an error.
- **No provider lock-in.** Nothing in the core may depend on a specific LLM vendor.
- **Tests and docs ship with the change.** If you add or change a tool, regenerate `docs/lab/tools.md` with
  `uv run python scripts/generate_tool_docs.py`.

## Pull requests

1. Open an issue first for significant changes, so the design can be discussed.
2. Keep pull requests focused, with descriptive commit messages in the imperative mood.
3. Make sure CI passes (lint, tests on Linux, macOS, and Windows).
4. Describe how you tested the change.

## Reporting bugs and giving feedback

Use the [issue templates](https://github.com/mahdinass/hypotrek/issues/new/choose). For a bug,
include the HypoTrek version (`hypotrek --version`), `hypotrek doctor` output, your MCP client, and
the smallest set of steps that reproduces the problem. Never attach private datasets, your lab
key or agent tokens.

Research feedback is welcome too: problems with the benchmark protocols or analyses, results that
do not replicate, or tasks on which HypoTrek's safeguards should make a difference.

## Benchmark records

The protocols and results under `benchmarks/` are historical records. Please do not edit a
protocol or a result after the fact; corrections are added as clearly marked errata or new
documents, so that every negative finding stays visible.

## Code of conduct

Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).
