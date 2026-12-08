# Contributing to HypoTrek

Thank you for helping. HypoTrek aims to be infrastructure people can trust, so correctness and clarity
matter more than feature count.

## Development setup

```bash
git clone https://github.com/mahdinass/hypotrek
cd hypotrek
uv sync                      # creates .venv with dev dependencies
uv run pytest -m "not slow"  # fast tests
uv run pytest                # everything, including end-to-end runs
uv run ruff check src tests && uv run ruff format --check src tests
```

The slow tests launch real worker and sandbox processes; they take a few minutes.

## Guidelines

- **Integrity first.** Any change that touches data access, scoring, verdicts, or the ledger needs a
  test that fails if the guarantee is broken. Read [scientific integrity](docs/scientific-integrity.md)
  first.
- **Keep the MCP layer thin.** Put rules in `Lab`; tools only translate arguments and errors.
- **Agent-facing text is UX.** Tool descriptions and error messages are read by models. Say what the
  tool is for, when to use it, and what to do after an error.
- **No provider lock-in.** Nothing in the core may depend on a specific LLM vendor.
- **Tests and docs ship with the change.** If you add or change a tool, regenerate `docs/tools.md` with
  `uv run python scripts/generate_tool_docs.py`.

## Pull requests

1. Open an issue first for significant changes, so the design can be discussed.
2. Keep pull requests focused, with descriptive commit messages in the imperative mood.
3. Make sure CI passes (lint, tests on Linux, macOS, and Windows).
4. Describe how you tested the change.

## Reporting bugs

Include the HypoTrek version (`hypotrek --version`), `hypotrek doctor` output, your MCP client, and the
smallest set of steps that reproduces the problem. Never attach private datasets or your lab key.

## Code of conduct

Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).
