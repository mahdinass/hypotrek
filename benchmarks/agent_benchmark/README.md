# Agent benchmark

A controlled comparison of coding agents doing machine-learning research with and without
HypoTrek. The design, outcomes and analysis are fixed in [PROTOCOL.md](PROTOCOL.md); the results
are in [results/](results/) once the run is complete.

## Files

| file | what it does |
|---|---|
| `tasks.py` | Generators for the three synthetic tasks and their planted mechanisms |
| `common.py` | Benchmark root, seeds, instance building, the final-answer JSON schema |
| `prompts.py` | The instructions given to the agents in both conditions |
| `run_session.py` | Runs one agent session (Claude Code or Codex, baseline or HypoTrek) |
| `score.py` | Scores a finished session against the secret test set and the planted truth |
| `orchestrate.py` | Runs and scores every session of the design |
| `reference_baselines.py` | Non-agent reference models on the same instances |
| `analyze.py` | Paired comparisons, bootstrap intervals, Wilcoxon tests, summary tables |

## Reproducing

You need Python 3.11 or later, [uv](https://docs.astral.sh/uv/), and the agent CLIs you want to
run (`claude` for Claude Code, `codex` for the Codex CLI), signed in.

1. Pick a benchmark root outside the repository (default `~/hypotrek-bench`, or set
   `HYPOTREK_BENCH_ROOT`). Instances, sessions and labs are written there.
2. Create two virtual environments in it, both with Python 3.12:
   - `envs/baseline`: `numpy pandas scipy scikit-learn statsmodels lightgbm xgboost optuna matplotlib`
   - `envs/hypotrek`: HypoTrek from this commit with the boosting extra, plus `statsmodels optuna matplotlib`:
     `pip install ".[boosting]" statsmodels optuna matplotlib` from the repository root.
3. From this folder, with the `envs/hypotrek` Python:
   - `python reference_baselines.py` builds every instance and fits the reference models.
   - `python orchestrate.py --parallel 3` runs and scores all 36 sessions. It can be stopped and
     restarted; finished sessions are skipped.
   - `python analyze.py` writes `results/`.

A single session can be run with
`python run_session.py --agent claude --condition hypotrek --task loan_default --seed 101`
and scored with `python score.py <session id>`.

Agent behaviour varies from run to run and the agent models change over time, so a rerun will
not give identical numbers. The instances, however, are fully determined by the seeds.

## What is published

`results/` holds the scores, the analysis and condensed per-session records (final answers,
tool-call counts, HypoTrek ledger statistics). Raw agent transcripts are not published: they can
contain machine-specific paths and account details. Machine paths are removed from everything
that is published.
