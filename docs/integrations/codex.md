# Using HypoTrek with OpenAI Codex

Codex (CLI and IDE extension) supports stdio MCP servers configured in `config.toml`. See the
[Codex MCP documentation](https://developers.openai.com/codex/mcp) for the general mechanism.

## 1. Install HypoTrek

```bash
uv tool install "git+https://github.com/mahdinass/hypotrek@v0.3.0"
hypotrek doctor
```

HypoTrek is not published on PyPI; this installs the `v0.3.0` release tag from GitHub.

## 2. Register the MCP server

```bash
codex mcp add hypotrek -- hypotrek serve
```

or edit `~/.codex/config.toml` (or `.codex/config.toml` in a trusted project):

```toml
[mcp_servers.hypotrek]
command = "hypotrek"
args = ["serve"]
# HypoTrek tools wait up to 55 s for results; give them headroom.
tool_timeout_sec = 120
startup_timeout_sec = 60
# Wait for the server before the first turn; otherwise `codex exec` can start working
# before HypoTrek's tools are available and never see them.
required = true
```

To use a fixed lab location, add it to `args`: `args = ["serve", "--lab", "/absolute/path/to/lab"]`.
`hypotrek setup codex` prints both forms with absolute paths for your machine.

Inside Codex, `/mcp` lists connected servers and their tools.

## 3. Start a study

> Using the hypotrek MCP tools, find out what drives churn in `synthetic:churn` and build the best
> leakage-free model by ROC AUC. Follow the HypoTrek research protocol (see the hypotrek://protocol
> resource) and finish with a study report.

## Non-interactive runs

```bash
codex exec "Continue the open HypoTrek study: call lab_overview, read the todo notes, and test the next hypothesis."
```

When running `codex exec` unattended, MCP tool calls need an approval policy that does not wait for a
human, for example `-c approval_policy="never"`. Codex's shell sandbox (`-s read-only`) does not affect
HypoTrek: experiments run in HypoTrek's own processes, launched by the MCP server.

If your Codex configuration selects a model your account cannot use, pass one explicitly with `-m`.

On Windows, if `codex exec` reports every shell command as "blocked by policy", enable the elevated
Windows sandbox with `-c windows.sandbox="elevated"` (or `[windows] sandbox = "elevated"` in
`config.toml`). This affects only Codex's own shell commands; HypoTrek's tools do not need it.

## Working alongside Claude Code

Point both agents at the same lab (the default `./.hypotrek` when both are started in the same project
folder, or the same `--lab` path). Each MCP server process records its client's name as the actor, so
the ledger and reports show which agent proposed each hypothesis and launched each run. A typical
hand-off: one agent leaves `todo` notes at the end of its session; the other starts with
`lab_overview` and `study_status` and continues.

## Troubleshooting

- **Tool calls time out:** raise `tool_timeout_sec`. `run_status` and `holdout_evaluate` block for up to
  55 seconds while waiting for results.
- **Server fails to start:** check that `hypotrek` is on the `PATH` Codex sees, or use an absolute
  `command`. Run `hypotrek serve` in a terminal to see errors.
