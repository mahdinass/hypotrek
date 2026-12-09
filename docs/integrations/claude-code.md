# Using HypoTrek with Claude Code

## 1. Install HypoTrek

```bash
uv tool install "git+https://github.com/mahdinass/hypotrek@v0.3.0"
hypotrek doctor
```

HypoTrek is not published on PyPI; this installs the `v0.3.0` release tag from GitHub.

`uv tool install` puts the `hypotrek` command on your `PATH`. If you installed into a virtual
environment instead, use the full path to that environment's `hypotrek` executable below.

## 2. Register the MCP server

From the project folder where you want to do research:

```bash
claude mcp add hypotrek -- hypotrek serve
```

This uses Claude Code's default *local* scope (this project, only you). Use `--scope project` to write a
`.mcp.json` that teammates share, or `--scope user` to make HypoTrek available in all projects.

With no `--lab` flag the lab lives in `./.hypotrek` relative to the folder Claude Code was started in.
To pin a location, pass it explicitly:

```bash
claude mcp add hypotrek -- hypotrek serve --lab /absolute/path/to/lab
```

`hypotrek setup claude` prints these commands with absolute paths for your machine, plus a ready-made
`.mcp.json`:

```json
{
  "mcpServers": {
    "hypotrek": { "command": "hypotrek", "args": ["serve"] }
  }
}
```

Check the connection inside Claude Code with `/mcp`. You should see `hypotrek` with 35 tools.

## 3. Start a study

Either describe the objective in your own words, or load the built-in prompt:

```
/mcp__hypotrek__research_session
```

It asks for an objective and optional data description, then gives Claude the full research protocol.

Example objective:

> Using the HypoTrek tools, find out what drives churn in `synthetic:churn` and build the best
> leakage-free model by ROC AUC. Follow the HypoTrek research protocol and finish with a study report.

## 4. Permissions

Claude Code asks before each new tool. For long autonomous sessions you can pre-approve HypoTrek's
tools in `.claude/settings.json`:

```json
{
  "permissions": {
    "allow": ["mcp__hypotrek"]
  }
}
```

HypoTrek's tools only touch the lab directory and launch experiment subprocesses, but code-mode
experiments execute agent-written Python on your machine. Read
[scientific integrity](../scientific-integrity.md) for the isolation model.

## Headless runs

`claude -p` works for scripted or scheduled research:

```bash
claude -p "Continue the open HypoTrek study: read lab_overview and the todo notes, then test the next hypothesis." \
  --allowedTools "mcp__hypotrek" --max-turns 60
```

## Troubleshooting

- **Server not listed or failed in `/mcp`:** run `hypotrek doctor`, then run the exact command
  (`hypotrek serve`) in a terminal. It should wait silently for input; press Ctrl+C to stop it.
- **Runs stay queued:** another process may hold all concurrency slots. `hypotrek status` lists active
  runs. Change `max_concurrent_runs` in `<lab>/lab.json` to allow more.
- **Slow first run on Windows:** antivirus scanning of Python packages can add several seconds to each
  experiment's start-up. Excluding the virtual environment from real-time scanning helps.
- **"Lab key not found":** the lab was created with another `HYPOTREK_HOME` or on another machine. Copy
  `keys/<lab_id>.key` into `~/.hypotrek/keys/`.
