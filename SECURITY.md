# Security policy

HypoTrek is experimental research software maintained by one person on a best-effort basis. Active
feature development is paused, but security reports are still read and taken seriously.

## Supported versions

Only the latest release (currently 0.3.0) is considered. Fixes, if any, are made on the `main`
branch and included in a later release; older versions are not patched.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's
[private vulnerability reporting](https://github.com/mahdinass/hypotrek/security/advisories/new)
rather than in a public issue. Include the affected version, the impact, and steps to reproduce.
Reports are answered on a best-effort basis; there is no guaranteed response time.

In scope:

- Ways for experiment code or an MCP client to read holdout labels, bypass budgets, or record results
  that `ledger_verify` does not flag.
- Ways for an agent in a managed study to act without the required identity or capability, or to
  act as another agent.
- Secrets from the server environment reaching sandboxed experiment code.
- A2A endpoints accepting tasks without the bearer token, or binding to a non-loopback address.
- Path traversal or code execution through tool arguments outside documented code mode.

The documented limits in [docs/scientific-integrity.md](docs/scientific-integrity.md) and
[docs/collaboration.md](docs/collaboration.md#security-boundaries) are known and not considered
vulnerabilities. For example: an agent with shell access reading your lab key, or agent-written
model code reading your files under the default (non-Docker) sandbox.

## Handling your data

HypoTrek stores everything locally: the lab directory (data, results) and the lab key in
`~/.hypotrek/keys` (or `$HYPOTREK_HOME/keys`). Do not commit lab directories or keys; the lab creates
its own `.gitignore`. Back up the key if you need to keep a lab verifiable. HypoTrek makes no model
API calls and sends no telemetry; network access is only used for optional dataset downloads
(OpenML) and, in collaborative studies, for A2A traffic on the loopback interface.
