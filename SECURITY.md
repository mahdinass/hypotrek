# Security policy

## Supported versions

Security fixes are made on the latest release.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's
[private vulnerability reporting](https://github.com/mahdinass/hypotrek/security/advisories/new)
rather than in a public issue. Include the affected version, the impact, and steps to reproduce.
You can expect an acknowledgement within a week.

In scope:

- Ways for experiment code or an MCP client to read holdout labels, bypass budgets, or record results
  that `ledger_verify` does not flag.
- Secrets from the server environment reaching sandboxed experiment code.
- Path traversal or code execution through tool arguments outside documented code mode.

The documented limits in [docs/scientific-integrity.md](docs/scientific-integrity.md) (for example, an
agent with shell access reading your home directory) are known and not considered vulnerabilities.

## Handling your data

HypoTrek stores everything locally: the lab directory (data, results) and the lab key in
`~/.hypotrek/keys` (or `$HYPOTREK_HOME/keys`). Do not commit lab directories or keys; the lab creates
its own `.gitignore`. Back up the key if you need to keep a lab verifiable.
