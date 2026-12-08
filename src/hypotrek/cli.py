"""Command line interface: ``hypotrek serve | init | status | report | verify | doctor | setup``."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path

from hypotrek import __version__


def _lab(args: argparse.Namespace, create: bool = False):
    from hypotrek.lab import Lab

    return Lab.open(args.lab, create=create, actor="cli")


def cmd_serve(args: argparse.Namespace) -> int:
    from hypotrek.server import serve

    serve(args.lab, args.actor, args.transport, args.host, args.port)
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    lab = _lab(args, create=True)
    print(f"HypoTrek lab ready at {lab.root}")
    print(f"Lab key stored at {lab.keys.key_path(lab.config['lab_id'])} (keep it private; back it up).")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    lab = _lab(args)
    data = lab.study_status(args.study) if args.study else lab.overview()
    print(json.dumps(data, indent=2, default=str))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    lab = _lab(args)
    out = lab.report(args.study)
    if args.output:
        Path(args.output).write_text(out["markdown"], encoding="utf-8")
        print(f"Report written to {args.output}")
    else:
        print(out["markdown"])
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    result = _lab(args).verify()
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


def cmd_doctor(args: argparse.Namespace) -> int:
    from hypotrek.models import CATALOG, available

    print(f"hypotrek {__version__}  python {platform.python_version()}  {platform.platform()}")
    for pkg in ("mcp", "numpy", "pandas", "scikit-learn", "scipy", "pyarrow", "cryptography"):
        try:
            print(f"  {pkg:<14} {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            print(f"  {pkg:<14} MISSING")
    optional = [m.name for m in CATALOG.values() if m.requires and not available(m)]
    if optional:
        extras = sorted({"torch" if m == "torch_mlp" else "boosting" for m in optional})
        print(f"  optional models not installed: {', '.join(optional)} (extras: {', '.join(extras)})")
    from hypotrek.lab import compute_report

    compute = compute_report()
    if compute.get("torch"):
        gpus = ", ".join(g["name"] for g in compute["gpus"]) or "none"
        print(
            f"  torch          {compute['torch']}  default device {compute['default_device']}  GPUs: {gpus}"
        )
    for client in ("claude", "codex"):
        print(f"  {client:<14} {'found' if shutil.which(client) else 'not on PATH'}")
    from hypotrek.paths import resolve_lab_root

    root = resolve_lab_root(args.lab)
    print(f"  lab            {root} ({'exists' if (root / 'lab.json').exists() else 'not created yet'})")
    return 0


def cmd_evidence_export(args: argparse.Namespace) -> int:
    from hypotrek.evidence import export_bundle

    out = export_bundle(_lab(args), args.study, args.output or f"{args.study}-evidence.zip")
    print(json.dumps(out, indent=2))
    return 0


def cmd_evidence_verify(args: argparse.Namespace) -> int:
    from hypotrek.evidence import verify_bundle

    out = verify_bundle(args.bundle, args.key)
    print(json.dumps(out, indent=2))
    if not args.key:
        print(
            "note: no --key given, so this shows the bundle is intact and consistent, not who signed it.",
            file=sys.stderr,
        )
    return 0 if out["ok"] else 1


def cmd_evidence_key(args: argparse.Namespace) -> int:
    from hypotrek.evidence import fingerprint

    print(fingerprint(_lab(args).keys.public_key()))
    return 0


def _server_command(lab: str | None) -> list[str]:
    exe = shutil.which("hypotrek")
    cmd = [exe or "hypotrek", "serve"]
    if lab:
        cmd += ["--lab", str(Path(lab).expanduser().resolve())]
    return cmd


def cmd_setup(args: argparse.Namespace) -> int:
    cmd = _server_command(args.lab)
    if args.client == "claude":
        line = ["claude", "mcp", "add", "--scope", args.scope, "hypotrek", "--", *cmd]
        print("Register HypoTrek with Claude Code by running:\n")
        print("  " + " ".join(_quote(x) for x in line))
        # A shared .mcp.json must not contain this machine's paths, so it uses the bare command.
        print("\nOr, to share the setup with your team, commit this .mcp.json to your project")
        print("(each teammate needs `hypotrek` on their PATH, for example via `uv tool install`):\n")
        shared = {"mcpServers": {"hypotrek": {"command": "hypotrek", "args": ["serve"]}}}
        print(json.dumps(shared, indent=2))
    else:
        print("Register HypoTrek with Codex by running:\n")
        print("  " + " ".join(_quote(x) for x in ["codex", "mcp", "add", "hypotrek", "--", *cmd]))
        print("\nOr add this to ~/.codex/config.toml (or .codex/config.toml in a trusted project):\n")
        print("[mcp_servers.hypotrek]")
        print(f"command = {json.dumps(cmd[0])}")
        print(f"args = {json.dumps(cmd[1:])}")
        print("tool_timeout_sec = 120")
        print("startup_timeout_sec = 60")
        print("required = true")
    return 0


def _quote(s: str) -> str:
    return f'"{s}"' if " " in s else s


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hypotrek", description="HypoTrek: an MCP research lab for ML agents."
    )
    parser.add_argument("--version", action="version", version=f"hypotrek {__version__}")
    parser.add_argument("--lab", help="Lab directory (default: $HYPOTREK_LAB or ./.hypotrek)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="Run the MCP server (stdio by default)")
    p.add_argument("--actor", help="Name recorded as the author of actions (default: the MCP client's name)")
    p.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(func=cmd_serve)

    sub.add_parser("init", help="Create a lab").set_defaults(func=cmd_init)

    p = sub.add_parser("status", help="Show the lab overview or a study's status")
    p.add_argument("study", nargs="?")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("report", help="Render a study report")
    p.add_argument("study")
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_report)

    sub.add_parser("verify", help="Verify ledger integrity").set_defaults(func=cmd_verify)
    sub.add_parser("doctor", help="Check the installation").set_defaults(func=cmd_doctor)

    p = sub.add_parser("evidence", help="Export or verify signed evidence bundles")
    ev = p.add_subparsers(dest="evidence_command", required=True)
    e = ev.add_parser("export", help="Write a signed evidence bundle for a study")
    e.add_argument("study")
    e.add_argument("-o", "--output", help="Bundle path (default: <study>-evidence.zip)")
    e.set_defaults(func=cmd_evidence_export)
    e = ev.add_parser("verify", help="Check a bundle; needs no access to the lab")
    e.add_argument("bundle")
    e.add_argument("--key", help="Expected key fingerprint (from `hypotrek evidence key`)")
    e.set_defaults(func=cmd_evidence_verify)
    ev.add_parser("key", help="Print this lab's public key fingerprint").set_defaults(func=cmd_evidence_key)
    for action in ev.choices.values():
        action.add_argument("--lab", dest="lab", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    p = sub.add_parser("setup", help="Print the commands that register HypoTrek with an agent")
    p.add_argument("client", choices=["claude", "codex"])
    p.add_argument("--scope", choices=["local", "project", "user"], default="local")
    p.set_defaults(func=cmd_setup)

    # Allow --lab after the subcommand too.
    for action in sub.choices.values():
        action.add_argument("--lab", dest="lab", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    args = parser.parse_args(argv)
    from hypotrek.errors import HypoTrekError

    try:
        return int(args.func(args))
    except HypoTrekError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
