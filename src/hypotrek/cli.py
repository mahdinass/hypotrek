"""Command line interface: ``hypotrek serve | init | status | report | verify | doctor | setup | preflight |
explain | agents | collab | a2a | evidence``."""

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


def cmd_preflight(args: argparse.Namespace) -> int:
    from hypotrek.causes import SIGNALS
    from hypotrek.explain import preflight

    if args.run is None and not args.recorded:
        print("The signals HypoTrek can use, and how to record them:\n")
        for name, how in SIGNALS.items():
            print(f"  {name:<13} {how}")
        print("\nNext: hypotrek preflight TRIAL_RUN, or --recorded train_loss,val_loss,...")
        return 0
    recorded = [s.strip() for s in args.recorded.split(",") if s.strip()] if args.recorded else None
    out = preflight(args.run, recorded)
    if args.json:
        print(json.dumps(out, indent=2))
        return 0 if out["ready"] else 1
    if out["ready"]:
        print("Ready. If this run fails, every cause HypoTrek knows can be checked.")
    else:
        print("If this run fails, these causes could not be told apart:\n")
        for c in out["could_not_explain"]:
            print(f"  - {c['title']}")
        print("\nAdd before running:\n")
        for a in out["add_before_running"]:
            print(f"  - {a['how']}")
    if out.get("also"):
        print(f"\n{out['also']}")
    return 0 if out["ready"] else 1


def cmd_explain(args: argparse.Namespace) -> int:
    from hypotrek.explain import compare, to_markdown, write_note

    if args.good:
        print(json.dumps(compare(args.run, args.good), indent=2))
        return 0
    for run in args.run:
        result, note = write_note(run)
        print(json.dumps(result, indent=2) if args.json else to_markdown(result, Path(run).name))
        print(f"Saved to {note}", file=sys.stderr)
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
    elif args.client == "gemini":
        print("Register HypoTrek with Google's Antigravity CLI (agy), which runs Gemini, by running:\n")
        print("  " + " ".join(_quote(x) for x in ["agy", "mcp", "add", "hypotrek", "--", *cmd]))
        print(
            "\nOr add this to ~/.gemini/config/mcp_config.json (or .agents/mcp_config.json in a project):\n"
        )
        print(json.dumps({"mcpServers": {"hypotrek": {"command": cmd[0], "args": cmd[1:]}}}, indent=2))
        print("\nWith the older Gemini CLI instead:\n")
        print("  " + " ".join(_quote(x) for x in ["gemini", "mcp", "add", "hypotrek", *cmd]))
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


# ----------------------------------------------------------------------------------------------
# Agent identities
# ----------------------------------------------------------------------------------------------
def cmd_agents_add(args: argparse.Namespace) -> int:
    lab = _lab(args)
    out = lab.add_agent(args.name, args.capabilities.split(","), provider=args.provider)
    print(f"Agent '{out['name']}' registered with capabilities {out['capabilities']}.")
    print("Its token is shown once. Give it to that agent's MCP server as HYPOTREK_AGENT_TOKEN:\n")
    print(f"  {out['token']}")
    return 0


def cmd_agents_list(args: argparse.Namespace) -> int:
    print(json.dumps(_lab(args).list_agents(), indent=2, default=str))
    return 0


def cmd_agents_revoke(args: argparse.Namespace) -> int:
    from hypotrek import governance

    print(json.dumps(governance.revoke_agent(_lab(args), args.name), indent=2))
    return 0


# ----------------------------------------------------------------------------------------------
# Collaborative studies
# ----------------------------------------------------------------------------------------------
def _parse_agent(text: str):
    """``name=kind[:model]``, for example ``claude=claude:opus`` or ``codex=codex:gpt-6.1-sol``."""
    from hypotrek.collab.orchestrator import AgentSpec
    from hypotrek.errors import HypoTrekError

    name, _, rest = text.partition("=")
    kind, _, model = rest.partition(":")
    if not name or kind not in ("claude", "codex", "scripted"):
        raise HypoTrekError(
            f"--agent takes name=kind[:model] with kind claude, codex or scripted; got '{text}'"
        )
    return AgentSpec(name=name, kind=kind, model=model or None)


def cmd_collab_start(args: argparse.Namespace) -> int:
    from hypotrek.collab import orchestrator as orch

    lab = _lab(args)
    sid = args.study
    if sid is None:
        if not (args.dataset and args.title and args.objective):
            print("error: give --study, or --dataset, --title and --objective to create one", file=sys.stderr)
            return 2
        budget = {}
        if args.max_runs:
            budget["max_runs"] = args.max_runs
        if args.compute_hours:
            budget["max_compute_seconds"] = int(args.compute_hours * 3600)
        sid = lab.create_study(
            args.title,
            args.objective,
            args.dataset,
            args.metric,
            budget or None,
            governance_settings="managed",
        )["study_id"]
        print(f"Created study {sid} with managed governance.")
    agents = [_parse_agent(a) for a in args.agent]
    for a in agents:
        a.timeout_minutes = args.task_minutes
    out = orch.init_collaboration(
        lab, sid, agents, args.lead, args.max_exploration_runs, args.max_hypotheses, not args.no_holdout
    )
    print(json.dumps(out, indent=2))
    if args.no_run:
        print(f"Run it with: hypotrek collab resume {sid}")
        return 0
    return _collab_run(args, sid)


def _collab_run(args: argparse.Namespace, study_id: str) -> int:
    from hypotrek.collab.orchestrator import Coordinator

    result = Coordinator(_lab(args).root, study_id).run()
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["status"] == "finished" else 1


def cmd_collab_resume(args: argparse.Namespace) -> int:
    return _collab_run(args, args.study)


def cmd_collab_status(args: argparse.Namespace) -> int:
    from hypotrek.collab import orchestrator as orch

    data = orch.status(_lab(args), args.study)
    if not args.verbose:
        data["tasks"] = [
            {k: t.get(k) for k in ("id", "kind", "assigned_to", "status")} for t in data["tasks"]
        ]
    print(json.dumps(data, indent=2, default=str))
    return 0


def cmd_collab_cancel(args: argparse.Namespace) -> int:
    from hypotrek.collab import orchestrator as orch

    print(json.dumps(orch.request_cancel(_lab(args), args.study), indent=2))
    return 0


def cmd_a2a_serve(args: argparse.Namespace) -> int:
    """Serve one agent of a collaboration as an A2A endpoint (started by the coordinator)."""
    import os

    from hypotrek.collab import a2a_server
    from hypotrek.collab import orchestrator as orch

    lab = _lab(args)
    state, _ = orch.load_state(lab, args.study)
    spec = next((a for a in state["config"]["agents"] if a["name"] == args.agent), None)
    if spec is None:
        print(f"error: no agent '{args.agent}' in this collaboration", file=sys.stderr)
        return 2
    a2a_token = os.environ.get("HYPOTREK_A2A_TOKEN", "")
    lab_token = os.environ.get("HYPOTREK_AGENT_TOKEN", "")
    if spec["kind"] == "scripted":
        from hypotrek.collab import scripted

        runner = scripted.runner(lab_token)
    else:
        from hypotrek.collab.adapters import AgentConfig

        cfg = AgentConfig(
            name=args.agent,
            kind=spec["kind"],
            model=spec.get("model"),
            token=lab_token,
            timeout_minutes=spec["timeout_minutes"],
            reasoning_effort=spec.get("reasoning_effort", "medium"),
        )
        runner = a2a_server.cli_runner(cfg, orch.collab_dir(lab, args.study) / "work" / args.agent)
    port = int(spec["port"])
    url = f"http://127.0.0.1:{port}/"
    desc = f"HypoTrek research agent '{args.agent}' ({spec['kind']} {spec.get('model') or ''})".strip()
    app = a2a_server.build_app(args.agent, desc, url, a2a_token, runner)
    a2a_server.serve(app, "127.0.0.1", port)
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

    p = sub.add_parser("preflight", help="Before a run: which failures could you not explain afterwards?")
    p.add_argument("run", nargs="?", help="Folder of a short trial run made with hypotrek.recorder")
    p.add_argument("--recorded", help="Instead of a trial run: comma-separated signals the script records")
    p.add_argument("--json", action="store_true", help="Print JSON")
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("explain", help="After a run: why did it work or fail?")
    p.add_argument("run", nargs="+", help="Folder of a recorded run")
    p.add_argument("--good", nargs="+", help="Good runs to compare with: shows what separates them")
    p.add_argument("--json", action="store_true", help="Print JSON")
    p.set_defaults(func=cmd_explain)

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

    p = sub.add_parser("agents", help="Register, list or revoke agent identities")
    ag = p.add_subparsers(dest="agents_command", required=True)
    e = ag.add_parser("add", help="Register an agent and print its token (shown once)")
    e.add_argument("name")
    e.add_argument(
        "--capabilities",
        default="hypothesize,experiment,review,replicate",
        help="Comma-separated: coordinate, hypothesize, experiment, review, replicate",
    )
    e.add_argument("--provider", help="For example claude or codex")
    e.set_defaults(func=cmd_agents_add)
    ag.add_parser("list", help="List agent identities").set_defaults(func=cmd_agents_list)
    e = ag.add_parser("revoke", help="Revoke an agent's token")
    e.add_argument("name")
    e.set_defaults(func=cmd_agents_revoke)
    for action in ag.choices.values():
        action.add_argument("--lab", dest="lab", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    p = sub.add_parser("collab", help="Run a collaborative multi-agent study")
    co = p.add_subparsers(dest="collab_command", required=True)
    e = co.add_parser("start", help="Set up a collaboration (and a managed study) and run it")
    e.add_argument("--study", help="An existing study with managed governance")
    e.add_argument("--dataset", help="Dataset id or name, to create a new study")
    e.add_argument("--title")
    e.add_argument("--objective")
    e.add_argument("--metric")
    e.add_argument("--max-runs", type=int, help="Study run budget")
    e.add_argument("--compute-hours", type=float, help="Study compute budget")
    e.add_argument(
        "--agent",
        action="append",
        required=True,
        help="name=kind[:model], kind claude, codex or scripted; give at least two",
    )
    e.add_argument("--lead", help="The agent that freezes the final candidate (default: the first)")
    e.add_argument("--task-minutes", type=float, default=40, help="Deadline for each delegated task")
    e.add_argument("--max-exploration-runs", type=int, default=6)
    e.add_argument("--max-hypotheses", type=int, default=2)
    e.add_argument(
        "--no-holdout", action="store_true", help="Do not evaluate the frozen candidate on the holdout"
    )
    e.add_argument("--no-run", action="store_true", help="Only set it up")
    e.set_defaults(func=cmd_collab_start)
    e = co.add_parser("resume", help="Run a collaboration from its first unfinished phase")
    e.add_argument("study")
    e.set_defaults(func=cmd_collab_resume)
    e = co.add_parser("status", help="Phase, tasks and delegations of a collaboration")
    e.add_argument("study")
    e.add_argument("-v", "--verbose", action="store_true")
    e.set_defaults(func=cmd_collab_status)
    e = co.add_parser("cancel", help="Ask a running coordinator to cancel its tasks and stop")
    e.add_argument("study")
    e.set_defaults(func=cmd_collab_cancel)
    for action in co.choices.values():
        action.add_argument("--lab", dest="lab", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    p = sub.add_parser("a2a", help="A2A endpoints (needs the 'a2a' extra)")
    aa = p.add_subparsers(dest="a2a_command", required=True)
    e = aa.add_parser("serve", help="Serve one collaboration agent over A2A on loopback")
    e.add_argument("--study", required=True)
    e.add_argument("--agent", required=True)
    e.add_argument("--lab", dest="lab", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    e.set_defaults(func=cmd_a2a_serve)

    p = sub.add_parser("setup", help="Print the commands that register HypoTrek with an agent")
    p.add_argument("client", choices=["claude", "codex", "gemini"])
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
