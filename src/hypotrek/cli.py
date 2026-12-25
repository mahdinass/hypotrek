"""Command line interface: ``hypotrek preflight | explain | doctor``.

The commands of the frozen lab (``serve``, ``init``, ``status``, ``report``, ``verify``, ``evidence`` and
``agents``) still work for the recorded benchmarks and the tests, but are left out of the help.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path

from hypotrek import __version__

LAB_COMMANDS = ("serve", "init", "status", "report", "verify", "evidence", "agents")


def _lab(args: argparse.Namespace, create: bool = False):
    from hypotrek.lab import Lab

    return Lab.open(args.lab, create=create, actor="cli")


def cmd_serve(args: argparse.Namespace) -> int:
    from hypotrek.lab.server import serve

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
    print(f"hypotrek {__version__}  python {platform.python_version()}  {platform.platform()}")
    for pkg, use in (("numpy", "the adviser"), ("torch", "the recorder")):
        try:
            print(f"  {pkg:<7} {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            print(f"  {pkg:<7} not installed (only needed for {use})")
    print(f"  claude  {'found' if shutil.which('claude') else 'not on PATH'}")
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
    from hypotrek.lab.evidence import export_bundle

    out = export_bundle(_lab(args), args.study, args.output or f"{args.study}-evidence.zip")
    print(json.dumps(out, indent=2))
    return 0


def cmd_evidence_verify(args: argparse.Namespace) -> int:
    from hypotrek.lab.evidence import verify_bundle

    out = verify_bundle(args.bundle, args.key)
    print(json.dumps(out, indent=2))
    if not args.key:
        print(
            "note: no --key given, so this shows the bundle is intact and consistent, not who signed it.",
            file=sys.stderr,
        )
    return 0 if out["ok"] else 1


def cmd_evidence_key(args: argparse.Namespace) -> int:
    from hypotrek.lab.evidence import fingerprint

    print(fingerprint(_lab(args).keys.public_key()))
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
    from hypotrek.lab import governance

    print(json.dumps(governance.revoke_agent(_lab(args), args.name), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hypotrek",
        description="HypoTrek: say why a model did better, not just that it did.",
        epilog="The reason map: python -m hypotrek.why. Saved conclusions: python -m hypotrek.brain.",
    )
    parser.add_argument("--version", action="version", version=f"hypotrek {__version__}")
    parser.add_argument("--lab", help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", required=True, metavar="{preflight,explain,doctor}")

    p = sub.add_parser("serve")
    p.add_argument("--actor", help="Name recorded as the author of actions (default: the MCP client's name)")
    p.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(func=cmd_serve)

    sub.add_parser("init").set_defaults(func=cmd_init)

    p = sub.add_parser("status")
    p.add_argument("study", nargs="?")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("report")
    p.add_argument("study")
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_report)

    sub.add_parser("verify").set_defaults(func=cmd_verify)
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

    p = sub.add_parser("evidence")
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

    p = sub.add_parser("agents")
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
    except ModuleNotFoundError as e:
        if args.command not in LAB_COMMANDS:
            raise
        print(f"error: {e.name} is missing. The lab needs the 'lab' extra.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
