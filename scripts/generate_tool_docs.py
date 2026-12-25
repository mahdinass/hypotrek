"""Regenerate docs/lab/tools.md from the live MCP tool definitions.

uv run python scripts/generate_tool_docs.py
"""

from __future__ import annotations

import asyncio
import inspect
import os
import tempfile
from pathlib import Path

from mcp import Client

from hypotrek.lab.server import build_server

OUT = Path(__file__).resolve().parents[1] / "docs" / "lab" / "tools.md"

GROUPS = {
    "Orientation": ["lab_overview", "models_catalog"],
    "Data": ["dataset_register", "dataset_list", "dataset_profile"],
    "Studies": ["study_create", "study_status"],
    "Hypotheses": ["hypothesis_propose", "hypothesis_list", "hypothesis_conclude", "hypothesis_withdraw"],
    "Experiments": ["experiment_run", "run_status", "run_list", "run_cancel", "run_reproduce"],
    "Analysis": ["runs_compare", "run_diagnose"],
    "Confirmation": ["study_audit", "holdout_evaluate"],
    "Final models": ["model_export", "model_predict", "model_list"],
    "Memory": ["finding_record", "note_add", "knowledge_search"],
    "Collaboration": [
        "study_brief",
        "overlap_check",
        "review_submit",
        "candidate_freeze",
        "replication_status",
        "task_list",
        "agents_list",
    ],
    "Training runs outside the lab": ["training_preflight", "training_explain", "training_compare"],
    "Reporting and integrity": ["study_report", "ledger_verify"],
}
PIPE = "|"
ESCAPED_PIPE = "\\|"


def _type(schema: dict) -> str:
    """JSON schema to a short readable type."""
    if "anyOf" in schema:
        return " | ".join(_type(s) for s in schema["anyOf"] if s.get("type") != "null")
    if "enum" in schema:
        return " | ".join(f"`{v}`" for v in schema["enum"])
    t = schema.get("type", "any")
    if t == "array":
        return f"list[{_type(schema.get('items', {}))}]"
    names = {"object": "object", "string": "string", "integer": "int", "number": "number", "boolean": "bool"}
    return names.get(t, str(t))


def _cell(text: str) -> str:
    return text.replace(PIPE, ESCAPED_PIPE)


async def main() -> None:
    os.environ.setdefault("HYPOTREK_HOME", tempfile.mkdtemp())
    async with Client(build_server(tempfile.mkdtemp())) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    lines = [
        "# Tool reference",
        "",
        "Generated from the server's MCP tool definitions by `scripts/generate_tool_docs.py`.",
        "Every tool returns JSON. Errors an agent can fix are returned as tool errors with a message that",
        "says what to do next.",
        "",
    ]
    listed = {n for names in GROUPS.values() for n in names}
    assert listed == set(tools), f"update GROUPS: {set(tools) ^ listed}"
    for group, names in GROUPS.items():
        lines += [f"## {group}", ""]
        for name in names:
            t = tools[name]
            lines += [f"### `{name}`", "", inspect.cleandoc(t.description or ""), ""]
            props = t.input_schema.get("properties", {})
            required = set(t.input_schema.get("required", []))
            if not props:
                continue
            lines += ["| parameter | type | required | description |", "|---|---|---|---|"]
            for pname, ps in props.items():
                desc = ps.get("description", "")
                if ps.get("default") is not None:
                    desc = f"{desc} (default `{ps['default']}`)".strip()
                req = "yes" if pname in required else ""
                lines.append(f"| `{pname}` | {_cell(_type(ps))} | {req} | {_cell(desc)} |")
            lines.append("")
    lines += [
        "## Prompt and resource",
        "",
        "- Prompt `research_session(objective, data)`: the full research protocol with your objective.",
        "- Resource `hypotrek://protocol`: the research protocol as Markdown.",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
