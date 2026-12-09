"""An A2A (Agent2Agent protocol 1.0) endpoint for one research agent.

Built on the official ``a2a-sdk``. The endpoint publishes an Agent Card at
``/.well-known/agent-card.json`` that lists the research task kinds the agent accepts as skills and
declares HTTP bearer authentication. Every other request must carry the endpoint's bearer token.

A task arrives as a message with one structured data part::

    {"hypotrek_task": {"kind": "explore", "study_id": "...", "task_id": "...", "prompt": "...",
                       "lab": "<lab directory>", "deadline_minutes": 40}}

The endpoint runs it with the agent's adapter (a headless Claude Code or Codex session, or the
scripted agent), streams status updates (submitted, working, completed, failed or canceled), and
returns one data artifact with the agent's structured answer and its usage. Cancellation kills the
agent's process tree. A message id that was already processed is not executed again: the endpoint
answers with a reference to the original task (re-delivery protection); the lab's idempotency keys
protect the research state independently of this.

Bind to loopback. The token protects against other local processes, not against a compromised
host; there is no TLS on loopback.
"""

from __future__ import annotations

import asyncio
import hmac
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from a2a.helpers import get_data_parts, new_data_part, new_task_from_user_message, new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
    StringList,
    TaskState,
)
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from hypotrek import __version__

PROTOCOL_VERSION = "1.0"
CARD_PATH = "/.well-known/agent-card.json"
TASK_KINDS = {
    "explore": "Explore the data and establish baselines; register falsifiable hypotheses with plans.",
    "review": "Independently review other agents' hypotheses, findings or final-candidate freezes.",
    "confirm": "Run approved confirmatory experiments and conclude them.",
    "replicate": "Re-run other agents' supported results with new seeds and review their findings.",
    "finalize": "Choose and freeze a final candidate with a written justification.",
    "solo": "Carry out a complete study alone.",
    "setup": "Register the data and create the team's managed study.",
    "revise": "Withdraw or revise own hypotheses that drew objections.",
    "report": "Write the team's structured final answer after the confirmatory evaluation.",
    "investigate": "As the primary researcher: explore, then pre-register the confirmatory hypotheses.",
    "critique": "As an independent methodologist: assess the risks, then review the registered plans.",
    "final_review": "Review the findings and the final-candidate freeze against the replication results.",
    "refinalize": "Answer an objection to the final-candidate freeze, once.",
}

# A runner executes one task: (task payload, cancel event) -> (answer dict or None, usage dict, error).
Runner = Callable[[dict[str, Any], threading.Event], tuple[dict[str, Any] | None, dict[str, Any], str | None]]


def build_agent_card(name: str, description: str, url: str, kinds: list[str] | None = None) -> AgentCard:
    kinds = kinds or list(TASK_KINDS)
    return AgentCard(
        name=name,
        description=description,
        version=__version__,
        default_input_modes=["application/json"],
        default_output_modes=["application/json"],
        capabilities=AgentCapabilities(streaming=True),
        supported_interfaces=[
            AgentInterface(protocol_binding="JSONRPC", url=url, protocol_version=PROTOCOL_VERSION)
        ],
        security_schemes={
            "bearer": SecurityScheme(
                http_auth_security_scheme=HTTPAuthSecurityScheme(
                    scheme="Bearer", description="Per-deployment shared secret issued by the coordinator."
                )
            )
        },
        security_requirements=[SecurityRequirement(schemes={"bearer": StringList()})],
        skills=[
            AgentSkill(
                id=f"hypotrek.{k}",
                name=k,
                description=TASK_KINDS[k],
                tags=["hypotrek", "ml-research"],
                input_modes=["application/json"],
                output_modes=["application/json"],
            )
            for k in kinds
        ],
    )


class ResearchExecutor(AgentExecutor):
    def __init__(self, runner: Runner, kinds: list[str]):
        self.runner = runner
        self.kinds = set(kinds)
        self._seen: dict[str, str] = {}  # message id -> task id
        self._cancel: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        msg = context.message
        task = context.current_task or new_task_from_user_message(msg)
        if not context.current_task:
            await event_queue.enqueue_event(task)
        upd = TaskUpdater(event_queue=event_queue, task_id=task.id, context_id=task.context_id)
        with self._lock:
            original = self._seen.get(msg.message_id)
            if original is None:
                self._seen[msg.message_id] = task.id
        if original is not None and original != task.id:
            await upd.add_artifact(parts=[new_data_part({"duplicate_of": original})], name="duplicate")
            await upd.update_status(
                TaskState.TASK_STATE_REJECTED,
                message=new_text_message(
                    f"Message {msg.message_id} was already received as task {original}."
                ),
            )
            return
        payloads = [d.get("hypotrek_task") for d in get_data_parts(msg.parts) if isinstance(d, dict)]
        payload = next((p for p in payloads if isinstance(p, dict)), None)
        if payload is None or payload.get("kind") not in self.kinds:
            await upd.update_status(
                TaskState.TASK_STATE_REJECTED,
                message=new_text_message(
                    f"Expected a 'hypotrek_task' data part whose kind is one of {sorted(self.kinds)}."
                ),
            )
            return
        cancel = threading.Event()
        self._cancel[task.id] = cancel
        await upd.update_status(
            TaskState.TASK_STATE_WORKING, message=new_text_message(f"Working on {payload['kind']} task.")
        )
        try:
            answer, usage, error = await asyncio.to_thread(self.runner, payload, cancel)
        except asyncio.CancelledError:
            cancel.set()
            raise
        finally:
            self._cancel.pop(task.id, None)
        if cancel.is_set():
            await upd.update_status(TaskState.TASK_STATE_CANCELED, message=new_text_message("Cancelled."))
            return
        await upd.add_artifact(
            parts=[new_data_part({"answer": answer, "usage": usage, "error": error})], name="hypotrek_result"
        )
        if answer is None:
            await upd.update_status(
                TaskState.TASK_STATE_FAILED, message=new_text_message(error or "No answer.")
            )
        else:
            await upd.update_status(TaskState.TASK_STATE_COMPLETED, message=new_text_message("Done."))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        tid = context.task_id or (context.current_task.id if context.current_task else None)
        ev = self._cancel.get(tid or "")
        if ev is not None:
            ev.set()
        if context.current_task is not None:
            upd = TaskUpdater(
                event_queue=event_queue,
                task_id=context.current_task.id,
                context_id=context.current_task.context_id,
            )
            await upd.update_status(
                TaskState.TASK_STATE_CANCELED, message=new_text_message("Cancelled on request.")
            )


class BearerAuth(BaseHTTPMiddleware):
    """Require ``Authorization: Bearer <token>`` on everything except the public Agent Card."""

    def __init__(self, app: Any, token: str):
        super().__init__(app)
        self.token = token

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        if request.url.path == CARD_PATH and request.method == "GET":
            return await call_next(request)
        header = request.headers.get("authorization", "")
        given = header[7:] if header.lower().startswith("bearer ") else ""
        if not given or not hmac.compare_digest(given, self.token):
            return JSONResponse(
                {"error": "unauthorized"},
                status_code=401,
                headers={"WWW-Authenticate": 'Bearer realm="hypotrek-a2a"'},
            )
        return await call_next(request)


def build_app(
    name: str, description: str, url: str, token: str, runner: Runner, kinds: list[str] | None = None
) -> Starlette:
    if not token or len(token) < 16:
        raise ValueError("An A2A endpoint needs a bearer token of at least 16 characters.")
    kinds = kinds or list(TASK_KINDS)
    card = build_agent_card(name, description, url, kinds)
    handler = DefaultRequestHandler(
        agent_executor=ResearchExecutor(runner, kinds), task_store=InMemoryTaskStore(), agent_card=card
    )
    routes = [*create_agent_card_routes(card), *create_jsonrpc_routes(handler, "/")]
    app = Starlette(routes=routes)
    app.add_middleware(BearerAuth, token=token)
    return app


def serve(app: Starlette, host: str, port: int) -> None:
    import uvicorn

    if host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(
            "Refusing to bind an agent endpoint to a non-loopback address. These endpoints run agents "
            "that act on your lab; expose them only through an authenticated, encrypted proxy."
        )
    uvicorn.run(app, host=host, port=port, log_level="warning")


def _relative(path: str | None, root: Path) -> str | None:
    if not path:
        return path
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(path).name


def cli_runner(agent: Any, workroot: Path) -> Runner:
    """A runner that executes each task with a headless agent CLI (``adapters.run_cli_agent``)."""
    from hypotrek.collab import adapters

    def run(
        payload: dict[str, Any], cancel: threading.Event
    ) -> tuple[dict[str, Any] | None, dict[str, Any], str | None]:
        cfg = adapters.AgentConfig(
            **{
                **agent.__dict__,
                "timeout_minutes": float(payload.get("deadline_minutes") or agent.timeout_minutes),
            }
        )
        wd = workroot / f"{payload.get('task_id') or 'task'}"
        lab = Path(payload["lab"]) if payload.get("lab") else None
        out = adapters.run_cli_agent(
            cfg,
            payload["prompt"],
            wd,
            lab,
            cancel,
            schema=payload.get("answer_schema"),
            session_key=payload.get("session_key"),
            session_root=workroot / "sessions",
        )
        usage = dict(out.usage)
        usage.update(
            {
                "exit_code": out.exit_code,
                "timed_out": out.timed_out,
                "usage_limited": out.usage_limited,
                # Relative to the endpoint's work folder: task records travel in evidence bundles.
                "transcript": _relative(out.transcript, workroot),
            }
        )
        err = out.error
        if out.timed_out:
            err = f"The agent did not finish within {cfg.timeout_minutes} minutes."
        if out.usage_limited:
            err = "The agent's subscription usage limit was reached."
        return (None if out.usage_limited else out.answer), usage, err

    return run
