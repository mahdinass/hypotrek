"""The coordinator's side of A2A: discover agents, delegate research tasks, follow them to the end.

Every delegated task is mirrored on the lab's task board (``tasks`` table) with its A2A task id,
lifecycle, structured result and usage, so the collaboration is inspectable from the lab alone.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import get_data_parts, new_data_part
from a2a.types import (
    AgentCard,
    CancelTaskRequest,
    GetTaskRequest,
    Message,
    Role,
    SendMessageConfiguration,
    SendMessageRequest,
    Task,
    TaskState,
)

TERMINAL = {
    TaskState.TASK_STATE_COMPLETED,
    TaskState.TASK_STATE_FAILED,
    TaskState.TASK_STATE_CANCELED,
    TaskState.TASK_STATE_REJECTED,
}
STATE_NAMES = {
    TaskState.TASK_STATE_SUBMITTED: "submitted",
    TaskState.TASK_STATE_WORKING: "working",
    TaskState.TASK_STATE_COMPLETED: "completed",
    TaskState.TASK_STATE_FAILED: "failed",
    TaskState.TASK_STATE_CANCELED: "canceled",
    TaskState.TASK_STATE_REJECTED: "rejected",
    TaskState.TASK_STATE_INPUT_REQUIRED: "input_required",
    TaskState.TASK_STATE_AUTH_REQUIRED: "auth_required",
}


@dataclass
class Delegation:
    agent: str
    a2a_task_id: str
    message_id: str
    state: str
    result: dict[str, Any] | None
    seconds: float
    timeline: list[tuple[float, str]]


class AgentClient:
    """A2A client for one agent endpoint, authenticated with that endpoint's bearer token."""

    def __init__(self, url: str, token: str):
        self.url = url.rstrip("/")
        self._http = httpx.AsyncClient(headers={"Authorization": f"Bearer {token}"}, timeout=60.0)
        self.card: AgentCard | None = None
        self._client: Any = None

    async def connect(self) -> AgentCard:
        self.card = await A2ACardResolver(httpx_client=self._http, base_url=self.url).get_agent_card()
        self._client = await create_client(
            agent=self.card, client_config=ClientConfig(streaming=False, httpx_client=self._http)
        )
        return self.card

    def skills(self) -> list[str]:
        assert self.card is not None
        return [s.name for s in self.card.skills]

    async def send(self, payload: dict[str, Any], message_id: str | None = None) -> tuple[str, str]:
        """Send a task without waiting for it to finish. Returns (A2A task id, message id)."""
        mid = message_id or str(uuid.uuid4())
        msg = Message(message_id=mid, role=Role.ROLE_USER, parts=[new_data_part({"hypotrek_task": payload})])
        req = SendMessageRequest(message=msg, configuration=SendMessageConfiguration(return_immediately=True))
        task_id = None
        async for chunk in self._client.send_message(req):
            task = _task_of(chunk)
            if task is not None:
                task_id = task.id
                break
        if task_id is None:
            raise RuntimeError("The agent did not create a task for the request.")
        return task_id, mid

    async def get(self, task_id: str) -> Task:
        return await self._client.get_task(GetTaskRequest(id=task_id))

    async def cancel(self, task_id: str) -> Task:
        return await self._client.cancel_task(CancelTaskRequest(id=task_id))

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
        await self._http.aclose()


def _task_of(chunk: Any) -> Task | None:
    if isinstance(chunk, Task):
        return chunk
    if isinstance(chunk, tuple) and chunk and isinstance(chunk[0], Task):
        return chunk[0]
    for attr in ("task",):
        t = getattr(chunk, attr, None)
        if isinstance(t, Task) and t.id:
            return t
    return None


def result_of(task: Task) -> dict[str, Any] | None:
    for art in task.artifacts:
        for d in get_data_parts(art.parts):
            if isinstance(d, dict) and ("answer" in d or "duplicate_of" in d):
                return d
    return None


async def follow(
    client: AgentClient,
    agent: str,
    task_id: str,
    message_id: str,
    timeout_seconds: float,
    poll_seconds: float = 2.0,
    should_cancel: Callable[[], bool] | None = None,
    on_state: Callable[[str], None] | None = None,
) -> Delegation:
    """Follow a delegated task until it ends; cancel it at the deadline or when asked to."""
    t0 = time.monotonic()
    timeline: list[tuple[float, str]] = [(0.0, "submitted")]
    state = "submitted"
    task: Task | None = None
    while True:
        task = await client.get(task_id)
        name = STATE_NAMES.get(task.status.state, str(task.status.state))
        if name != state:
            state = name
            timeline.append((round(time.monotonic() - t0, 1), state))
            if on_state is not None:
                on_state(state)
        if task.status.state in TERMINAL:
            break
        stop = "timeout" if time.monotonic() - t0 > timeout_seconds else None
        if stop is None and should_cancel is not None and should_cancel():
            stop = "cancelled"
        if stop is not None:
            with contextlib.suppress(Exception):
                await client.cancel(task_id)
            for _ in range(60):
                task = await client.get(task_id)
                if task.status.state in TERMINAL:
                    break
                await asyncio.sleep(1.0)
            state = stop
            timeline.append((round(time.monotonic() - t0, 1), f"{stop}: cancel requested"))
            break
        await asyncio.sleep(poll_seconds)
    return Delegation(
        agent=agent,
        a2a_task_id=task_id,
        message_id=message_id,
        state=state,
        result=result_of(task) if task is not None else None,
        seconds=round(time.monotonic() - t0, 1),
        timeline=timeline,
    )


async def delegate(
    client: AgentClient,
    agent: str,
    payload: dict[str, Any],
    timeout_seconds: float,
    message_id: str | None = None,
    poll_seconds: float = 2.0,
) -> Delegation:
    """Send a task and follow it until it ends, cancelling it at the deadline."""
    task_id, mid = await client.send(payload, message_id)
    return await follow(client, agent, task_id, mid, timeout_seconds, poll_seconds)
