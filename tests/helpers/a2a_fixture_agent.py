"""A minimal A2A endpoint for protocol tests: it sleeps for payload['sleep'] seconds and answers.

Run as a separate process: python a2a_fixture_agent.py <port>; the bearer token is read from
HYPOTREK_A2A_TOKEN.
"""

from __future__ import annotations

import os
import sys
import time

from hypotrek.collab.a2a_server import build_app, serve


def runner(payload, cancel):
    t0 = time.monotonic()
    while time.monotonic() - t0 < float(payload.get("sleep", 0.2)):
        if cancel.is_set():
            return None, {}, "cancelled"
        time.sleep(0.05)
    if payload.get("fail"):
        return None, {"wall_seconds": 0.1}, "asked to fail"
    return {"summary": f"did {payload['kind']}", "echo": payload.get("echo")}, {"input_tokens": 7}, None


if __name__ == "__main__":
    port = int(sys.argv[1])
    app = build_app(
        "fixture",
        "A2A protocol test agent",
        f"http://127.0.0.1:{port}/",
        os.environ["HYPOTREK_A2A_TOKEN"],
        runner,
        kinds=["explore", "review"],
    )
    serve(app, "127.0.0.1", port)
