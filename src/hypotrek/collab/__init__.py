"""Collaborative research: several independent agents working on one managed HypoTrek study.

The pieces are deliberately separate:

* ``hypotrek.governance`` and ``hypotrek.coordination`` (the scientific core) decide what is
  allowed and keep the record. They do not know about A2A.
* ``adapters`` run one research task with one agent: Claude Code or Codex through their documented
  headless CLIs, or a scripted agent used for protocol tests.
* ``a2a_server`` exposes an adapter as an Agent2Agent (A2A) protocol endpoint; ``a2a_client`` lets
  the coordinator discover agents and delegate tasks to them. A2A is transport only.
* ``orchestrator`` is the coordinator: a fixed, phase-structured research protocol in software.

The A2A parts need the optional dependency: ``pip install 'hypotrek[a2a]'``.
"""

import os as _os

# The SDK's legacy tracing hook warns on import and is not used here.
_os.environ.setdefault("OTEL_INSTRUMENTATION_A2A_SDK_ENABLED", "false")
