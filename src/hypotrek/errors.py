"""Exception types.

Every error that an agent can cause and fix (bad arguments, exhausted budget,
unknown ids) is a :class:`HypoTrekError`. The MCP layer turns these into tool
errors whose message the agent reads, so messages should say what to do next.
"""


class HypoTrekError(Exception):
    """An anticipated, user- or agent-correctable failure."""


class NotFoundError(HypoTrekError):
    """A referenced entity does not exist."""


class BudgetExceededError(HypoTrekError):
    """A study's compute, run, or holdout budget would be exceeded."""


class IntegrityError(HypoTrekError):
    """A scientific-integrity rule was violated (leakage, holdout misuse, unsupported claims)."""
