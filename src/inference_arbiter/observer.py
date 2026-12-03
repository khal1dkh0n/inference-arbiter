"""Stage observer: an optional callback that is told what a run is doing as it does it.

A caller passes `observer` to `Harness`. The harness and its pipelines then report each
stage of a run through a `StageReporter`. Without an observer nothing is reported and a
run behaves exactly as before.

A stage that takes time reports `started` and then `finished`. A stage that is a decision
made in code (a route choice, a schema gate, a decision table) reports `finished` only.
`detail` holds plain values (text, numbers, booleans, lists and dicts of those), so an
observer can serialise an event without knowing the harness types.

The observer never changes a run. If it raises, the reporter keeps the first failure in
`failure`, stops calling the observer for the rest of that run, and the run goes on.
Some pipelines run two stages at the same time on two threads; the reporter calls the
observer under a lock, so an observer is never entered twice at once.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from inference_arbiter.sandbox import SandboxResult
from inference_arbiter.schemas import CallResult

StagePhase = Literal["started", "finished"]

PHASE_STARTED: StagePhase = "started"
PHASE_FINISHED: StagePhase = "finished"

# Every run.
STAGE_RUN = "run"
STAGE_ROUTE = "route"
STAGE_TELEMETRY = "telemetry"
# Auto mode.
STAGE_COMPUTATION_CHECK = "computation_check"
STAGE_AUTO_DECISION = "auto_decision"
# Route mode, and the closed-book call auto falls back to.
STAGE_TRIAGE = "triage"
STAGE_ANSWER = "answer"
# Chain, openbook, execute and codetest share these.
STAGE_DRAFT = "draft"
STAGE_SCHEMA_GATE = "schema_gate"
STAGE_REPAIR = "repair"
# Chain mode.
STAGE_VERIFY = "verify"
# Openbook, stuffed and mcp modes.
STAGE_SOURCE_LOAD = "source_load"
STAGE_RETRIEVAL = "retrieval"
STAGE_QUOTE_CHECK = "quote_check"
STAGE_GROUNDING = "grounding"
STAGE_GROUNDING_DECISION = "grounding_decision"
STAGE_ESCALATE = "escalate"
# Mcp mode.
STAGE_TOOL_SERVER = "tool_server"
STAGE_TOOL_CALL = "tool_call"
STAGE_PLAN = "plan"
STAGE_PLAN_DECISION = "plan_decision"
# Execute and codetest modes.
STAGE_SANDBOX = "sandbox"
STAGE_EXECUTE_DECISION = "execute_decision"
STAGE_CROSS_CHECK = "cross_check"
STAGE_INTERFACE = "interface"
STAGE_TESTS = "tests"
STAGE_TEST_DECISION = "test_decision"

ALL_STAGES = (
    STAGE_RUN,
    STAGE_COMPUTATION_CHECK,
    STAGE_SOURCE_LOAD,
    STAGE_AUTO_DECISION,
    STAGE_TRIAGE,
    STAGE_ROUTE,
    STAGE_ANSWER,
    STAGE_DRAFT,
    STAGE_SCHEMA_GATE,
    STAGE_VERIFY,
    STAGE_REPAIR,
    STAGE_RETRIEVAL,
    STAGE_QUOTE_CHECK,
    STAGE_GROUNDING,
    STAGE_GROUNDING_DECISION,
    STAGE_ESCALATE,
    STAGE_TOOL_SERVER,
    STAGE_TOOL_CALL,
    STAGE_PLAN,
    STAGE_PLAN_DECISION,
    STAGE_SANDBOX,
    STAGE_EXECUTE_DECISION,
    STAGE_CROSS_CHECK,
    STAGE_INTERFACE,
    STAGE_TESTS,
    STAGE_TEST_DECISION,
    STAGE_TELEMETRY,
)


@dataclass(frozen=True)
class StageEvent:
    stage: str
    phase: StagePhase
    detail: dict[str, Any] = field(default_factory=dict)


StageObserver = Callable[[StageEvent], None]


class StageReporter:
    """Reports the stages of one run to one observer. One reporter per run."""

    def __init__(self, observer: StageObserver | None = None) -> None:
        self._observer = observer
        self._lock = threading.Lock()
        # "<error class>: <message>" of the first observer failure of this run.
        self.failure: str | None = None

    @property
    def active(self) -> bool:
        """Whether anybody is listening. False once the observer has failed."""
        return self._observer is not None and self.failure is None

    def _report(self, stage: str, phase: StagePhase, detail: dict[str, Any]) -> None:
        if self._observer is None:
            return
        with self._lock:
            if self.failure is not None:
                return
            try:
                self._observer(StageEvent(stage=stage, phase=phase, detail=detail))
            except Exception as observer_error:
                self.failure = f"{type(observer_error).__name__}: {observer_error}"

    def started(self, stage: str, **detail: Any) -> None:
        self._report(stage, PHASE_STARTED, detail)

    def finished(self, stage: str, **detail: Any) -> None:
        self._report(stage, PHASE_FINISHED, detail)


# The reporter of a run nobody observes. It holds no observer, so it never records a failure.
NO_STAGES = StageReporter()


def call_detail(tier: str, result: CallResult, effort: str | None = None) -> dict[str, Any]:
    """What one model call returned, for the `finished` event of the stage that made it."""
    return {
        "tier": tier,
        "effort": effort,
        "status": result.status,
        "error_type": result.error_type,
        "error_message": result.error_message,
        "text": result.text,
        "latency_ms": result.latency_ms,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "cost_usd": result.cost_usd,
    }


def sandbox_detail(result: SandboxResult) -> dict[str, Any]:
    """What one sandbox run returned, for the `finished` event of the sandbox stage."""
    return {
        "sandbox_name": result.sandbox_name,
        "status": result.status,
        "error_type": result.error_type,
        "exit_code": result.exit_code,
        "timed_out": result.timed_out,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "duration_ms": result.duration_ms,
        "total_ms": result.total_ms,
        "network_policy": result.network_policy,
        "sandbox_removed": result.sandbox_removed,
    }
