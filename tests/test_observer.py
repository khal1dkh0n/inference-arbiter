"""The stage observer: which stages each mode reports, in what order, and that it cannot change a run.

Fake clients, a fake sandbox runner and a fake tool session. No model, no network.
"""

from __future__ import annotations

import json

import pytest

from inference_arbiter import observer
from inference_arbiter.observer import StageEvent, StageReporter
from inference_arbiter.router import Harness, UnknownTierError
from inference_arbiter.schemas import AskRequest

from conftest import (
    HarnessKit,
    draft_json,
    error_result,
    execute_draft_json,
    make_chain_config,
    make_config,
    make_execute_config,
    make_mcp_config,
    make_openbook_config,
    ok_result,
    program_output,
    triage_json,
    verdict_json,
)
from test_codetest import codetest_config, run_output, script_drafts
from test_computation_check import check_json
from test_cross_check import cross_config
from test_mcpdocs import GOOD_PLAN, docs, plan, script_grounded  # noqa: F401  (docs is a fixture)
from test_openbook import QUESTION, grounding_report, openbook_draft, source_paths  # noqa: F401

STARTED = "started"
FINISHED = "finished"

# Fields of a result that differ between two runs of the same scripted scenario.
RUN_SPECIFIC_FIELDS = {"trace_id", "total_latency_ms"}


def observe(kit: HarnessKit) -> list[StageEvent]:
    """Rebuild the kit's harness with an observer and return the list its events land in."""
    events: list[StageEvent] = []
    kit.harness = Harness(
        kit.config,
        {"ollama": kit.client, "openrouter": kit.client},
        kit.telemetry,
        sandbox_runner=kit.sandbox_runner,
        tool_session_opener=kit.tool_sessions,
        observer=events.append,
    )
    return events


def trail(events: list[StageEvent]) -> list[tuple[str, str]]:
    for event in events:
        assert event.stage in observer.ALL_STAGES
        # Every detail is plain data: an observer can serialise it as it is.
        json.dumps(event.detail)
    return [(event.stage, event.phase) for event in events]


def both(stage: str) -> list[tuple[str, str]]:
    return [(stage, STARTED), (stage, FINISHED)]


def details(events: list[StageEvent], stage: str, phase: str = FINISHED) -> list[dict]:
    return [event.detail for event in events if (event.stage, event.phase) == (stage, phase)]


RUN_START = [("run", STARTED)]
RUN_END = [*both("telemetry"), ("run", FINISHED)]


# ---- route mode ----


def test_route_mode_reports_triage_route_and_answer():
    kit = HarnessKit(make_config())
    events = observe(kit)
    kit.client.script("triage-model", triage_json("local", 0.95))
    kit.client.script("local-model", ok_result("a nonce is used once"))

    result = kit.harness.answer(AskRequest.from_question("what is a nonce?", mode="route"))

    assert trail(events) == [*RUN_START, *both("triage"), ("route", FINISHED), *both("answer"), *RUN_END]
    assert details(events, "triage")[0]["label"] == "local"
    assert details(events, "triage")[0]["confidence"] == 0.95
    route = details(events, "route")[0]
    assert (route["selected_tier"], route["route_reason"], route["confidence_threshold"]) == (
        "local", "triage_label", 0.80
    )
    assert details(events, "answer", STARTED)[0]["messages"] == [{"role": "user", "content": "what is a nonce?"}]
    assert details(events, "answer")[0]["call"]["text"] == "a nonce is used once"
    run_end = details(events, "run")[0]
    assert (run_end["status"], run_end["trace_id"], run_end["answer"]) == ("ok", result.trace_id, result.answer)
    assert result.observer_error is None


def test_a_forced_tier_skips_triage_and_a_failed_answer_reports_the_fallback_call():
    kit = HarnessKit(make_config())
    events = observe(kit)
    kit.client.script("local-model", error_result())
    kit.client.script("mid-model", ok_result("from mid"))

    kit.harness.answer(AskRequest.from_question("q", mode="route", tier="local"))

    assert trail(events) == [*RUN_START, ("route", FINISHED), *both("answer"), *both("answer"), *RUN_END]
    first, second = details(events, "answer")
    assert (first["tier"], first["fallback"], first["call"]["status"]) == ("local", False, "error")
    assert (second["tier"], second["fallback"], second["call"]["text"]) == ("mid", True, "from mid")


def test_a_simulated_triage_timeout_is_reported_as_a_triage_stage():
    kit = HarnessKit(make_config())
    events = observe(kit)
    kit.client.script("mid-model", ok_result("from the fallback tier"))

    kit.harness.answer(AskRequest.from_question("q", mode="route", simulate="triage-timeout"))

    assert trail(events)[:4] == [*RUN_START, *both("triage"), ("route", FINISHED)]
    assert details(events, "triage")[0]["triage_status"] == "timeout"
    assert details(events, "route")[0]["route_reason"] == "triage_timeout"


# ---- chain mode ----


def test_chain_mode_reports_draft_gate_and_verify():
    kit = HarnessKit(make_chain_config())
    events = observe(kit)
    kit.client.script("local-model", draft_json("24 legs"))
    kit.client.script("verify-model", verdict_json("supported", "correct"))

    kit.harness.answer(AskRequest.from_question("q", mode="chain", tier="local"))

    assert trail(events) == [
        *RUN_START,
        ("route", FINISHED),
        *both("draft"),
        ("schema_gate", FINISHED),
        *both("verify"),
        *RUN_END,
    ]
    assert details(events, "schema_gate")[0] == {
        "after": "draft", "tier": "local", "attempt": 1, "valid": True, "rejection": None
    }
    verify = details(events, "verify")[0]
    assert (verify["verification_status"], verify["needs_repair"]) == ("supported", False)


def test_a_rejected_draft_reports_the_repair_and_its_gate():
    kit = HarnessKit(make_chain_config())
    events = observe(kit)
    kit.client.script("local-model", draft_json("18 legs", ["A spider has 6 legs."]))
    kit.client.script("verify-model", verdict_json("unsupported", "8 legs", ["A spider has 6 legs."]))
    kit.client.script("frontier-model", draft_json("24 legs"))

    kit.harness.answer(AskRequest.from_question("q", mode="chain", tier="local"))

    assert trail(events) == [
        *RUN_START,
        ("route", FINISHED),
        *both("draft"),
        ("schema_gate", FINISHED),
        *both("verify"),
        *both("repair"),
        ("schema_gate", FINISHED),
        *RUN_END,
    ]
    verify = details(events, "verify")[0]
    assert (verify["needs_repair"], verify["failed_claims"]) == (True, ["A spider has 6 legs."])
    assert details(events, "repair", STARTED)[0]["style"] == "repair"
    assert details(events, "schema_gate")[1]["after"] == "repair"


def test_an_invalid_draft_reports_a_failed_gate_and_the_second_attempt():
    kit = HarnessKit(make_chain_config())
    events = observe(kit)
    kit.client.script("local-model", ok_result("not json"))
    kit.client.script("mid-model", draft_json("24 legs"))
    kit.client.script("verify-model", verdict_json("supported", "correct"))

    kit.harness.answer(AskRequest.from_question("q", mode="chain", tier="local"))

    assert trail(events)[2:8] == [
        *both("draft"),
        ("schema_gate", FINISHED),
        *both("draft"),
        ("schema_gate", FINISHED),
    ]
    first_gate, second_gate = details(events, "schema_gate")
    assert (first_gate["valid"], first_gate["attempt"]) == (False, 1)
    assert first_gate["rejection"]
    assert (second_gate["valid"], second_gate["attempt"], second_gate["tier"]) == (True, 2, "mid")
    assert details(events, "draft", STARTED)[1]["reason"] == "schema_escalation"


def test_a_failed_draft_call_reports_no_gate_and_the_fallback_draft():
    kit = HarnessKit(make_chain_config())
    events = observe(kit)
    kit.client.script("mid-model", draft_json("24 legs"))
    kit.client.script("verify-model", verdict_json("supported", "correct"))

    kit.harness.answer(AskRequest.from_question("q", mode="chain", tier="local", simulate="answer-error"))

    # The failed call never reached the gate: the next event is the second draft.
    assert trail(events)[2:7] == [*both("draft"), *both("draft"), ("schema_gate", FINISHED)]
    first, second = details(events, "draft")
    assert (first["tier"], first["call"]["status"]) == ("local", "error")
    assert (second["tier"], second["attempt"]) == ("mid", 2)
    assert details(events, "draft", STARTED)[1]["reason"] == "fallback"


# ---- openbook, stuffed and mcp ----


def test_openbook_mode_reports_every_step_of_the_grounded_pipeline(tmp_path, source_paths):  # noqa: F811
    kit = HarnessKit(make_openbook_config(tmp_path / "cache"))
    events = observe(kit)
    kit.client.script("mid-model", openbook_draft())
    kit.client.script("ground-model", grounding_report("yes", "supported", "supported"))

    result = kit.harness.answer(AskRequest.from_question(QUESTION, mode="openbook", sources=source_paths))

    assert trail(events) == [
        *RUN_START,
        ("route", FINISHED),
        *both("source_load"),
        *both("retrieval"),
        *both("draft"),
        ("schema_gate", FINISHED),
        ("quote_check", FINISHED),
        *both("grounding"),
        ("grounding_decision", FINISHED),
        *RUN_END,
    ]
    assert [document["source"] for document in details(events, "source_load")[0]["documents"]] == source_paths
    retrieval = details(events, "retrieval")[0]
    assert len(retrieval["passages"]) == result.passages_retrieved
    assert retrieval["method"] == result.retrieval_method
    quote_check = details(events, "quote_check")[0]
    assert (quote_check["claims_total"], quote_check["claims_passed"]) == (2, 2)
    assert details(events, "grounding_decision")[0] == {
        "grounding_status": "grounded", "action": "return", "notes": result.grounding_notes
    }


def test_a_quote_mismatch_reports_the_skipped_verifier_and_the_escalation(tmp_path, source_paths):  # noqa: F811
    kit = HarnessKit(make_openbook_config(tmp_path / "cache"))
    events = observe(kit)
    kit.client.script("mid-model", openbook_draft())
    kit.client.script("frontier-model", openbook_draft())

    kit.harness.answer(
        AskRequest.from_question(QUESTION, mode="openbook", sources=source_paths, simulate="quote-mismatch")
    )

    assert trail(events)[9:] == [
        ("quote_check", FINISHED),
        ("grounding", FINISHED),
        ("grounding_decision", FINISHED),
        *both("escalate"),
        ("schema_gate", FINISHED),
        *RUN_END,
    ]
    assert details(events, "quote_check")[0]["claims_passed"] == 0
    assert details(events, "grounding")[0]["called"] is False
    assert details(events, "grounding_decision")[0]["action"] == "escalate"


def test_a_source_that_cannot_be_loaded_ends_the_stages_at_the_load(tmp_path):
    kit = HarnessKit(make_openbook_config(tmp_path / "cache"))
    events = observe(kit)

    result = kit.harness.answer(
        AskRequest.from_question(QUESTION, mode="openbook", sources=[str(tmp_path / "missing.md")])
    )

    assert result.status == "error"
    assert trail(events) == [*RUN_START, ("route", FINISHED), *both("source_load"), *RUN_END]
    load = details(events, "source_load")[0]
    assert load["loaded"] is False and load["error"]


def test_stuffed_mode_reports_the_load_and_one_answer_call(tmp_path, source_paths):  # noqa: F811
    kit = HarnessKit(make_openbook_config(tmp_path / "cache"))
    events = observe(kit)
    kit.client.script("mid-model", ok_result("stuffed answer"))

    kit.harness.answer(AskRequest.from_question(QUESTION, mode="stuffed", sources=source_paths, tier="mid"))

    assert trail(events) == [*RUN_START, ("route", FINISHED), *both("source_load"), *both("answer"), *RUN_END]


def test_mcp_mode_reports_the_server_every_tool_call_and_the_plan(tmp_path, docs):  # noqa: F811
    kit = HarnessKit(make_mcp_config(tmp_path / "cache"))
    events = observe(kit)
    script_grounded(kit, plan(*GOOD_PLAN))

    result = kit.harness.answer(AskRequest.from_question(QUESTION, mode="mcp", docs_root=str(docs)))

    assert result.status == "ok"
    assert trail(events) == [
        *RUN_START,
        ("route", FINISHED),
        ("tool_server", STARTED),
        *both("tool_call"),
        *both("plan"),
        ("schema_gate", FINISHED),
        ("plan_decision", FINISHED),
        *both("tool_call"),
        *both("tool_call"),
        ("tool_server", FINISHED),
        *both("source_load"),
        *both("retrieval"),
        *both("draft"),
        ("schema_gate", FINISHED),
        ("quote_check", FINISHED),
        *both("grounding"),
        ("grounding_decision", FINISHED),
        *RUN_END,
    ]
    tool_calls = details(events, "tool_call")
    assert [(call["seq"], call["origin"], call["tool"], call["status"]) for call in tool_calls] == [
        (1, "code", "list_documents", "ok"),
        (2, "plan", "read_document", "ok"),
        (3, "plan", "read_document", "ok"),
    ]
    assert "guide.md" in tool_calls[0]["result_text"]
    server = details(events, "tool_server")[0]
    assert (server["opened"], server["stopped"], server["tool_calls"]) == (True, True, 3)
    assert details(events, "plan_decision")[0]["plan_status"] == result.plan_status
    assert details(events, "source_load", STARTED)[0]["already_loaded"] is True


def test_a_refused_tool_call_is_reported_as_finished_only(tmp_path, docs):  # noqa: F811
    kit = HarnessKit(make_mcp_config(tmp_path / "cache"))
    events = observe(kit)

    result = kit.harness.answer(
        AskRequest.from_question(QUESTION, mode="mcp", docs_root=str(docs), simulate="tool-refused")
    )

    assert result.status == "error"
    assert trail(events) == [
        *RUN_START,
        ("route", FINISHED),
        ("tool_server", STARTED),
        ("tool_call", FINISHED),
        ("tool_server", FINISHED),
        *RUN_END,
    ]
    assert details(events, "tool_call")[0]["status"] == "refused"


# ---- execute and codetest ----


def test_execute_mode_reports_the_draft_the_sandbox_run_and_the_decision():
    kit = HarnessKit(make_execute_config())
    events = observe(kit)
    kit.client.script("mid-model", execute_draft_json("print(6 * 7)", "42"))
    kit.sandbox_runner.script("run", program_output("42\n"))

    kit.harness.answer(AskRequest.from_question("What is 6 times 7?", mode="execute"))

    assert trail(events) == [
        *RUN_START,
        ("route", FINISHED),
        *both("draft"),
        ("schema_gate", FINISHED),
        *both("sandbox"),
        ("execute_decision", FINISHED),
        *RUN_END,
    ]
    assert details(events, "sandbox", STARTED)[0] == {"attempt": "first", "program": "print(6 * 7)"}
    sandbox_run = details(events, "sandbox")[0]
    assert (sandbox_run["outcome"], sandbox_run["executed_answer"]) == ("agree", "42")
    assert (sandbox_run["run"]["network_policy"], sandbox_run["run"]["sandbox_removed"]) == ("deny_all", True)
    assert details(events, "execute_decision")[0]["execution_status"] == "claim_matched"


def test_a_failed_program_reports_the_repair_and_its_second_run():
    kit = HarnessKit(make_execute_config())
    events = observe(kit)
    kit.client.script("mid-model", execute_draft_json("print(1 / 0)", "42"), execute_draft_json("print(42)", "42"))
    kit.sandbox_runner.script("run", program_output("", "ZeroDivisionError", 1), program_output("42\n"))

    kit.harness.answer(AskRequest.from_question("What is 6 times 7?", mode="execute"))

    assert trail(events)[2:-3] == [
        *both("draft"),
        ("schema_gate", FINISHED),
        *both("sandbox"),
        *both("repair"),
        ("schema_gate", FINISHED),
        *both("sandbox"),
        ("execute_decision", FINISHED),
    ]
    assert [run["attempt"] for run in details(events, "sandbox")] == ["first", "repair"]


def test_a_cross_check_reports_both_programs_by_label_and_the_comparison():
    kit = HarnessKit(cross_config())
    events = observe(kit)
    kit.client.script("mid-model", execute_draft_json("print(6 * 7)", None))
    kit.client.script("code-model", execute_draft_json("print(42)", None))
    kit.sandbox_runner.script("run", program_output("42\n"), program_output("42\n"))

    result = kit.harness.answer(AskRequest.from_question("What is 6 times 7?", mode="execute"))

    one_program = [*both("draft"), ("schema_gate", FINISHED), *both("sandbox")]
    assert trail(events) == [
        *RUN_START, ("route", FINISHED), *one_program, *one_program, ("cross_check", FINISHED), *RUN_END
    ]
    assert [draft["program_label"] for draft in details(events, "draft")] == ["a", "b"]
    assert [run["program_label"] for run in details(events, "sandbox")] == ["a", "b"]
    cross_check = details(events, "cross_check")[0]
    assert (cross_check["execution_status"], cross_check["match"], cross_check["rule"]) == (
        "verified", True, "integer"
    )
    assert result.execution_status == "verified"


def test_programs_written_at_the_same_time_report_whole_events_from_both_threads():
    kit = HarnessKit(cross_config(cross_check_parallel=True))
    events = observe(kit)
    kit.client.script("mid-model", execute_draft_json("print(6 * 7)", None))
    kit.client.script("code-model", execute_draft_json("print(42)", None))
    kit.sandbox_runner.script("run", program_output("42\n"), program_output("42\n"))

    kit.harness.answer(AskRequest.from_question("What is 6 times 7?", mode="execute"))

    for label in ("a", "b"):
        own = [(event.stage, event.phase) for event in events if event.detail.get("program_label") == label]
        assert own == [*both("draft"), ("schema_gate", FINISHED), *both("sandbox")]
    assert trail(events)[-4:] == [("cross_check", FINISHED), *RUN_END]


def test_codetest_mode_reports_the_three_writers_the_run_and_the_decision():
    kit = HarnessKit(codetest_config(parallel=False))
    events = observe(kit)
    script_drafts(kit)
    kit.sandbox_runner.script("run", run_output())

    result = kit.harness.answer(
        AskRequest.from_question("Write a Python function add(a, b) that returns the sum.", mode="codetest")
    )

    assert result.execution_status == "tests_passed"
    assert trail(events) == [
        *RUN_START,
        ("route", FINISHED),
        *both("interface"),
        ("schema_gate", FINISHED),
        *both("draft"),
        ("schema_gate", FINISHED),
        *both("tests"),
        ("schema_gate", FINISHED),
        *both("sandbox"),
        ("test_decision", FINISHED),
        *RUN_END,
    ]
    sandbox_run = details(events, "sandbox")[0]
    assert (sandbox_run["outcome"], sandbox_run["tests_run"], sandbox_run["tests_failed"]) == ("passed", 3, 0)
    assert details(events, "test_decision")[0]["execution_status"] == "tests_passed"


# ---- auto mode ----


def test_auto_mode_reports_the_computation_check_and_the_decision_it_led_to():
    kit = HarnessKit(make_execute_config(auto={"computation_check": True, "computation_cross_check": False}))
    events = observe(kit)
    kit.client.script("triage-model", check_json(True, 0.95))
    kit.client.script("mid-model", execute_draft_json("print(6 * 7)", "42"))
    kit.sandbox_runner.script("run", program_output("42\n"))

    result = kit.harness.answer(AskRequest.from_question("What is 6 times 7?"))

    assert result.mode == "execute"
    assert trail(events)[:5] == [
        *RUN_START, *both("computation_check"), ("auto_decision", FINISHED), ("route", FINISHED)
    ]
    check = details(events, "computation_check")[0]
    assert (check["computable"], check["confidence"], check["verdict"]) == (True, 0.95, "yes")
    decision = details(events, "auto_decision")[0]
    assert (decision["mode"], decision["computation_verdict"]) == ("execute", "yes")
    assert details(events, "run", STARTED)[0]["mode"] == "auto"
    assert details(events, "run")[0]["mode"] == "execute"


def test_auto_mode_with_sources_reports_the_load_it_sizes_them_with(tmp_path, source_paths):  # noqa: F811
    kit = HarnessKit(make_openbook_config(tmp_path / "cache"))
    events = observe(kit)
    kit.client.script("mid-model", openbook_draft())
    kit.client.script("ground-model", grounding_report("yes", "supported", "supported"))

    result = kit.harness.answer(AskRequest.from_question(QUESTION, sources=source_paths))

    # The answering tier has no known context window, so auto takes the grounded pipeline.
    assert result.mode == "openbook"
    assert trail(events)[:9] == [
        *RUN_START,
        *both("source_load"),
        ("auto_decision", FINISHED),
        ("route", FINISHED),
        *both("source_load"),
        *both("retrieval"),
    ]
    first_load, second_load = details(events, "source_load", STARTED)
    assert (first_load["already_loaded"], second_load["already_loaded"]) == (False, True)
    decision = details(events, "auto_decision")[0]
    assert (decision["mode"], decision["context_window_tokens"]) == ("openbook", None)
    assert decision["reason"] in result.auto_reason


# ---- the observer cannot change a run ----


def comparable(result) -> dict:
    """A result without what differs between two runs of one scenario: ids, timing, sandbox names."""
    dumped = result.model_dump(exclude=RUN_SPECIFIC_FIELDS | {"observer_error"})
    for tool_call in dumped["tool_calls"]:
        tool_call["duration_ms"] = None
    for sandbox_run in dumped["sandbox_runs"]:
        sandbox_run["sandbox_name"] = None
        # Measured on the wall clock around the fake runner.
        sandbox_run["total_ms"] = None
    return dumped


def scripted_scenarios(tmp_path, source_paths, docs):  # noqa: F811
    """(name, kit factory, script, request) for one run of every mode."""

    def script_route(kit):
        kit.client.script("triage-model", triage_json("local", 0.95))
        kit.client.script("local-model", ok_result("an answer"))

    def script_chain(kit):
        kit.client.script("local-model", draft_json("18", ["six legs"]))
        kit.client.script("verify-model", verdict_json("unsupported", "eight legs", ["six legs"]))
        kit.client.script("frontier-model", draft_json("24"))

    def script_openbook(kit):
        kit.client.script("mid-model", openbook_draft())
        kit.client.script("ground-model", grounding_report("yes", "supported", "supported"))

    def script_execute(kit):
        kit.client.script("mid-model", execute_draft_json("print(6 * 7)", "42"))
        kit.sandbox_runner.script("run", program_output("42\n"))

    def script_cross_check(kit):
        kit.client.script("mid-model", execute_draft_json("print(1 / 0)", None), execute_draft_json("print(42)", None))
        kit.client.script("code-model", execute_draft_json("print(42)", None))
        kit.sandbox_runner.script(
            "run", program_output("", "ZeroDivisionError", 1), program_output("42\n"), program_output("42\n")
        )

    def script_codetest(kit):
        script_drafts(kit)
        kit.sandbox_runner.script("run", run_output())

    return [
        ("route", make_config, script_route, AskRequest.from_question("q", mode="route")),
        ("chain", make_chain_config, script_chain, AskRequest.from_question("q", mode="chain", tier="local")),
        (
            "openbook",
            lambda: make_openbook_config(tmp_path / "cache"),
            script_openbook,
            AskRequest.from_question(QUESTION, mode="openbook", sources=source_paths),
        ),
        (
            "stuffed",
            lambda: make_openbook_config(tmp_path / "cache"),
            lambda kit: kit.client.script("mid-model", ok_result("stuffed")),
            AskRequest.from_question(QUESTION, mode="stuffed", sources=source_paths, tier="mid"),
        ),
        (
            "mcp",
            lambda: make_mcp_config(tmp_path / "cache"),
            lambda kit: script_grounded(kit, plan(*GOOD_PLAN)),
            AskRequest.from_question(QUESTION, mode="mcp", docs_root=str(docs)),
        ),
        ("execute", make_execute_config, script_execute, AskRequest.from_question("6 times 7?", mode="execute")),
        ("cross_check", cross_config, script_cross_check, AskRequest.from_question("6 times 7?", mode="execute")),
        (
            "codetest",
            lambda: codetest_config(parallel=False),
            script_codetest,
            AskRequest.from_question("Write a Python function add(a, b).", mode="codetest"),
        ),
    ]


def test_an_observed_run_returns_what_an_unobserved_run_returns(tmp_path, source_paths, docs):  # noqa: F811
    for name, make_kit_config, script, request in scripted_scenarios(tmp_path, source_paths, docs):
        plain_kit = HarnessKit(make_kit_config())
        script(plain_kit)
        plain = plain_kit.harness.answer(request)

        observed_kit = HarnessKit(make_kit_config())
        events = observe(observed_kit)
        script(observed_kit)
        observed = observed_kit.harness.answer(request)

        assert comparable(observed) == comparable(plain), name
        assert observed.observer_error is None and events, name
        assert observed_kit.client.models_called() == plain_kit.client.models_called(), name
        assert observed_kit.sandbox_runner.verbs() == plain_kit.sandbox_runner.verbs(), name


def test_an_observer_that_raises_is_dropped_and_the_run_is_unchanged(tmp_path, source_paths, docs):  # noqa: F811
    for name, make_kit_config, script, request in scripted_scenarios(tmp_path, source_paths, docs):
        plain_kit = HarnessKit(make_kit_config())
        script(plain_kit)
        plain = plain_kit.harness.answer(request)

        kit = HarnessKit(make_kit_config())
        seen: list[StageEvent] = []

        def failing_observer(event: StageEvent) -> None:
            seen.append(event)
            if len(seen) == 2:
                raise RuntimeError("the observer broke")

        kit.harness = Harness(
            kit.config,
            {"ollama": kit.client, "openrouter": kit.client},
            kit.telemetry,
            sandbox_runner=kit.sandbox_runner,
            tool_session_opener=kit.tool_sessions,
            observer=failing_observer,
        )
        script(kit)
        result = kit.harness.answer(request)

        assert result.observer_error == "RuntimeError: the observer broke", name
        assert len(seen) == 2, name
        assert comparable(result) == comparable(plain), name
        assert len(kit.telemetry.recorded) == 1, name


def test_an_observer_failure_in_one_run_does_not_silence_the_next_run():
    kit = HarnessKit(make_config())
    seen: list[StageEvent] = []

    def fails_on_the_first_event_only(event: StageEvent) -> None:
        seen.append(event)
        if len(seen) == 1:
            raise ValueError("once")

    kit.harness = Harness(
        kit.config, {"ollama": kit.client, "openrouter": kit.client}, kit.telemetry,
        observer=fails_on_the_first_event_only,
    )
    kit.client.script("local-model", ok_result("one"), ok_result("two"))

    first = kit.harness.answer(AskRequest.from_question("q", mode="route", tier="local"))
    second = kit.harness.answer(AskRequest.from_question("q", mode="route", tier="local"))

    assert first.observer_error == "ValueError: once"
    assert second.observer_error is None
    assert [(event.stage, event.phase) for event in seen[1:]] == [
        *RUN_START, ("route", FINISHED), *both("answer"), *RUN_END
    ]


def test_without_an_observer_nothing_is_reported_and_no_error_is_set(kit):
    kit.client.script("local-model", ok_result("an answer"))

    result = kit.harness.answer(AskRequest.from_question("q", mode="route", tier="local"))

    assert result.observer_error is None
    assert "observer_error" in result.model_dump()


def test_a_rejected_request_still_raises_and_the_run_stage_is_closed():
    kit = HarnessKit(make_config())
    events = observe(kit)

    with pytest.raises(UnknownTierError):
        kit.harness.answer(AskRequest.from_question("q", mode="route", tier="nope"))

    assert trail(events) == [("run", STARTED), ("run", FINISHED)]
    end = details(events, "run")[0]
    assert (end["status"], end["error_type"]) == ("raised", "UnknownTierError")
    assert kit.telemetry.recorded == []


# ---- the reporter ----


def test_the_reporter_keeps_the_first_failure_and_stops_calling():
    calls: list[StageEvent] = []

    def breaks(event: StageEvent) -> None:
        calls.append(event)
        raise KeyError("first")

    reporter = StageReporter(breaks)
    assert reporter.active
    reporter.started("draft", tier="local")
    reporter.finished("draft", tier="local")

    assert len(calls) == 1
    assert reporter.failure == "KeyError: 'first'"
    assert not reporter.active


def test_the_reporter_without_an_observer_is_inactive_and_never_fails():
    assert not observer.NO_STAGES.active
    observer.NO_STAGES.started("draft")
    observer.NO_STAGES.finished("draft")
    assert observer.NO_STAGES.failure is None


def test_an_event_carries_its_stage_phase_and_detail():
    events: list[StageEvent] = []
    reporter = StageReporter(events.append)

    reporter.started("draft", tier="local", attempt=1)
    reporter.finished("schema_gate", valid=True)

    assert events == [
        StageEvent(stage="draft", phase="started", detail={"tier": "local", "attempt": 1}),
        StageEvent(stage="schema_gate", phase="finished", detail={"valid": True}),
    ]


def test_every_stage_name_is_listed_once():
    names = [value for name, value in vars(observer).items() if name.startswith("STAGE_")]
    assert sorted(names) == sorted(observer.ALL_STAGES)
    assert len(set(observer.ALL_STAGES)) == len(observer.ALL_STAGES)
