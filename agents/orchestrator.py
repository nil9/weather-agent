"""Orchestrator (code): runs the voyage-planning agents in order and hands the work on.

    request ──> Appraisal (LLM) ──appraisal──> Planner (LLM) ──plan (+ standard set)──> Checker (code)
            ──checked──> Explainer (LLM) ──explanation──> answer + trace

What the orchestrator does (all in code):
- checks the request and that a route exists at all, before any LLM is asked
- runs the stages in order; each LLM agent gets only its own tools (agents/<name>.py)
- adds the single step's candidate set (shortest, balanced, safest, corridors) at the requested
  departure if the planner left any out, so the only difference is the departure exploration
- validates every hand-over against its schema (agents/schemas.py) before passing it on
  (the LLM agents already got their one retry inside agents/llm_agent.py)
- enforces the limits: per agent max LLM calls / tool calls, and one deadline for the run
  (RUN_TIME_LIMIT_S); a failed stage stops the run with a clear message
- writes the trace (every stage: input, tool calls, output, time) to reports/agent_runs/
  (the only stage that writes anything)
- afterwards compares the result with the single-step recommendation (agents/compare.py)
Each agent can use its own model: AGENT_MODELS, or the environment variables
AGENT_MODEL_APPRAISAL / AGENT_MODEL_PLANNER / AGENT_MODEL_EXPLAINER (default: agent.MODEL).
"""
import json
import os
import queue
import secrets
import threading
import time
from datetime import datetime, timezone

import pandas as pd

import agent as single_agent
import routing
import tools
import voyage
from agents import appraisal, checker, compare, explainer, planner, schemas
from agents.context import Voyage
from agents.llm_agent import StageFailed, run as run_llm_agent

RUN_TIME_LIMIT_S = 180                      # a full run must finish within 3 minutes
TRACE_DIR = "agent_runs"                    # inside reports/
LLM_AGENTS = (appraisal.NAME, planner.NAME, explainer.NAME)
STAGES = (appraisal.NAME, planner.NAME, checker.NAME, explainer.NAME)


def default_models() -> dict[str, str]:
    return {name: os.environ.get(f"AGENT_MODEL_{name.upper()}", single_agent.MODEL) for name in LLM_AGENTS}


def _handover(stage: str, value: dict, schema: dict) -> dict:
    """The orchestrator's own gate: nothing is passed on that doesn't match the schema."""
    problems = schemas.validate(value, schema)
    if problems:
        raise StageFailed(stage, "the hand-over does not match its schema", problems)
    return value


def run(request: dict, client=None, models: dict | None = None, emit=lambda event: None,
        time_limit_s: float = RUN_TIME_LIMIT_S, save: bool = True, compare_single: bool = True) -> dict:
    """One full agent run. request: {from_lat, from_lon, to_lat, to_lon, settings}.
    Returns the trace (see README): status "ok" with the answer, or "failed" with the stage
    and the reason. Never raises for a stage failure."""
    started = time.monotonic()
    deadline = started + time_limit_s
    models = {**default_models(), **(models or {})}
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)
    trace = {"run_id": run_id, "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "data_source": tools.DATA_SOURCE, "request": request, "models": models,
             "limits": {"run_seconds": time_limit_s, "max_candidates": planner.MAX_CANDIDATES},
             "steps": [], "status": "running", "stage": None, "error": None, "problems": [], "result": None}

    def stage(name: str, work):
        trace["stage"] = name
        step = {"agent": name}
        trace["steps"].append(step)
        emit({"type": "stage", "agent": name, "status": "start", "index": STAGES.index(name) + 1, "of": len(STAGES)})
        try:
            out = work(step)
        except StageFailed:
            emit({"type": "stage", "agent": name, "status": "failed", "seconds": step.get("seconds")})
            raise
        emit({"type": "stage", "agent": name, "status": "ok", "seconds": step.get("seconds"),
              "llm_calls": step.get("llm_calls", 0), "tool_calls": len(step.get("tool_calls", []))})
        return out

    try:
        _handover("request", request, schemas.REQUEST)
        v = Voyage(request["from_lat"], request["from_lon"], request["to_lat"], request["to_lon"], dict(request["settings"]))
        try:
            v.shortest                                    # code first: is there a route at all?
        except routing.RouteError as exc:
            raise StageFailed("request", f"no route between these points: {exc.short or exc}") from exc

        def llm_stage(make, input_obj, schema):
            def work(step):
                a = make()
                a.trace = step
                return _handover(a.name, run_llm_agent(a, input_obj, deadline, client, emit), schema)
            return work

        brief = {"from": [v.from_lat, v.from_lon], "to": [v.to_lat, v.to_lon],
                 "profile": v.settings.get("profile"), "departure_utc": v.departure.strftime("%Y-%m-%dT%H:%MZ")}
        appraised = stage(appraisal.NAME, llm_stage(lambda: appraisal.make(v, models[appraisal.NAME]), brief,
                                                    schemas.APPRAISAL))
        plan = stage(planner.NAME, llm_stage(lambda: planner.make(v, models[planner.NAME]), appraised, schemas.PLAN))
        # Code: the single step's whole set (shortest, balanced, safest, corridors) at the requested
        # departure is always checked, so both compare the same candidates.
        plan, added = planner.ensure_standard_set(v, plan)
        trace["steps"][-1]["added_by_code"] = added
        plan = _handover(planner.NAME, plan, schemas.PLAN)

        def check_work(step):
            if time.monotonic() > deadline:
                raise StageFailed(checker.NAME, "the run's time limit was reached")
            return _handover(checker.NAME, checker.run(v, plan, step), schemas.CHECKED)
        checked = stage(checker.NAME, check_work)
        explained = stage(explainer.NAME, llm_stage(lambda: explainer.make(checked, models[explainer.NAME]), checked,
                                                    schemas.EXPLANATION))
        best_id = checked["recommended_id"] or checked["least_bad_id"]
        best = next(c for c in checked["candidates"] if c["id"] == best_id)
        sug_id = checked["suggestion_id"]
        trace["result"] = {
            "recommended_id": checked["recommended_id"], "least_bad_id": checked["least_bad_id"],
            "recommended": best, "ranking": checked["ranking"],
            # A later departure that ranks better: shown NEXT TO the recommendation, never instead of it.
            "suggestion": None if not sug_id else {
                **next(c for c in checked["candidates"] if c["id"] == sug_id),
                "reason": checked["suggestion_reason"], "path": v.candidates[sug_id]["result"]["path"]},
            # Code writes why the candidate ranks first and the suggestion; the LLM explains its rules.
            "answer": (f"{ranking_sentence(checked)} {explained['explanation']}{suggestion_sentence(checked)} "
                       f"{routing.NOT_FOR_NAVIGATION}"),
            "cited_rules": explained["cited_rules"],
            "path": v.candidates[best_id]["result"]["path"],
        }
        trace["status"], trace["stage"] = "ok", None
    except StageFailed as exc:
        trace.update({"status": "failed", "stage": exc.stage, "problems": exc.problems,
                      "error": f"Stopped at the {exc.stage} stage: {exc.message}."})
    except Exception as exc:                              # a bug or missing data: still a clear stop
        trace.update({"status": "failed", "error": f"Stopped at the {trace['stage'] or 'request'} stage: "
                                                   f"{type(exc).__name__}: {exc}"})
    trace["seconds"] = round(time.monotonic() - started, 1)
    trace["llm_calls"] = sum(s.get("llm_calls", 0) for s in trace["steps"])
    trace["tool_calls"] = sum(len(s.get("tool_calls", [])) for s in trace["steps"])
    if compare_single and trace["stage"] != "request":
        # Phase 3: the same points with the single-step recommendation (code, no LLM), timed apart.
        emit({"type": "comparison", "status": "start"})
        try:
            trace["comparison"] = compare.compare(trace, request)
        except Exception as exc:                          # never lose the run because of the comparison
            trace["comparison"] = {"same": None, "verdict": f"No comparison: {type(exc).__name__}: {exc}"}
    if save:
        trace["trace_file"] = save_trace(trace)
    emit({"type": "result", "trace": trace})
    return trace


def ranking_sentence(checked: dict) -> str:
    """Added in code (never by the LLM): why the recommended candidate ranks first, from the
    checker's numbers - it is the best for the requested departure (voyage.score), and which
    candidates rank higher but depart later (only suggestions)."""
    by_id = {c["id"]: c for c in checked["candidates"]}
    best = by_id[checked["recommended_id"] or checked["least_bad_id"]]
    head = (f"Recommended: {best['label']}, the best candidate for the requested departure."
            if checked["recommended_id"] else
            f"No candidate for the requested departure passes every rule; the least bad is {best['label']} "
            "(not recommended).")
    reasons = "".join(f" {r}." for r in checked["reasons"])
    later = [c["label"] for c in checked["candidates"]
             if c["departure_offset_h"] > 0 and voyage.score(c) < voyage.score(best)]
    tail = (f" {', '.join(later)} rank{'s' if len(later) == 1 else ''} higher but depart{'s' if len(later) == 1 else ''} "
            "later, so only as a suggestion." if later else "")
    return head + reasons + tail


def suggestion_sentence(checked: dict) -> str:
    """Added in code (never by the LLM): a later departure that ranks better, next to the
    recommendation for the requested departure."""
    sug_id = checked["suggestion_id"]
    if not sug_id:
        return ""
    c = next(c for c in checked["candidates"] if c["id"] == sug_id)
    when = pd.Timestamp(c["departure_utc"]).strftime("%a %d %b %H:%M UTC")
    return (f" Suggestion (the recommendation stays at the requested departure): departing {c['departure_offset_h']} h "
            f"later, {when}, {c['label']} ranks better: {checked['suggestion_reason']}.")


def save_trace(trace: dict) -> str:
    """reports/agent_runs/<run_id>.json (inside the sandbox, checked by tools._safe_path)."""
    path = tools._safe_path(tools.REPORTS_DIR, f"{TRACE_DIR}/{trace['run_id']}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return str(path.relative_to(tools.REPORTS_DIR.resolve().parent))


def events(request: dict, **kwargs):
    """The run as a stream of progress events (for the page): the run happens in a worker
    thread, and every event it emits is yielded here as soon as it happens. Last: "result"."""
    q: queue.Queue = queue.Queue()
    worker = threading.Thread(target=run, args=(request,), kwargs={**kwargs, "emit": q.put}, daemon=True)
    worker.start()
    while True:
        event = q.get()
        yield event
        if event["type"] == "result":
            return
