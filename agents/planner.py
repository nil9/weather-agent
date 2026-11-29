"""Planner agent (LLM): APEM stage 2, "decide which routes are worth checking".

It reads the appraisal and requests candidate routes with its tools:
  get_forecast_window   the requested departure, the forecast period, the latest departure
                        offset whose whole trip is still inside the forecast (code)
  compute_candidate     one route (code: routing + weather at each leg's passing time) for a
                        variant (shortest / balanced = weather-aware / safest) and a departure
                        offset in hours; returns an id ("C1") and a short summary. No rule check:
                        that is the checker's job.
The hand-over (schemas.PLAN): the ids to check and short notes. Code checks: every id was
computed in this run, no id twice, every number in the notes from the input / tool results.
Limits in code: at most MAX_CANDIDATES routes; offsets 0 up to the flexible departure window
(setting departure_window_h, 0-48 h, default 12). The single step's whole set (shortest,
balanced, safest, the corridors) is always checked at the requested departure: code adds what the
planner leaves out (ensure_standard_set). So the planner's own job is the departure exploration.
"""
import math

import pandas as pd

import routing
import tools
import voyage
from agents import checks, schemas
from agents.context import Voyage
from agents.llm_agent import LLMAgent, Tool

NAME = "planner"
MAX_CANDIDATES = 5
VARIANTS = {**{kind: label for kind, label, _ in voyage.CANDIDATES},      # shortest, balanced, safest
            **{kind: "alternative corridor" for kind in voyage.CORRIDOR_KINDS}}   # corridor_1, corridor_2

SYSTEM = f"""You are the PLANNER agent of a voyage-planning team. The appraisal agent gathered
the facts (your INPUT). Decide which candidate routes are worth checking and compute them.

Variants: "shortest" (shortest route that keeps the rules), "balanced" (weather-aware: avoids
rough legs if possible), "safest" (weather-aware, full buffers, all zones avoided), and
"corridor_1" / "corridor_2": clearly different ways (e.g. through the Fehmarnsund vs. around
Fehmarn), only if get_corridors lists them.
Departure: an offset in whole hours after the requested departure (0 = as requested).

1. Call get_forecast_window and get_corridors.
2. Code always checks every variant (and every listed corridor) at offset 0, the requested
   departure. YOUR job is the departure exploration: call compute_candidate 1 to 4 times for
   later departures (offset 1 to latest_offset_h, the flexible departure window), choosing the
   variants by the appraisal's concerns: wind above the limit or rough legs -> "balanced" later;
   depth or zone concerns -> "safest"; a corridor -> that corridor later. If latest_offset_h is 0,
   compute nothing and hand over an empty notes reason. A later departure is only a suggestion
   next to the requested one.
3. Reply with ONLY one JSON object, no other text:
{{"candidate_ids": ["C1", "C2", ...], "notes": "<one or two sentences: why these departures>"}}
Use only ids that compute_candidate returned. Never compute numbers yourself. At most
{MAX_CANDIDATES} candidates. Use evaluative words (exceeds, too rough, insufficient ...) only for a
fact whose rule_status is warn or fail. Never write "safe", "ensure" or "guarantee"."""


def compute(v: Voyage, variant: str, departure_offset_h: int, limit: bool = True) -> dict:
    """One candidate route (code): routing + weather at each leg's passing time, no rule check.
    limit=False: the code-added standard set may go over MAX_CANDIDATES."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; use one of {list(VARIANTS)}")
    offset = int(departure_offset_h)
    if not 0 <= offset <= v.window_h:
        raise ValueError(f"departure_offset_h must be 0-{v.window_h} (the flexible departure window)")
    for cid, c in v.candidates.items():                  # the same request again: the same id
        if c["variant"] == variant and c["offset_h"] == offset:
            return {**c["summary"], "note": f"already computed as {cid}"}
    if limit and len(v.candidates) >= MAX_CANDIDATES:
        raise ValueError(f"at most {MAX_CANDIDATES} candidates; you have {list(v.candidates)}")
    departure = v.departure + pd.Timedelta(hours=offset)
    try:
        settings = {**voyage.candidate_settings(variant, v.settings, v.points), "departure": departure.isoformat()}
    except routing.RouteError as exc:                 # e.g. "corridor_2: no clearly different corridor found"
        raise ValueError(str(exc)) from exc
    try:
        result, weather_error = voyage.route_with_weather(*v.points, **voyage.router_settings(settings))
    except routing.RouteError as exc:
        raise ValueError(f"no route: {exc.short or exc}") from exc
    cid = f"C{len(v.candidates) + 1}"
    w = result.get("weather") or {}
    worst = w.get("worst")
    summary = {"id": cid, "variant": variant, "departure_offset_h": offset,
               "departure_utc": departure.strftime("%Y-%m-%dT%H:%MZ"),
               "distance_km": result["distance_km"], "eta_text": result["eta_text"],
               "worst_wind_bft": worst["wind_bft"] if worst else None,
               "rough_legs": w.get("rough_count", 0), "no_forecast_legs": len(w.get("no_forecast_legs") or []),
               "weather_note": weather_error}
    v.candidates[cid] = {"variant": variant, "offset_h": offset, "settings": settings, "result": result,
                         "weather_error": weather_error, "summary": summary}
    return summary


def standard_kinds(v: Voyage) -> list[str]:
    """The single step's candidate set: shortest, balanced, safest and the corridors found."""
    return [k for k, _, _ in voyage.CANDIDATES] + [c["kind"] for c in voyage.corridors(*v.points, v.settings)["corridors"]]


def ensure_standard_set(v: Voyage, plan: dict) -> tuple[dict, list[str]]:
    """The plan with the whole single-step set at the requested departure in it (code), so the
    agents and the single step compare the same candidates; the planner's own job is the later
    departures. Returns the plan and the ids code added."""
    ids, added = list(plan["candidate_ids"]), []
    standard = []
    for kind in standard_kinds(v):
        cid = next((i for i, c in v.candidates.items() if (c["variant"], c["offset_h"]) == (kind, 0)), None)
        if cid is None:
            try:
                cid = compute(v, kind, 0, limit=False)["id"]
            except ValueError:                      # e.g. no route for this variant: nothing to check
                continue
        standard.append(cid)
        if cid not in ids:
            added.append(cid)
    return {**plan, "candidate_ids": standard + [i for i in ids if i not in standard]}, added


def make_tools(v: Voyage) -> dict[str, Tool]:
    def get_forecast_window(**_ignored):
        start, end = v.forecast_window
        eta_h = v.shortest["eta_hours"]
        spare = (pd.Timestamp(end) - v.departure).total_seconds() / 3600 - eta_h
        return {"requested_departure_utc": v.departure.strftime("%Y-%m-%dT%H:%MZ"),
                "forecast_start_utc": start, "forecast_end_utc": end,
                "shortest_eta_hours": eta_h, "departure_window_h": v.window_h,
                "latest_offset_h": max(0, min(v.window_h, math.floor(spare))),
                "note": "latest_offset_h: the flexible departure window, and the whole trip inside the forecast."}

    def compute_candidate(variant: str = "shortest", departure_offset_h: int = 0, **_ignored):
        return compute(v, variant, departure_offset_h)

    def get_corridors(**_ignored):
        found = voyage.corridors(*v.points, v.settings)
        return {"corridors": [{k: c[k] for k in ("kind", "label", "distance_km", "shares_with_shortest_pct")}
                              for c in found["corridors"]],
                "note": found["note"] or "request a corridor with compute_candidate(variant=<kind>)"}

    return {
        "get_forecast_window": Tool(tools._as_json(get_forecast_window), tools._spec(
            "get_forecast_window", "The requested departure, the forecast period and the latest departure "
            "offset (hours) whose whole trip is inside the forecast.")),
        "get_corridors": Tool(tools._as_json(get_corridors), tools._spec(
            "get_corridors", "Alternative corridors: up to 2 ways clearly different from the shortest route "
            "(sharing less than half of its length), or 'no clearly different corridor found'.")),
        "compute_candidate": Tool(tools._as_json(compute_candidate), tools._spec(
            "compute_candidate", "Compute one candidate route (no rule check) and return its id and summary: "
            "distance, ETA, worst wind on the way, rough legs.",
            {"variant": {"type": "string", "enum": list(VARIANTS),
                         "description": "shortest, balanced (weather-aware), safest, or a corridor from get_corridors"},
             "departure_offset_h": {"type": "integer", "minimum": 0, "maximum": v.window_h,
                                    "description": "hours after the requested departure (0 = as requested)"}},
            ["variant", "departure_offset_h"])),
    }


def make_check(v: Voyage):
    def check(out: dict, results: list[str], trace: dict) -> list[str]:
        ids = out["candidate_ids"]
        problems = []
        unknown = [i for i in ids if i not in v.candidates]
        if unknown:
            problems.append(f"ids never returned by compute_candidate: {unknown} "
                            f"(computed: {list(v.candidates) or 'none yet: call compute_candidate'})")
        if len(set(ids)) != len(ids):
            problems.append("an id is listed twice")
        return (problems + checks.numbers_problems(out["notes"], results) + checks.claim_problems(out["notes"])
                + checks.wording_problems(out["notes"], lambda sentence: _flagged(v)))
    return check


def _flagged(v: Voyage) -> set[str]:
    from agents import appraisal                      # the same statuses the appraisal reported
    return appraisal.flagged(v)


def make_repair(v: Voyage):
    def repair(out: dict, problems: list[str]) -> dict | None:
        """After the retry, like the chat: only claims / wrong wording left -> those sentences are dropped."""
        if not checks.only_strippable(problems):
            return None
        return {**out, "notes": checks.drop_bad_sentences(out["notes"], lambda sentence: _flagged(v))}
    return repair


def make(v: Voyage, model: str) -> LLMAgent:
    return LLMAgent(NAME, model, SYSTEM, make_tools(v), schemas.PLAN, make_check(v), repair=make_repair(v),
                    max_llm_calls=8, max_tool_calls=8, tools_open=lambda: len(v.candidates) < MAX_CANDIDATES)


def summaries(v: Voyage, ids: list[str]) -> list[dict]:
    return [v.candidates[i]["summary"] for i in ids]

